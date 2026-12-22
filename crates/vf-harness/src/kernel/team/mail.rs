//! Posts between the members of a team.
//!
//! A `send` call commits its post, every delivery, the team event order and the events of the
//! recipients in the transaction that records its receipt, so a post exists exactly when its
//! receipt does. The kernel takes the author, the team and the source call from the call itself.
//!
//! A recipient adopts its posts in a second transaction, once its run owns the branch: the post
//! becomes a node of its path, the head moves and the delivery turns `picked_up` together. A
//! delivery that is never adopted stays `delivered`, so a crash between the two commits loses
//! nothing and adopts nothing twice. Adoption sends nothing back to the sender.

use rusqlite::{OptionalExtension, Transaction, params};
use serde_json::{Value, json};
use vf_harness_proto::events::{ContentPart, Envelope, ServerEvent};
use vf_harness_proto::tree::{NodeKind, SessionAddr};

use super::super::driver::{ChainNode, RunStart, append_chain};
use super::super::{KernelError, blob, db, tree};
use crate::builtin::team::{PostDetails, SendArgs, TEAM_TOOLS};
use crate::ext::ToolOutput;

/// Scope of the idempotency key of a post that a model sends. The key is its call node.
const CALL_SCOPE: &str = "call";
/// Scope of the idempotency key of a cross-session post sent by `session_send`.
pub(in crate::kernel) const SESSION_SEND_SCOPE: &str = "session_send";

/// One member a post goes to, its team and the reason it was refused.
struct Recipient {
    session: i64,
    uid: String,
    team: i64,
    refused: Option<&'static str>,
}

/// Why the lead of another team refuses a post.
const NO_EXTERNAL: &str = "the team does not take posts from other teams";
const WAKES_USED: &str = "the team used its wakes";

/// Commits the post of call `call_node` of run `run` in the member session `sender`. It returns
/// the receipt of the call. A post that cannot go out returns an error receipt and writes
/// nothing. A call that already posted returns its first receipt, and fails when its arguments
/// changed.
pub(in crate::kernel) fn post_in_tx(
    tx: &Transaction<'_>,
    sender: i64,
    call_node: i64,
    run: Option<i64>,
    args: &SendArgs,
    envs: &mut Vec<Envelope>,
) -> Result<ToolOutput, KernelError> {
    let Some(team) = super::member_for(tx, sender)? else {
        return Ok(ToolOutput::error("only a team member can send"));
    };
    if !args.details.options.is_empty() && !super::leads(tx, sender)? {
        return Ok(ToolOutput::error(
            "only the lead can send a question with options to the user",
        ));
    }
    let source: Option<i64> = tx
        .query_row(
            "SELECT session_id FROM node WHERE id = ?1",
            [call_node],
            |row| row.get(0),
        )
        .optional()?;
    if source != Some(sender) {
        return Err(KernelError::Invalid(format!(
            "call {call_node} is not in the sending session"
        )));
    }
    let mut args = args.clone();
    args.to = canonical_target(tx, team, &args.to)?;
    let op = call_node.to_string();
    let sent: Option<(i64, String, String, Option<i64>, bool)> = tx
        .query_row(
            "SELECT id, body, target, reply_to, needs_reply FROM message
             WHERE sender_scope = ?1 AND op = ?2",
            params![CALL_SCOPE, op],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .optional()?;
    if let Some((id, body, target, reply_to, needs_reply)) = sent {
        if (body, target, reply_to, needs_reply)
            != (
                args.body.clone(),
                args.to.clone(),
                args.reply_to,
                args.needs_reply,
            )
            || post_details(tx, id)? != args.details
        {
            return Ok(ToolOutput::error(
                "this call already sent a different message",
            ));
        }
        return receipt(tx, id, &args.to);
    }

    let recipients = match recipients(
        tx,
        team,
        sender,
        &args.to,
        false,
        args.reply_to,
        args.needs_reply,
    )? {
        Ok(recipients) => recipients,
        Err(reason) => return Ok(ToolOutput::error(reason)),
    };
    if let Some(reply_to) = args.reply_to {
        // A member answers only a post it received or sent.
        let seen: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM message m WHERE m.id = ?1 AND (
                EXISTS (SELECT 1 FROM delivery d WHERE d.message_id = m.id AND d.recipient = ?2 AND d.status <> 'refused')
                OR EXISTS (SELECT 1 FROM node n WHERE n.id = m.source_node AND n.session_id = ?2)))",
            params![reply_to, sender],
            |row| row.get(0),
        )?;
        if !seen {
            return Ok(ToolOutput::error(no_reply_target(tx, sender, reply_to)?));
        }
    }
    if let Some(run) = run
        && let Some(refusal) = repeated_post(tx, sender, call_node, run, &args)?
    {
        return Ok(ToolOutput::error(refusal));
    }

    let message = commit_post(tx, team, Author::Call(call_node), &args, &recipients, envs)?;
    receipt(tx, message, &args.to)
}

/// Why `reply_to` names no post of `sender`, with the recent posts it received and which of them
/// still wait for its reply, so the model can pick a real one or stop.
fn no_reply_target(tx: &Transaction<'_>, sender: i64, reply_to: i64) -> Result<String, KernelError> {
    let mut stmt = tx.prepare_cached(
        "SELECT m.id, (m.needs_reply OR m.sender_scope = 'brief') AND NOT EXISTS (
             SELECT 1 FROM message r JOIN node rn ON rn.id = r.source_node
             WHERE r.reply_to = m.id AND rn.session_id = ?1)
         FROM delivery d JOIN message m ON m.id = d.message_id
         WHERE d.recipient = ?1 AND d.status <> 'refused' ORDER BY m.id DESC LIMIT 8",
    )?;
    let mut recent = stmt
        .query_map([sender], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, bool>(1)?)))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    recent.reverse();
    let list = |ids: Vec<i64>| ids.iter().map(|id| format!("#{id}")).collect::<Vec<_>>().join(", ");
    let awaiting: Vec<i64> = recent.iter().filter(|(_, open)| *open).map(|(id, _)| *id).collect();
    let head = format!("there is no message {reply_to} to reply to");
    if !awaiting.is_empty() {
        let all = list(recent.iter().map(|(id, _)| *id).collect());
        return Ok(format!(
            "{head}. Messages awaiting your reply: {}. Recent received messages: {all}",
            list(awaiting)
        ));
    }
    let mut replied = tx.prepare_cached(
        "SELECT DISTINCT r.reply_to FROM message r JOIN node rn ON rn.id = r.source_node
         JOIN delivery d ON d.message_id = r.reply_to AND d.recipient = ?1
         WHERE rn.session_id = ?1 ORDER BY r.reply_to DESC LIMIT 8",
    )?;
    let mut replied = replied
        .query_map([sender], |row| row.get::<_, i64>(0))?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    replied.reverse();
    let replied = if replied.is_empty() {
        String::new()
    } else {
        format!(" (already replied to: {})", list(replied))
    };
    Ok(format!(
        "{head}. You have no unanswered messages{replied}. Do not call send again. \
         Reply with no tool calls to end your turn"
    ))
}

/// Why run `run` may not post `args` again: it already sent the same post to the same target
/// since its last incoming message, or it already reported to the user and did no other work
/// since. `None` lets the post go out.
fn repeated_post(
    tx: &Transaction<'_>,
    sender: i64,
    call_node: i64,
    run: i64,
    args: &SendArgs,
) -> Result<Option<String>, KernelError> {
    let inbound: i64 = tx.query_row(
        "SELECT COALESCE(MAX(id), 0) FROM node
         WHERE session_id = ?1 AND id < ?2 AND kind IN ('user', 'inject')",
        params![sender, call_node],
        |row| row.get(0),
    )?;
    let prev: Option<(i64, i64, String, Option<i64>, bool)> = tx
        .query_row(
            "SELECT m.id, m.source_node, m.body, m.reply_to, m.needs_reply FROM message m
             JOIN node n ON n.id = m.source_node JOIN exec e ON e.call_node_id = m.source_node
             WHERE m.sender_scope = ?1 AND n.session_id = ?2 AND m.source_node > ?3
               AND m.source_node < ?4 AND e.run_id = ?5 AND e.state = 'done' AND m.target = ?6
             ORDER BY m.id DESC LIMIT 1",
            params![CALL_SCOPE, sender, inbound, call_node, run, args.to],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?, row.get(4)?)),
        )
        .optional()?;
    let Some((prev, source, body, reply_to, needs_reply)) = prev else {
        return Ok(None);
    };
    if body.trim() == args.body.trim() && reply_to == args.reply_to {
        return Ok(Some(format!(
            "message #{prev} with the same text was already delivered in this turn. \
             Do not send it again. Reply with no tool calls to end your turn"
        )));
    }
    if args.to != "user" || args.needs_reply || needs_reply {
        return Ok(None);
    }
    let worked: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM node n JOIN exec e ON e.call_node_id = n.id
         WHERE n.session_id = ?1 AND n.id > ?2 AND n.id < ?3 AND n.kind = 'tool_call'
           AND e.state = 'done' AND COALESCE(json_extract(n.meta_json, '$.tool'), '') <> ?4)",
        params![sender, source, call_node, crate::builtin::team::SEND],
        |row| row.get(0),
    )?;
    Ok((!worked).then(|| {
        format!(
            "message #{prev} was already delivered to user in this turn and no new work ran \
             since. Do not resend it. Reply with no tool calls to end your turn"
        )
    }))
}

/// Who wrote a post: a call of a member, or a person with the idempotency key of the command.
#[derive(Clone, Copy)]
enum Author<'a> {
    Call(i64),
    Brief {
        call: i64,
        member: i64,
    },
    System {
        source: i64,
        request: i64,
        member: i64,
    },
    Person {
        scope: &'a str,
        op: &'a str,
    },
}

/// Writes the post of `author` with a delivery to each frozen recipient, the team order and the
/// events of the recipients. Returns the post.
fn commit_post(
    tx: &Transaction<'_>,
    team: i64,
    author: Author<'_>,
    args: &SendArgs,
    recipients: &[Recipient],
    envs: &mut Vec<Envelope>,
) -> Result<i64, KernelError> {
    let (scope, op, source) = match author {
        Author::Call(call_node) => (CALL_SCOPE, call_node.to_string(), Some(call_node)),
        Author::Brief { call, member } => ("brief", format!("{call}:{member}"), Some(call)),
        Author::System {
            source,
            request,
            member,
        } => ("system", format!("{request}:{member}"), Some(source)),
        Author::Person { scope, op } => (scope, op.to_owned(), None),
    };
    tx.execute(
        "INSERT INTO message (sender_scope, op, body, target, reply_to, needs_reply, source_node, created_ms)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
        params![
            scope,
            op,
            args.body,
            args.to,
            args.reply_to,
            args.needs_reply,
            source,
            db::now_ms()
        ],
    )?;
    let message = tx.last_insert_rowid();
    if args.details != PostDetails::default() {
        let details = serde_json::to_string(&args.details)
            .map_err(|err| KernelError::Invalid(err.to_string()))?;
        tx.execute(
            "INSERT INTO team_question VALUES (?1, ?2)",
            params![message, details],
        )?;
    }
    let seq = next_seq(tx, team)?;
    // Each team numbers its own events, so a post to the lead of another team takes the next
    // number of that team there, once per team.
    let mut seqs = vec![(team, seq)];
    let origin = if let Some(source) = source {
        json!(tx.query_row(
            "SELECT s.uid FROM node n JOIN session s ON s.id = n.session_id WHERE n.id = ?1",
            [source],
            |row| row.get::<_, String>(0),
        )?)
    } else {
        Value::Null
    };
    for recipient in recipients {
        let status = if recipient.refused.is_some() {
            "refused"
        } else {
            "delivered"
        };
        tx.execute(
            "INSERT INTO delivery (message_id, recipient, status, reason) VALUES (?1, ?2, ?3, ?4)",
            params![message, recipient.session, status, recipient.refused],
        )?;
        if recipient.refused.is_some() {
            continue;
        }
        let addr = SessionAddr {
            session: recipient.uid.clone(),
            branch: "main".to_owned(),
        };
        let mut value = json!({ "message": message, "status": status });
        if recipient.team == team {
            value["seq"] = json!(seq);
        } else {
            let seq = match seqs.iter().find(|(other, _)| *other == recipient.team) {
                Some((_, seq)) => *seq,
                None => {
                    let seq = next_seq(tx, recipient.team)?;
                    seqs.push((recipient.team, seq));
                    seq
                }
            };
            // The receiving team learns who sent it and from which team, and nothing else.
            value["seq"] = json!(seq);
            value["from"] = origin.clone();
            value["from_team"] = json!(team);
        }
        envs.push(mail_event(tx, recipient.session, &addr, message, value)?);
    }
    // The sender's log holds every post it made, so each team sequence number is in some log
    // even when the post went to the person or reached nobody. A person has no session, so the
    // lead's log holds the posts of a person.
    let mut sent = json!({ "seq": seq, "message": message, "status": "sent", "to": args.to });
    let (sender, uid): (i64, String) = if let Some(source) = source {
        tx.query_row(
            "SELECT s.id, s.uid FROM node n JOIN session s ON s.id = n.session_id WHERE n.id = ?1",
            [source],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?
    } else {
        sent["person"] = Value::Bool(true);
        tx.query_row(
                "SELECT s.id, s.uid FROM team t JOIN session s ON s.id = t.lead_session_id
                 WHERE t.id = ?1",
                [team],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?
    };
    let addr = SessionAddr {
        session: uid,
        branch: "main".to_owned(),
    };
    envs.push(mail_event(tx, sender, &addr, message, sent)?);
    Ok(message)
}

/// Commits a cross-session `session_send` message to the lead of `target_team` with the caller's
/// `call_node` as `source_node`. Returns `Ok(Ok(message_id))` when delivered or `Ok(Err(reason))`
/// when refused by external inbox policy, archive state or exhausted wakes.
pub(in crate::kernel) fn session_send_in_tx(
    tx: &Transaction<'_>,
    target_team: i64,
    lead_id: i64,
    lead_uid: &str,
    caller_uid: &str,
    caller_team: Option<i64>,
    call_node: i64,
    body: &str,
    envs: &mut Vec<Envelope>,
) -> Result<Result<i64, String>, KernelError> {
    let (open, archived): (bool, bool) = tx.query_row(
        "SELECT t.receive_external, s.archived
         FROM team t JOIN session s ON s.id = t.lead_session_id
         WHERE t.id = ?1",
        [target_team],
        |row| Ok((row.get(0)?, row.get(1)?)),
    )?;
    if !open {
        return Ok(Err(NO_EXTERNAL.to_owned()));
    }
    if archived {
        return Ok(Err(ARCHIVED.to_owned()));
    }
    if super::budget::wakes_used(tx, target_team)? {
        return Ok(Err(WAKES_USED.to_owned()));
    }
    let op = call_node.to_string();
    let existing: Option<(i64, String, String)> = tx
        .query_row(
            "SELECT id, body, target FROM message WHERE sender_scope = ?1 AND op = ?2",
            params![SESSION_SEND_SCOPE, op],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    if let Some((id, prev_body, prev_target)) = existing {
        if prev_body != body || prev_target != lead_uid {
            return Ok(Err("this call already sent a different message".to_owned()));
        }
        return Ok(Ok(id));
    }
    tx.execute(
        "INSERT INTO message (sender_scope, op, body, target, reply_to, needs_reply, source_node, created_ms)
         VALUES (?1, ?2, ?3, ?4, NULL, 0, ?5, ?6)",
        params![SESSION_SEND_SCOPE, op, body, lead_uid, call_node, db::now_ms()],
    )?;
    let message = tx.last_insert_rowid();
    tx.execute(
        "INSERT INTO delivery (message_id, recipient, status, reason) VALUES (?1, ?2, 'delivered', NULL)",
        params![message, lead_id],
    )?;
    let seq = next_seq(tx, target_team)?;
    let addr = SessionAddr {
        session: lead_uid.to_owned(),
        branch: "main".to_owned(),
    };
    let mut value = json!({
        "seq": seq,
        "message": message,
        "status": "delivered",
        "from": caller_uid,
    });
    if let Some(from_team) = caller_team {
        value["from_team"] = json!(from_team);
    }
    envs.push(mail_event(tx, lead_id, &addr, message, value)?);
    Ok(Ok(message))
}

/// The receipt of a person's post, and whether an earlier command with its key made it.
pub(in crate::kernel) struct PersonPost {
    pub message: i64,
    pub receipt: Value,
    pub duplicate: bool,
}

/// Commits the post of a person to `targets` of `team` under the key `(scope, op)`. A target is
/// `lead`, `everyone`, which takes in the lead, or the session of one member. The recipients
/// are fixed now, and a recipient that left or was archived refuses the post. A key used before
/// returns its first receipt, and conflicts when the post differs. `attachments` holds the
/// blobs that ride with the post, as `blob::attachments` returns them.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel) fn person_post_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    scope: &str,
    op: &str,
    targets: &[String],
    body: &str,
    attachments: &[ContentPart],
    reply_to: Option<i64>,
    needs_reply: bool,
    selected_ids: &[String],
    envs: &mut Vec<Envelope>,
) -> Result<PersonPost, KernelError> {
    if body.trim().is_empty() && attachments.is_empty() && selected_ids.is_empty() {
        return Err(KernelError::Invalid("the post is empty".to_owned()));
    }
    if targets.is_empty() {
        return Err(KernelError::Invalid(
            "the post names no recipient".to_owned(),
        ));
    }
    let reply_target = if let Some(reply_to) = reply_to {
        let asked: Option<(String, bool)> = tx
            .query_row(
                "SELECT s.uid, m.needs_reply FROM message m JOIN node n ON n.id = m.source_node
             JOIN member x ON x.session_id = n.session_id JOIN session s ON s.id = x.session_id
             WHERE m.id = ?1 AND m.target = 'user' AND x.team_id = ?2",
                params![reply_to, team],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        let question = post_details(tx, reply_to)?;
        validate_answer(&question, selected_ids)?;
        match asked {
            Some((uid, true)) => Some(uid),
            Some((_, false)) => None,
            None => {
                return Err(KernelError::Invalid(format!(
                    "team {team} sent no message {reply_to} to reply to"
                )));
            }
        }
    } else {
        validate_answer(&PostDetails::default(), selected_ids)?;
        None
    };
    let targets = reply_target.as_ref().map_or(targets, std::slice::from_ref);
    let targets: Vec<_> = targets.iter().map(|target| canonical_target(tx, team, target))
        .collect::<Result<_, _>>()?;
    let args = SendArgs {
        to: targets.join(","),
        body: body.to_owned(),
        reply_to,
        needs_reply,
        details: PostDetails {
            selected_ids: selected_ids.to_vec(),
            ..PostDetails::default()
        },
    };
    let sent: Option<(i64, String, String, Option<i64>, bool)> = tx
        .query_row(
            "SELECT id, body, target, reply_to, needs_reply FROM message
             WHERE sender_scope = ?1 AND op = ?2",
            params![scope, op],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )
        .optional()?;
    if let Some((message, body, target, reply_to, needs_reply)) = sent {
        if (body, target, reply_to, needs_reply)
            != (
                args.body.clone(),
                args.to.clone(),
                args.reply_to,
                args.needs_reply,
            )
            || post_details(tx, message)? != args.details
            || blob::message_parts(tx, message)? != attachments
        {
            return Err(KernelError::Conflict(format!(
                "op {op} was used with a different post"
            )));
        }
        return Ok(PersonPost {
            message,
            receipt: receipt_value(tx, message)?,
            duplicate: true,
        });
    }
    let mut frozen: Vec<Recipient> = Vec::new();
    for target in &targets {
        if target.eq_ignore_ascii_case("user") {
            return Err(KernelError::Invalid(
                "a person posts to members of the team".to_owned(),
            ));
        }
        match recipients(tx, team, 0, target, true, None, false)? {
            Ok(found) => {
                for recipient in found {
                    if !frozen.iter().any(|seen| seen.session == recipient.session) {
                        frozen.push(recipient);
                    }
                }
            }
            Err(reason) => return Err(KernelError::Invalid(reason)),
        }
    }
    let message = commit_post(tx, team, Author::Person { scope, op }, &args, &frozen, envs)?;
    blob::bind_message(tx, message, attachments)?;
    Ok(PersonPost {
        message,
        receipt: receipt_value(tx, message)?,
        duplicate: false,
    })
}

/// The post a person's command with key `(scope, op)` committed, as `(id, body)`.
pub(in crate::kernel) fn person_post_of(
    tx: &Transaction<'_>,
    scope: &str,
    op: &str,
) -> Result<Option<(i64, String)>, KernelError> {
    Ok(tx
        .query_row(
            "SELECT id, body FROM message WHERE sender_scope = ?1 AND op = ?2",
            params![scope, op],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?)
}

/// Commits the brief that call `call_node` of the lead sends to the new member `member` with
/// uid `uid`. Returns the post.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel) fn brief_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    call_node: i64,
    member: i64,
    uid: &str,
    brief: &str,
    envs: &mut Vec<Envelope>,
) -> Result<i64, KernelError> {
    let args = SendArgs {
        to: uid.to_owned(),
        body: brief.to_owned(),
        reply_to: None,
        needs_reply: false,
        details: PostDetails::default(),
    };
    let recipient = Recipient {
        session: member,
        uid: uid.to_owned(),
        team,
        refused: None,
    };
    commit_post(
        tx,
        team,
        Author::Brief {
            call: call_node,
            member,
        },
        &args,
        &[recipient],
        envs,
    )
}

/// Commits a follow-up prompt sent by the lead as part of `handoff_member`.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel) fn handoff_prompt_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    call_node: i64,
    member: i64,
    uid: &str,
    prompt: &str,
    needs_reply: bool,
    envs: &mut Vec<Envelope>,
) -> Result<i64, KernelError> {
    let args = SendArgs {
        to: uid.to_owned(),
        body: prompt.to_owned(),
        reply_to: None,
        needs_reply,
        details: PostDetails::default(),
    };
    let recipient = Recipient {
        session: member,
        uid: uid.to_owned(),
        team,
        refused: None,
    };
    commit_post(tx, team, Author::Call(call_node), &args, &[recipient], envs)
}

/// The post call `call_node` committed, as `(id, body)`.
pub(in crate::kernel) fn post_of(
    tx: &Transaction<'_>,
    call_node: i64,
) -> Result<Option<(i64, String)>, KernelError> {
    Ok(tx
        .query_row(
            "SELECT id, body FROM message WHERE sender_scope = ?1 AND op = ?2",
            params![CALL_SCOPE, call_node.to_string()],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?)
}

/// Records that member `session` waits for a reply to `message`, a post it sent that asks for
/// one. The run of the call ends after its batch, and adopting a reply clears the wait.
pub(in crate::kernel) fn wait_in_tx(
    kernel: Option<&crate::kernel::SessionKernel>,
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    message: i64,
    envs: &mut Vec<Envelope>,
) -> Result<ToolOutput, KernelError> {
    let Some(team) = super::member_for(tx, session)? else {
        return Ok(ToolOutput::error("only a team member can wait"));
    };
    let post: Option<(String, bool)> = tx
        .query_row(
            "SELECT m.target, m.needs_reply OR m.sender_scope = 'brief' FROM message m
             JOIN node n ON n.id = m.source_node WHERE m.id = ?1 AND n.session_id = ?2",
            params![message, session],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    let Some((target, needs_reply)) = post else {
        return Ok(ToolOutput::error(format!(
            "there is no message {message} of yours to wait for"
        )));
    };
    if !needs_reply {
        return Ok(ToolOutput::error(format!(
            "message {message} does not ask for a reply"
        )));
    }
    if target != "user" {
        let reached: bool = tx.query_row(
            "SELECT EXISTS (SELECT 1 FROM delivery WHERE message_id = ?1 AND status <> 'refused')",
            [message], |row| row.get(0),
        )?;
        if !reached {
            return Ok(ToolOutput::error(format!("message {message} reached no recipient")));
        }
    }
    let answered: bool = tx.query_row(
        "SELECT EXISTS (SELECT 1 FROM message reply CROSS JOIN delivery d ON d.message_id = reply.id
         WHERE reply.reply_to = ?1 AND d.recipient = ?2 AND d.status <> 'refused')",
        params![message, session],
        |row| row.get(0),
    )?;
    if answered {
        return Ok(ToolOutput::ok(json!({ "answered": message }).to_string()));
    }
    let wait = json!({ "kind": "inbox", "target": target, "request_id": message });
    tx.execute(
        "UPDATE member SET wait_for = ?1 WHERE session_id = ?2",
        params![wait.to_string(), session],
    )?;
    let seq = next_seq(tx, team)?;
    envs.push(tree::log(
        tx,
        session,
        None,
        addr,
        None,
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "team_wake".to_owned(),
            plugin_id: TEAM_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(addr.session.clone()),
            value: json!({
                "seq": seq,
                "status": "wait",
                "kind": "inbox",
                "target": target,
                "request_id": message,
            }),
        },
    )?);
    acknowledge_closed_recipients(kernel, tx, Some(session), None, AckMode::Closed, envs)?;
    Ok(ToolOutput::ok(
        json!({ "waiting_for": message }).to_string(),
    ))
}

fn canonical_target(tx: &Transaction<'_>, team: i64, target: &str) -> Result<String, KernelError> {
    let lower = target.to_ascii_lowercase();
    match lower.as_str() {
        "user" | "lead" | "everyone" => return Ok(lower),
        "all" => return Ok("everyone".to_owned()),
        _ => {}
    }
    let uid = tx.query_row(
        "SELECT s.uid FROM member m JOIN session s ON s.id = m.session_id
         WHERE m.team_id = ?1 AND (s.uid = ?2 OR
             (m.started_by IS NOT NULL AND s.title = ?2 COLLATE NOCASE))
         ORDER BY (s.uid = ?2) DESC, s.id LIMIT 1",
        params![team, target], |row| row.get::<_, String>(0),
    ).optional()?;
    Ok(uid.unwrap_or_else(|| target.to_owned()))
}

/// Freezes the recipients of a post when it is sent. `Err` carries the reason the post cannot
/// go out at all.
///
/// A target outside the team must be the lead of another team. All teams of one harness database
/// belong to one host and one person, so each can reach the others unless it turned that off.
/// For a model post, authority tier and same-workspace boundaries run first and fail closed before
/// hop, `reply_to` and wake checks. The lead refuses a post when its team takes no posts from other
/// teams, when it is archived, and, for a post of a model, when its team used its wakes. A person's
/// post never counts against wakes.
fn recipients(
    tx: &Transaction<'_>,
    team: i64,
    sender: i64,
    to: &str,
    from_person: bool,
    reply_to: Option<i64>,
    needs_reply: bool,
) -> Result<Result<Vec<Recipient>, String>, KernelError> {
    let row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<Recipient> {
        let exited = row.get::<_, String>(2)? != "active";
        let archived: bool = row.get(3)?;
        Ok(Recipient {
            session: row.get(0)?,
            uid: row.get(1)?,
            team,
            refused: if exited {
                Some("the member left the team")
            } else if archived {
                Some(ARCHIVED)
            } else {
                None
            },
        })
    };
    const MEMBERS: &str = "SELECT m.session_id, s.uid, m.status, s.archived
        FROM member m JOIN session s ON s.id = m.session_id WHERE m.team_id = ?1";
    let one = match to.to_ascii_lowercase().as_str() {
        "user" => return Ok(Ok(Vec::new())),
        "everyone" => {
            // The roster is fixed now: every other member still in the team, idle or not.
            let mut stmt = tx.prepare_cached(&format!(
                "{MEMBERS} AND m.session_id != ?2 AND m.status = 'active' AND s.archived = 0
                 ORDER BY m.session_id"
            ))?;
            let everyone = stmt
                .query_map(params![team, sender], row)?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            if everyone.is_empty() {
                return Ok(Err("nobody else is in the team".to_owned()));
            }
            return Ok(Ok(everyone));
        }
        "lead" => tx
            .query_row(
                &format!(
                    "{MEMBERS} AND m.session_id = (SELECT lead_session_id FROM team WHERE id = ?1)"
                ),
                [team],
                row,
            )
            .optional()?,
        _ => tx
            .query_row(
                &format!("{MEMBERS} AND (s.uid = ?2 OR (m.started_by IS NOT NULL
                    AND s.title = ?2 COLLATE NOCASE)) ORDER BY (s.uid = ?2) DESC, m.session_id LIMIT 1"),
                params![team, to],
                row,
            )
            .optional()?,
    };
    let one = match one {
        Some(recipient) => Some(recipient),
        None => {
            let lead: Option<(i64, i64, bool, bool)> = tx
                .query_row(
                    "SELECT s.id, t.id, t.receive_external, s.archived
                     FROM team t JOIN session s ON s.id = t.lead_session_id
                     WHERE s.uid = ?1 AND t.id <> ?2",
                    params![to, team],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                )
                .optional()?;
            match lead {
                Some((session, other, open, archived)) => {
                    if !from_person {
                        let own_lead_id: i64 = tx.query_row(
                            "SELECT lead_session_id FROM team WHERE id = ?1",
                            [team],
                            |row| row.get(0),
                        )?;
                        if let Some(reason) =
                            super::super::session_tools::check_cross_team_send_escalation(
                                tx,
                                own_lead_id,
                                session,
                            )?
                        {
                            return Ok(Err(reason.to_owned()));
                        }
                        let hop = super::super::session_tools::caller_send_hop_for_session(
                            tx, sender,
                        )?
                        .max(super::super::session_tools::caller_send_hop_for_session(
                            tx,
                            own_lead_id,
                        )?);
                        let answering_needs_reply = if let Some(reply_id) = reply_to
                            && !needs_reply
                        {
                            tx.query_row(
                                "SELECT EXISTS(
                                     SELECT 1 FROM message m
                                     JOIN node n ON n.id = m.source_node
                                     JOIN member src ON src.session_id = n.session_id
                                     JOIN delivery d ON d.message_id = m.id
                                     WHERE m.id = ?1
                                       AND m.needs_reply = 1
                                       AND src.team_id = ?2
                                       AND d.recipient IN (?3, ?4)
                                       AND d.status <> 'refused'
                                       AND NOT EXISTS (
                                           SELECT 1 FROM message r
                                           JOIN node rn ON rn.id = r.source_node
                                           JOIN member rm ON rm.session_id = rn.session_id
                                           WHERE r.reply_to = m.id
                                             AND rm.team_id = ?5
                                       )
                                 )",
                                params![reply_id, other, sender, own_lead_id, team],
                                |row| row.get::<_, bool>(0),
                            )?
                        } else {
                            false
                        };
                        if !answering_needs_reply
                            && hop >= super::super::session_tools::MAX_SESSION_SEND_HOPS
                        {
                            return Ok(Err(format!(
                                "cross-session send depth limit ({}) reached",
                                super::super::session_tools::MAX_SESSION_SEND_HOPS
                            )));
                        }
                    }
                    let refused = if !open {
                        Some(NO_EXTERNAL)
                    } else if archived {
                        Some(ARCHIVED)
                    } else if !from_person && super::budget::wakes_used(tx, other)? {
                        Some(WAKES_USED)
                    } else {
                        None
                    };
                    Some(Recipient {
                        session,
                        uid: to.to_owned(),
                        team: other,
                        refused,
                    })
                }
                None => None,
            }
        }
    };
    Ok(match one {
        None => Err(format!(
            "{to} is not a member of this team or the lead of another team"
        )),
        Some(recipient) if recipient.session == sender => {
            Err("a member cannot send to itself".to_owned())
        }
        Some(recipient) => Ok(vec![recipient]),
    })
}

/// The receipt of post `message`: each recipient with its status, or the person. A recipient
/// that adopted the post still shows `delivered`, so a replay returns the first receipt and the
/// sender never learns when its post was read.
fn receipt(tx: &Transaction<'_>, message: i64, to: &str) -> Result<ToolOutput, KernelError> {
    if to == "user" {
        return Ok(ToolOutput::ok(
            json!({ "message": message, "to": "user", "status": "delivered" }).to_string(),
        ));
    }
    let content = receipt_value(tx, message)?;
    // Nothing reached anyone, so the call failed even though the post is on record.
    let refused = content["deliveries"]
        .as_array()
        .is_some_and(|deliveries| deliveries.iter().all(|entry| entry["status"] == "refused"));
    if refused {
        return Ok(ToolOutput::error(content.to_string()));
    }
    Ok(ToolOutput::ok(content.to_string()))
}

/// The deliveries of post `message` as its sender sees them: `{message, deliveries}`.
fn receipt_value(tx: &Transaction<'_>, message: i64) -> Result<Value, KernelError> {
    let mut stmt = tx.prepare_cached(
        "SELECT s.uid, CASE d.status WHEN 'refused' THEN 'refused' ELSE 'delivered' END, d.reason
         FROM delivery d JOIN session s ON s.id = d.recipient
         WHERE d.message_id = ?1 ORDER BY d.recipient",
    )?;
    let deliveries = stmt
        .query_map([message], |row| {
            let mut entry =
                json!({ "to": row.get::<_, String>(0)?, "status": row.get::<_, String>(1)? });
            if let Some(reason) = row.get::<_, Option<String>>(2)? {
                entry["reason"] = Value::String(reason);
            }
            Ok(entry)
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(json!({ "message": message, "deliveries": deliveries }))
}

/// Whether posts wait for the member session `session` to adopt them.
pub(in crate::kernel) fn waiting(
    conn: &rusqlite::Connection,
    session: i64,
) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM delivery WHERE recipient = ?1 AND status = 'delivered')",
        [session],
        |row| row.get(0),
    )?)
}

/// A post that waits for its recipient.
pub(in crate::kernel) struct Waiting {
    message: i64,
    body: String,
    reply_to: Option<i64>,
    needs_reply: bool,
    /// The member session that sent it, or `None` for a person.
    sender: Option<String>,
    sender_name: Option<String>,
    system: bool,
    from_session_send: bool,
    cross_team: bool,
    details: PostDetails,
    /// The blobs a person attached, in slot order.
    attachments: Vec<ContentPart>,
}

/// The posts that wait for `session`, in post order.
pub(in crate::kernel) fn waiting_posts(
    tx: &Transaction<'_>,
    session: i64,
) -> Result<Vec<Waiting>, KernelError> {
    let recipient_team = super::member_for(tx, session)?;
    let mut stmt = tx.prepare_cached(
        "SELECT m.id, m.body, m.reply_to, m.needs_reply, s.uid,
                CASE WHEN sender.session_id IS NOT NULL AND sender.started_by IS NULL THEN 'lead' ELSE s.title END,
                m.sender_scope = 'system',
                m.sender_scope = 'session_send',
                sender.team_id
         FROM delivery d
         JOIN message m ON m.id = d.message_id
         LEFT JOIN node n ON n.id = m.source_node LEFT JOIN session s ON s.id = n.session_id
         LEFT JOIN member sender ON sender.session_id = s.id
         WHERE d.recipient = ?1 AND d.status = 'delivered' ORDER BY m.id",
    )?;
    let mut posts = stmt
        .query_map([session], |row| {
            let sender_team: Option<i64> = row.get(8)?;
            let cross_team = sender_team.is_some() && sender_team != recipient_team;
            Ok(Waiting {
                message: row.get(0)?,
                body: row.get(1)?,
                reply_to: row.get(2)?,
                needs_reply: row.get(3)?,
                sender: row.get(4)?,
                sender_name: row.get(5)?,
                system: row.get(6)?,
                from_session_send: row.get(7)?,
                cross_team,
                details: PostDetails::default(),
                attachments: Vec::new(),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    for post in &mut posts {
        if post.reply_to.is_some() {
            post.details = post_details(tx, post.message)?;
        }
        if post.sender.is_none() {
            post.attachments = blob::message_parts(tx, post.message)?;
        }
    }
    Ok(posts)
}

/// Adopts every post that waits for the session of the running `start` after its tail. An
/// archived session refuses the posts instead. Returns the new nodes.
pub(in crate::kernel) fn adopt_in_tx(
    tx: &Transaction<'_>,
    addr: &SessionAddr,
    start: &RunStart,
    envs: &mut Vec<Envelope>,
) -> Result<Vec<i64>, KernelError> {
    let Some(team) = super::member_for(tx, start.session_id)? else {
        return Ok(Vec::new());
    };
    let posts = waiting_posts(tx, start.session_id)?;
    if posts.is_empty() {
        return Ok(Vec::new());
    }
    if archived(tx, start.session_id)? {
        refuse_in_tx(tx, team, start.session_id, addr, ARCHIVED, envs)?;
        return Ok(Vec::new());
    }
    let (ids, fenced) = append_chain(
        tx,
        addr,
        start,
        post_nodes(&posts),
        &post_attachments(&posts),
        envs,
    )?;
    if fenced || ids.len() != posts.len() {
        return Err(KernelError::Stale(
            "the run lost its branch while adopting posts".into(),
        ));
    }
    adopted_in_tx(tx, team, start.session_id, addr, &posts, &ids, envs)?;
    Ok(ids)
}

pub(in crate::kernel) fn archived(
    conn: &rusqlite::Connection,
    session: i64,
) -> Result<bool, KernelError> {
    Ok(conn.query_row(
        "SELECT archived FROM session WHERE id = ?1",
        [session],
        |row| row.get(0),
    )?)
}

impl Waiting {
    /// Whether a person wrote the post.
    pub(in crate::kernel) fn from_person(&self) -> bool {
        self.sender.is_none()
    }

    pub(in crate::kernel) fn is_system(&self) -> bool {
        self.system
    }
}

/// Records on the member's log that its posts wait because the team used its wakes. The posts
/// stay `delivered`, so a person's post or a higher limit lets them through later.
pub(in crate::kernel) fn wake_refused_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    session: i64,
    addr: &SessionAddr,
    limit: u64,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let seq = next_seq(tx, team)?;
    envs.push(tree::log(
        tx,
        session,
        None,
        addr,
        None,
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "team_wake".to_owned(),
            plugin_id: TEAM_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(addr.session.clone()),
            value: json!({ "seq": seq, "status": "wake_limit", "limit": limit }),
        },
    )?);
    Ok(())
}

/// Records on the member's log that the kernel accepted a person's stop of its run `run`. The
/// run ends after the commit, so the event says `stopping`, as the command's receipt does.
pub(in crate::kernel) fn stopped_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    session: i64,
    addr: &SessionAddr,
    run: i64,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let seq = next_seq(tx, team)?;
    envs.push(tree::log(
        tx,
        session,
        None,
        addr,
        Some(run),
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "team_run".to_owned(),
            plugin_id: TEAM_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(addr.session.clone()),
            value: json!({ "seq": seq, "status": "stopping", "run": run }),
        },
    )?);
    Ok(())
}

/// Records on the member's log that its run `run` ended with terminal `status`.
#[allow(clippy::too_many_arguments)]
pub(in crate::kernel) fn run_closed_in_tx(
    kernel: Option<&crate::kernel::SessionKernel>,
    tx: &Transaction<'_>,
    team: i64,
    session: i64,
    addr: &SessionAddr,
    run: i64,
    status: &str,
    error: Option<&str>,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let seq = next_seq(tx, team)?;
    let mut value = json!({
        "seq": seq,
        "status": "run_closed",
        "run": run,
        "run_status": status,
    });
    if let Some(error) = error {
        value["error"] = json!(error);
    }
    envs.push(tree::log(
        tx,
        session,
        None,
        addr,
        Some(run),
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "team_run".to_owned(),
            plugin_id: TEAM_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(addr.session.clone()),
            value,
        },
    )?);
    acknowledge_closed_recipients(kernel, tx, None, Some(session), AckMode::Closed, envs)?;
    Ok(())
}

pub(super) fn post_details(
    conn: &rusqlite::Connection,
    message: i64,
) -> Result<PostDetails, KernelError> {
    let options: Option<String> = conn
        .query_row(
            "SELECT details_json FROM team_question WHERE message_id = ?1",
            [message],
            |row| row.get(0),
        )
        .optional()?;
    options
        .map(|raw| serde_json::from_str(&raw).map_err(|err| KernelError::Invalid(err.to_string())))
        .transpose()
        .map(Option::unwrap_or_default)
}

fn validate_answer(question: &PostDetails, selected: &[String]) -> Result<(), KernelError> {
    let mut ids = std::collections::HashSet::new();
    let valid = (question.multiple || selected.len() <= 1)
        && (question.options.is_empty() || !selected.is_empty() || question.allow_custom)
        && selected
            .iter()
            .all(|id| ids.insert(id) && question.options.iter().any(|option| &option.id == id));
    if !valid {
        return Err(KernelError::Invalid(
            "select an allowed answer to this question".into(),
        ));
    }
    Ok(())
}

/// Which unanswered requests get a notice once their recipient stops. A request the sender waits
/// for always does. A request whose sending run broke off before it waited depends on the mode.
#[derive(Clone, Copy)]
pub(in crate::kernel) enum AckMode {
    /// A recipient closed, retired or a wait began. The notice goes out only when the sending run
    /// failed, was interrupted or reached its step budget and the recipient finished its run. It
    /// wakes an idle sender, and a sender in a later turn adopts it at its next step.
    Closed,
    /// The sender wakes for posts or a job. Every request a broken-off run of the sender left
    /// gets a notice for each stopped recipient, and the new turn adopts it at once.
    Sweep,
}

/// A wait can be recorded before or after the recipient closes. Both paths use the same
/// durable check so a real reply or a previously committed system reply always wins. The caller
/// sets `waiter` or `recipient`, and the query reads only the requests of that session.
pub(in crate::kernel) fn acknowledge_closed_recipients(
    kernel: Option<&crate::kernel::SessionKernel>,
    tx: &Transaction<'_>,
    waiter: Option<i64>,
    recipient: Option<i64>,
    mode: AckMode,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    debug_assert!(waiter.is_some() || recipient.is_some());
    let sql = ack_sql(waiter.is_some());
    let sweep = matches!(mode, AckMode::Sweep);
    let mut stmt = tx.prepare_cached(&sql)?;
    let mut rows = stmt.query(params![waiter, recipient, sweep])?;
    let mut handled = std::collections::HashSet::new();
    while let Some(row) = rows.next()? {
        let request: i64 = row.get(0)?;
        let Some(source) = row.get::<_, Option<i64>>(11)? else {
            continue;
        };
        if !handled.insert(request) {
            continue;
        }
        let member: i64 = row.get(4)?;
        let name: String = row.get(6)?;
        let member_uid: String = row.get(7)?;
        let member_status: String = row.get(8)?;
        let run_status: String = row.get(9)?;
        let run_reason: Option<String> = row.get(10)?;
        let error_summary = row
            .get::<_, Option<String>>(12)?
            .and_then(|raw| super::super::sanitize_run_error(&raw));
        let name = if name.is_empty() { "lead" } else { &name };
        let status_label = super::super::run_status_label(&run_status, run_reason.as_deref());
        let to = Recipient {
            session: row.get(1)?,
            uid: row.get(2)?,
            team: row.get(3)?,
            refused: None,
        };
        let status_detail = match error_summary {
            Some(summary) => format!("{status_label}: {summary}"),
            None => status_label.to_owned(),
        };
        let body = if member_status == "active" {
            let mut details = Vec::new();
            let used = tree::latest_usage(tx, member, "main").ok().flatten().map(|u| u.used);
            if let Some(k) = kernel {
                let head: Option<i64> = tx.query_row(
                    "SELECT head_node_id FROM branch WHERE session_id = ?1 AND id = 'main'", [member], |r| r.get(0),
                ).optional().ok().flatten().flatten();
                let nodes = tree::path(tx, &member_uid, head).unwrap_or_default();
                match k.member_context_summary(&nodes, used) {
                    (Some(u), Some(w), _, _) => details.push(format!("context {u}/{w} tokens")),
                    (Some(u), None, _, _) => details.push(format!("context {u} tokens")),
                    _ => {}
                }
            } else if let Some(u) = used {
                details.push(format!("context {u} tokens"));
            }
            let files = super::feed::recorded_stats(tx, member).map(|s| s.files).unwrap_or(0);
            if files > 0 {
                details.push(format!("{files} modified {} in workspace", if files == 1 { "file" } else { "files" }));
            }
            let extra = if details.is_empty() { String::new() } else { format!(" ({})", details.join(", ")) };
            format!("[System: member {name} ended run ({status_detail}) without replying to message #{request}. {name} is idle{extra}. Its history and workspace copy are kept. Send to {name} to continue, or use handoff_member to hand off and continue (optionally with another model).]")
        } else {
            format!("[System: member {name} ended run ({status_detail}) without replying to message #{request}]")
        };
        let args = SendArgs {
            to: to.uid.clone(),
            body,
            reply_to: Some(request),
            needs_reply: false,
            details: PostDetails::default(),
        };
        commit_post(
            tx,
            row.get(5)?,
            Author::System {
                source,
                request,
                member,
            },
            &args,
            &[to],
            envs,
        )?;
        // A broadcast message still has viable recipients. One system receipt is enough to wake
        // the waiter and report the ended run.
    }
    Ok(())
}

/// The query of `acknowledge_closed_recipients`. It first collects the (request, waiter) pairs of
/// the given session: the requests a session sent or waits for, or the requests delivered to it.
/// Every lookup uses an index, so other teams and sessions never add to its cost.
pub(super) fn ack_sql(by_waiter: bool) -> String {
    let seeds = if by_waiter {
        "SELECT m.id, sn.session_id FROM node sn JOIN message m ON m.source_node = sn.id
         WHERE sn.session_id = ?1
         UNION SELECT json_extract(wait_for, '$.request_id'), session_id FROM member WHERE session_id = ?1"
    } else {
        // `+` drops the column affinity so the comparison can use `idx_member_wait`.
        "SELECT d.message_id, sn.session_id FROM delivery d JOIN message m ON m.id = d.message_id
         JOIN node sn ON sn.id = m.source_node WHERE d.recipient = ?2
         UNION SELECT d.message_id, w.session_id FROM delivery d
         JOIN member w ON json_extract(w.wait_for, '$.request_id') = +d.message_id WHERE d.recipient = ?2"
    };
    format!(
        "WITH pair(request_id, waiter_id) AS ({seeds})
         SELECT request.id, waiter.session_id, ws.uid, waiter.team_id,
                recipient.session_id, recipient.team_id, rs.title, rs.uid, recipient.status,
                CASE WHEN recipient.status = 'exited' THEN 'exited' ELSE r.status END,
                r.reason,
                COALESCE(r.tail_node_id, b.head_node_id),
                CASE WHEN recipient.status = 'exited' OR r.status <> 'failed' THEN NULL ELSE NULLIF(r.error_text, '') END
         FROM pair CROSS JOIN message request ON request.id = pair.request_id
         JOIN member waiter ON waiter.session_id = pair.waiter_id
         JOIN session ws ON ws.id = waiter.session_id
         JOIN delivery d ON d.message_id = request.id
         JOIN member recipient ON recipient.session_id = d.recipient
         JOIN session rs ON rs.id = recipient.session_id
         JOIN branch b ON b.session_id = recipient.session_id AND b.id = 'main'
         LEFT JOIN run r ON r.id = (SELECT x.id FROM run x WHERE x.session_id = recipient.session_id
             ORDER BY x.id DESC LIMIT 1)
         LEFT JOIN exec e ON e.call_node_id = request.source_node
         LEFT JOIN run wr ON wr.id = e.run_id
         WHERE (?1 IS NULL OR waiter.session_id = ?1) AND (?2 IS NULL OR recipient.session_id = ?2)
           AND waiter.status = 'active' AND NOT ws.archived
           AND (request.needs_reply OR request.sender_scope = 'brief')
           AND (recipient.status = 'exited' OR (r.status IN ('done', 'failed', 'aborted', 'interrupted')
                AND d.status = 'picked_up' AND d.adopted_node <= r.tail_node_id))
           AND NOT EXISTS (SELECT 1 FROM run WHERE session_id = recipient.session_id
                AND {live} AND recipient.status = 'active')
           AND NOT EXISTS (SELECT 1 FROM message reply
               CROSS JOIN delivery rd ON rd.message_id = reply.id AND rd.recipient = waiter.session_id
               WHERE reply.reply_to = request.id AND rd.status <> 'refused')
           AND (json_extract(waiter.wait_for, '$.request_id') = request.id
                OR ((wr.status IN ('failed', 'aborted', 'interrupted')
                     OR (wr.status = 'done' AND wr.reason IS NOT NULL))
                    AND (?3 OR (wr.status <> 'aborted' AND recipient.status = 'active'
                        AND r.status = 'done'))))
         ORDER BY request.id, recipient.session_id",
        live = super::super::LIVE,
    )
}

/// Turns the delivery of each post `picked_up` with the node `ids` holds for it. A post from a
/// member became an `inject` node that names its sender, and a post from a person a `user`
/// node. A delivery turns `picked_up` once, so a post is never adopted twice.
pub(in crate::kernel) fn adopted_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    session: i64,
    addr: &SessionAddr,
    posts: &[Waiting],
    ids: &[i64],
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    for (post, id) in posts.iter().zip(ids) {
        let adopted = tx.execute(
            "UPDATE delivery SET status = 'picked_up', adopted_node = ?1
             WHERE message_id = ?2 AND recipient = ?3 AND status = 'delivered'",
            params![id, post.message, session],
        )?;
        if adopted != 1 {
            return Err(KernelError::Stale(format!(
                "post {} was adopted twice",
                post.message
            )));
        }
        let seq = next_seq(tx, team)?;
        envs.push(mail_event(
            tx,
            session,
            addr,
            post.message,
            json!({ "seq": seq, "message": post.message, "status": "picked_up", "node": id }),
        )?);
        // A reply ends the wait for the post it answers.
        if let Some(reply_to) = post.reply_to {
            tx.execute(
                "UPDATE member SET wait_for = NULL
                 WHERE session_id = ?1 AND json_extract(wait_for, '$.request_id') = ?2",
                params![session, reply_to],
            )?;
        }
    }
    Ok(())
}

/// Why an archived member refuses a post.
pub(in crate::kernel) const ARCHIVED: &str = "the member session is archived";

/// Refuses every post that waits for `session` with `reason`.
pub(in crate::kernel) fn refuse_in_tx(
    tx: &Transaction<'_>,
    team: i64,
    session: i64,
    addr: &SessionAddr,
    reason: &str,
    envs: &mut Vec<Envelope>,
) -> Result<(), KernelError> {
    let refused = {
        let mut stmt = tx.prepare_cached(
            "UPDATE delivery SET status = 'refused', reason = ?2
             WHERE recipient = ?1 AND status = 'delivered' RETURNING message_id",
        )?;
        stmt.query_map(params![session, reason], |row| row.get::<_, i64>(0))?
            .collect::<rusqlite::Result<Vec<_>>>()?
    };
    for message in refused {
        let seq = next_seq(tx, team)?;
        envs.push(mail_event(
            tx,
            session,
            addr,
            message,
            json!({ "seq": seq, "message": message, "status": "refused", "reason": reason }),
        )?);
    }
    Ok(())
}

/// The nodes the posts become. The kernel writes who sent each in front of its text.
pub(in crate::kernel) fn post_nodes(posts: &[Waiting]) -> Vec<ChainNode> {
    posts.iter().map(node).collect()
}

/// The blobs each node of `post_nodes` binds, in the same order.
pub(in crate::kernel) fn post_attachments(posts: &[Waiting]) -> Vec<Vec<ContentPart>> {
    posts.iter().map(|post| post.attachments.clone()).collect()
}

fn node(post: &Waiting) -> ChainNode {
    let Some(sender) = &post.sender else {
        let meta = json!({
            "message": post.message,
            "reply_to": post.reply_to,
            "selected_ids": post.details.selected_ids,
        });
        let body = if let Some(reply_to) = post.reply_to {
            let selected = post.details.selected_ids.join(", ");
            if selected.is_empty() {
                post.body.clone()
            } else {
                format!(
                    "Answer to message #{reply_to} (selected {selected}):\n{}",
                    post.body
                )
            }
        } else {
            post.body.clone()
        };
        // The user node keeps its full content, as a prompt with attachments does.
        let content: Vec<_> = std::iter::once(ContentPart::Text { text: body.clone() })
            .chain(post.attachments.iter().cloned())
            .collect();
        let meta = super::super::content_meta(&content, Some(meta));
        return (NodeKind::User, None, None, None, body, meta);
    };
    let clean_name = post
        .sender_name
        .as_deref()
        .map(|raw| {
            raw.chars()
                .filter(|c| !c.is_control())
                .collect::<String>()
                .trim()
                .to_owned()
        })
        .filter(|name| {
            !name.is_empty()
                && !name.eq_ignore_ascii_case("user")
                && !name.eq_ignore_ascii_case("system")
        });
    let name = clean_name.as_deref().unwrap_or(sender);
    let mut header = format!("Message #{} from {name} ({sender})", post.message);
    if let Some(reply_to) = post.reply_to {
        header.push_str(&format!(", in reply to #{reply_to}"));
    }
    if post.needs_reply {
        header.push_str(", needs a reply");
    }
    let mut meta = json!({
        "message": post.message,
        "from": sender,
        "reply_to": post.reply_to,
        "needs_reply": post.needs_reply,
    });
    if post.from_session_send {
        meta["from_session"] = json!(sender);
        meta["hop"] = json!(1);
    } else if post.cross_team {
        meta["hop"] = json!(1);
    }
    let body = format!("{header}:\n{}", post.body);
    (NodeKind::Inject, None, None, None, body, Some(meta))
}

pub(in crate::kernel) fn member_event(
    tx: &Transaction<'_>,
    team: i64,
    session: i64,
    addr: &SessionAddr,
    kind: &str,
    mut value: Value,
    run: Option<i64>,
) -> Result<Envelope, KernelError> {
    value["seq"] = json!(next_seq(tx, team)?);
    value["status"] = json!(kind);
    tree::log(
        tx,
        session,
        None,
        addr,
        run,
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "team_run".to_owned(),
            plugin_id: TEAM_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(addr.session.clone()),
            value,
        },
    )
}

pub(super) fn next_seq(tx: &Transaction<'_>, team: i64) -> Result<i64, KernelError> {
    Ok(tx.query_row(
        "UPDATE team SET seq = seq + 1 WHERE id = ?1 RETURNING seq",
        [team],
        |row| row.get(0),
    )?)
}

fn mail_event(
    tx: &Transaction<'_>,
    session: i64,
    addr: &SessionAddr,
    message: i64,
    value: Value,
) -> Result<Envelope, KernelError> {
    tree::log(
        tx,
        session,
        None,
        addr,
        None,
        ServerEvent::DocPatch {
            session_uid: addr.session.clone(),
            scope: "team_mail".to_owned(),
            plugin_id: TEAM_TOOLS.to_owned(),
            branch_id: Some(addr.branch.clone()),
            key: Some(message.to_string()),
            value,
        },
    )
}
