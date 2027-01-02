//! What a person reads of a team: a snapshot of its members, waits and posts, and the ordered
//! events after a team sequence number.
//!
//! A post shows its committed body and delivery states. Raw drafts, reasoning and tool output
//! stay in the member session. The journal replays committed entries, and live pulses coalesce
//! the latest activity and diff counts separately.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::time::Duration;

use rusqlite::{Connection, OptionalExtension, params};
use serde_json::{Map, Value, json};
use tokio::sync::{broadcast, mpsc};

use crate::kernel::{TeamSignal, KernelError, SessionKernel, path_input, tree};
use vf_harness_proto::events::{ServerEvent, TeamPreset};
use vf_harness_proto::session::SpeedTotals;
use vf_harness_proto::tree::{Node, SessionAddr};

/// Posts each part of a snapshot shows at most, newest kept.
const POSTS: usize = 200;
/// Stopped or failed runs the main view shows at most, newest kept.
const RUNS: usize = 50;
/// Change log scopes of team events. Each of their entries carries the team sequence number.
/// `EVENTS` and the predicate of `idx_change_log_team` spell the same list.
const SCOPES: [&str; 3] = ["team_mail", "team_wake", "team_run"];

/// The team events of members of team `?1` after team sequence number `?2`. Its scope filter is
/// the predicate of `idx_change_log_team` word for word, with literals and not parameters, so
/// each member's events are one range of that index.
pub(super) const EVENTS: &str = "SELECT json_extract(c.payload_json, '$.ev.value.seq') AS team_seq,
        s.uid, json_extract(c.payload_json, '$.ev.value'), c.seq
     FROM member m JOIN change_log c ON c.session_id = m.session_id
     JOIN session s ON s.id = c.session_id
     WHERE m.team_id = ?1
       AND json_extract(c.payload_json, '$.ev.scope') IN ('team_mail', 'team_wake', 'team_run')
       AND json_extract(c.payload_json, '$.ev.value.seq') > ?2
     ORDER BY team_seq, c.seq";

use vf_harness_proto::team::{
    ExternalLeadOption, TeamActivityEventKind, TeamChangeRow, TeamDeliveryView as DeliveryView, TeamDiffStats,
    TeamJournalEvent, TeamMemberActivityEvent, TeamMemberRun as MemberRun,
    TeamMemberView as MemberView, TeamPatchState, TeamPostView as PostView, TeamWait,
};
pub(super) use vf_harness_proto::team::{TeamEvent, TeamFeedEntry as MainEntry, TeamSnapshot};

/// The events of one team in order. It ends when the team's kernel stops.
pub struct TeamStream {
    rx: mpsc::Receiver<TeamEvent>,
}

impl TeamStream {
    pub async fn next(&mut self) -> Option<TeamEvent> {
        self.rx.recv().await
    }
}

fn lead_of(conn: &Connection, team: i64) -> Result<String, KernelError> {
    conn.query_row(
        "SELECT s.uid FROM team t JOIN session s ON s.id = t.lead_session_id WHERE t.id = ?1",
        [team],
        |row| row.get(0),
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("team {team}")))
}

/// The session id of the lead of `team`.
pub(super) fn lead_id(conn: &Connection, team: i64) -> Result<i64, KernelError> {
    conn.query_row(
        "SELECT lead_session_id FROM team WHERE id = ?1",
        [team],
        |row| row.get(0),
    )
    .optional()?
    .ok_or_else(|| KernelError::NotFound(format!("team {team}")))
}

struct MemberContextInput {
    nodes: Vec<Node>,
    used: Option<u64>,
    applied: Option<String>,
    applied_paths: Vec<String>,
    workspace: String,
}

struct SnapshotData {
    snapshot: TeamSnapshot,
    lead_meta_rev: i64,
    workspace: PathBuf,
    member_contexts: Vec<MemberContextInput>,
    db_changes: BTreeMap<String, Vec<(String, String)>>,
}

fn wave_started_ms(conn: &Connection, team: i64, archived: bool) -> Result<Option<i64>, KernelError> {
    if archived { return Ok(None); }
    let mut stmt = conn.prepare_cached(
        "SELECT COALESCE(r.started_ms, r.updated_ms) AS start_ms,
                MAX(COALESCE(r.started_ms, r.updated_ms), CASE WHEN m.status = 'active'
                    AND r.status IN ('running', 'parked') THEN ?2 ELSE r.updated_ms END) AS end_ms,
                m.status = 'active' AND r.status IN ('running', 'parked') AS live
         FROM member m JOIN run r ON r.session_id = m.session_id
         WHERE m.team_id = ?1 AND r.branch_id = 'main' AND r.status <> 'fenced'
         UNION ALL
         SELECT j.started_ms, MAX(j.started_ms, CASE WHEN m.status = 'active' AND j.status = 'running'
                    THEN ?2 ELSE COALESCE(j.ended_ms, j.started_ms) END),
                m.status = 'active' AND j.status = 'running'
         FROM member m JOIN background_job j ON j.session_id = m.session_id WHERE m.team_id = ?1
         UNION ALL
         SELECT msg.created_ms, MAX(msg.created_ms, an.created_ms, COALESCE((
                    SELECT MIN(COALESCE(r.started_ms, r.updated_ms)) FROM run r
                    WHERE r.session_id = d.recipient AND r.branch_id = 'main' AND r.tail_node_id >= d.adopted_node
                ), an.created_ms)), 0
         FROM delivery d JOIN message msg ON msg.id = d.message_id JOIN node sn ON sn.id = msg.source_node
         JOIN member sm ON sm.session_id = sn.session_id JOIN member rm ON rm.session_id = d.recipient
         JOIN node an ON an.id = d.adopted_node
         WHERE sm.team_id = ?1 AND rm.team_id = ?1 AND d.status IN ('picked_up', 'answered')
           AND NOT EXISTS (SELECT 1 FROM delivery d2 JOIN message m2 ON m2.id = d2.message_id
               JOIN member m2r ON m2r.session_id = d2.recipient WHERE m2r.team_id = ?1
               AND m2.source_node IS NULL AND m2.created_ms > msg.created_ms AND m2.created_ms <= an.created_ms)
         ORDER BY start_ms",
    )?;
    let intervals = stmt.query_map(params![team, crate::kernel::db::now_ms()], |row| {
        Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?, row.get::<_, bool>(2)?))
    })?;
    let (mut component_start, mut component_end, mut wave_start) = (i64::MIN, i64::MIN, None);
    for interval in intervals {
        let (start, end, live) = interval?;
        if start > component_end {
            component_start = start;
        }
        component_end = component_end.max(end);
        if live {
            wave_start = Some(component_start);
        }
    }
    Ok(wave_start)
}

/// Speed sums of every member session of `team`, retired members included, in one query.
fn member_speeds(conn: &Connection, team: i64) -> Result<HashMap<i64, SpeedTotals>, KernelError> {
    let mut stmt = conn.prepare_cached(&format!(
        "SELECT m.session_id, {} FROM member m JOIN generation g ON g.session_id = m.session_id
         WHERE m.team_id = ?1 GROUP BY m.session_id",
        tree::SPEED_SUMS
    ))?;
    let rows = stmt.query_map([team], |row| Ok((row.get::<_, i64>(0)?, tree::speed_columns(row, 1)?)))?;
    Ok(rows.collect::<Result<_, _>>()?)
}

#[derive(Default)]
pub(super) struct MemberLastGen {
    pub(super) cache_read_tokens: Option<u64>,
    pub(super) prompt_tokens: Option<u64>,
    pub(super) last_turn_speed: Option<SpeedTotals>,
}

pub(super) fn member_last_turn_gen(
    conn: &Connection,
    nodes: &[vf_harness_proto::tree::Node],
) -> Result<MemberLastGen, KernelError> {
    use vf_harness_proto::tree::NodeKind;
    let Some(last_idx) = nodes.iter().rposition(|n| {
        n.gen_id.is_some() && !matches!(n.kind, NodeKind::Compaction | NodeKind::Summary)
    }) else {
        return Ok(MemberLastGen::default());
    };
    let turn_start = nodes[..=last_idx]
        .iter()
        .rposition(|n| tree::is_turn_start(n.kind, n.meta.as_ref()) || n.kind == NodeKind::Summary)
        .unwrap_or(0);
    let mut seen = std::collections::HashSet::new();
    let mut gen_ids = Vec::new();
    for n in &nodes[turn_start..=last_idx] {
        if !matches!(n.kind, NodeKind::Compaction | NodeKind::Summary)
            && let Some(gid) = n.gen_id
            && seen.insert(gid)
        {
            gen_ids.push(gid);
        }
    }
    let mut stmt = conn.prepare_cached(
        "SELECT tokens_in, cache_read, cache_write, prefill_tokens, prefill_ms, tokens_out, decode_ms
         FROM generation WHERE id = ?1",
    )?;
    let last_gid = nodes[last_idx].gen_id;
    let mut cache_read_tokens = None;
    let mut prompt_tokens = None;
    let mut speed = SpeedTotals::default();
    for gid in gen_ids {
        let mut rows = stmt.query([gid])?;
        if let Some(row) = rows.next()? {
            let opt_u64 = |idx: usize| -> rusqlite::Result<Option<u64>> {
                Ok(row.get::<_, Option<i64>>(idx)?.and_then(|v| u64::try_from(v).ok()))
            };
            let tokens_in = opt_u64(0)?;
            let cache_read = opt_u64(1)?;
            let cache_write = opt_u64(2)?;
            if Some(gid) == last_gid {
                cache_read_tokens = cache_read;
                prompt_tokens = (tokens_in.is_some() || cache_read.is_some() || cache_write.is_some())
                    .then(|| {
                        tokens_in
                            .unwrap_or(0)
                            .saturating_add(cache_read.unwrap_or(0))
                            .saturating_add(cache_write.unwrap_or(0))
                    });
            }
            if let (Some(pt), Some(pm)) = (opt_u64(3)?, opt_u64(4)?)
                && pt > 0
                && pm > 0
            {
                speed.prefill_tokens = speed.prefill_tokens.saturating_add(pt);
                speed.prefill_ms = speed.prefill_ms.saturating_add(pm);
            }
            if let (Some(dt), Some(dm)) = (opt_u64(5)?, opt_u64(6)?)
                && dt > 0
                && dm > 0
            {
                speed.decode_tokens = speed.decode_tokens.saturating_add(dt);
                speed.decode_ms = speed.decode_ms.saturating_add(dm);
            }
        }
    }
    Ok(MemberLastGen {
        cache_read_tokens,
        prompt_tokens,
        last_turn_speed: speed.nonzero(),
    })
}

fn snapshot(conn: &Connection, team: i64) -> Result<SnapshotData, KernelError> {
    let lead = lead_of(conn, team)?;
    let (last_seq, receive_external, lead_title, preset, archived, lead_meta_rev, workspace): (
        i64,
        bool,
        String,
        String,
        bool,
        i64,
        String,
    ) = conn.query_row(
        "SELECT t.seq, t.receive_external, s.title, t.preset, s.archived, s.meta_rev, s.workspace_root
         FROM team t JOIN session s ON s.id = t.lead_session_id
         WHERE t.id = ?1",
        [team],
        |row| {
            Ok((
                row.get(0)?,
                row.get(1)?,
                row.get(2)?,
                row.get(3)?,
                row.get(4)?,
                row.get(5)?,
                row.get(6)?,
            ))
        },
    )?;
    let preset: TeamPreset = serde_json::from_value(Value::String(preset))
        .map_err(|err| KernelError::Invalid(err.to_string()))?;
    let name = {
        let trimmed = lead_title.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    };
    let mut members = Vec::new();
    let mut member_contexts = Vec::new();
    let mut wait_for = Vec::new();
    let speeds = member_speeds(conn, team)?;
    {
        let mut stmt = conn.prepare_cached(
            "SELECT s.id, s.uid, s.title, m.status, m.wait_for, r.id, r.epoch, r.status,
                    (SELECT b.head_node_id FROM branch b WHERE b.session_id = s.id AND b.id = 'main'),
                    p.role, (SELECT mail.body FROM message mail JOIN delivery d ON d.message_id = mail.id
                       WHERE d.recipient = s.id AND (mail.source_node = m.source_node
                           OR (m.started_by IS NULL AND mail.sender_scope = 'create'))
                       ORDER BY mail.id LIMIT 1), s.workspace_root
             FROM member m JOIN session s ON s.id = m.session_id
             LEFT JOIN team_member_profile p ON p.session_id = m.session_id
             LEFT JOIN run r ON r.id = (SELECT x.id FROM run x WHERE x.session_id = s.id
                 AND x.branch_id = 'main' AND x.status IN ('running', 'parked', 'fenced')
                 ORDER BY x.id DESC LIMIT 1)
             WHERE m.team_id = ?1 ORDER BY m.session_id",
        )?;
        let mut rows = stmt.query([team])?;
        while let Some(row) = rows.next()? {
            let session_id: i64 = row.get(0)?;
            let session: String = row.get(1)?;
            let title: String = row.get(2)?;
            let status: String = row.get(3)?;
            if let Some(wait) = row.get::<_, Option<String>>(4)? {
                let wait: Value = serde_json::from_str(&wait)
                    .map_err(|err| KernelError::Invalid(format!("member wait: {err}")))?;
                wait_for.push(TeamWait {
                    member: session.clone(),
                    kind: wait["kind"].as_str().unwrap_or_default().to_owned(),
                    target: wait["target"].as_str().map(str::to_owned),
                    request_id: wait["request_id"].as_i64(),
                });
            }
            let run = match row.get::<_, Option<i64>>(5)? {
                Some(id) => Some(MemberRun {
                    id,
                    epoch: row.get(6)?,
                    status: row.get(7)?,
                }),
                None => None,
            };
            let head: Option<i64> = row.get(8)?;
            let addr = SessionAddr {
                session: session.clone(),
                branch: "main".to_owned(),
            };
            let nodes = tree::path(conn, &session, head)?;
            let last_gen = member_last_turn_gen(conn, &nodes)?;
            let (used, _) = path_input(conn, &addr, head)?;
            let (applied, applied_paths) = super::copies::applied_patch(conn, session_id)?;
            member_contexts.push(MemberContextInput {
                nodes,
                used,
                applied,
                applied_paths,
                workspace: row.get(11)?,
            });
            let brief_summary = row.get::<_, Option<String>>(10)?.and_then(|brief| {
                brief
                    .lines()
                    .next()
                    .map(|line| line.trim().chars().take(80).collect())
            });
            let pending_ratio =
                crate::kernel::pending_limits(conn, session_id, "main")?.and_then(|p| p.ratio);
            members.push(MemberView {
                lead: session == lead,
                session,
                name: title,
                status,
                run,
                context_used: used,
                context_window: None,
                context_effective: None,
                context_pending_ratio: pending_ratio,
                cache_read_tokens: last_gen.cache_read_tokens,
                prompt_tokens: last_gen.prompt_tokens,
                last_turn_speed: last_gen.last_turn_speed,
                role: row.get(9)?,
                brief_summary,
                speed: speeds.get(&session_id).copied().and_then(SpeedTotals::nonzero),
                ..MemberView::default()
            });
        }
    }
    let mut commits = HashMap::new();
    {
        let mut stmt = conn.prepare_cached(
            "SELECT c.seq, c.session_id, json_extract(c.payload_json, '$.ev.value.status'),
                    json_extract(c.payload_json, '$.ev.value.message'), json_extract(c.payload_json, '$.run')
             FROM member m JOIN change_log c ON c.session_id = m.session_id
             WHERE m.team_id = ?1
               AND json_extract(c.payload_json, '$.ev.scope') IN ('team_mail', 'team_wake', 'team_run')
               AND json_extract(c.payload_json, '$.ev.value.status') IN ('sent', 'delivered', 'run_closed', 'member_retired')
             ORDER BY c.seq",
        )?;
        let mut rows = stmt.query([team])?;
        while let Some(row) = rows.next()? {
            let seq = row.get::<_, i64>(0)?.max(0) as u64;
            let status: String = row.get(2)?;
            let key = match status.as_str() {
                "sent" | "delivered" => row.get::<_, Option<i64>>(3)?.map(|id| (0, id)),
                "run_closed" => row.get::<_, Option<i64>>(4)?.map(|id| (1, id)),
                "member_retired" => Some((2, row.get(1)?)),
                _ => None,
            };
            if let Some(key) = key {
                commits.entry(key).or_insert(seq);
            }
        }
    }
    let main_posts = posts(
        conn,
        team,
        "AND (m.target = 'user' OR m.source_node IS NULL)",
        None,
    )?;
    let mut activity: Vec<_> = posts(
        conn,
        team,
        "AND m.target <> 'user' AND m.source_node IS NOT NULL",
        None,
    )?.into_iter().map(|mut post| {
        post.seq = commits.get(&(0, post.message)).copied();
        ((post.message, false, post.message), post)
    }).collect();
    {
        let mut stmt = conn.prepare_cached(
            "SELECT * FROM (
                SELECT n.id, s.uid, n.body, n.created_ms,
                    COALESCE((SELECT MAX(msg.id) FROM message msg JOIN node source ON source.id = msg.source_node
                        WHERE source.session_id = n.session_id AND source.id < n.id), 0),
                    (SELECT MIN(c.seq) FROM change_log c WHERE c.session_id = n.session_id
                        AND json_extract(c.payload_json, '$.ev.type') = 'node_committed'
                        AND json_extract(c.payload_json, '$.ev.node.id') = n.id)
                FROM node n
                JOIN member m ON m.session_id = n.session_id
                JOIN session s ON s.id = n.session_id
                WHERE m.team_id = ?1 AND n.kind = 'compaction'
                ORDER BY n.id DESC LIMIT ?2
             ) ORDER BY 1",
        )?;
        let handoffs = stmt.query_map(params![team, POSTS as i64], |row| {
            let node = row.get(0)?;
            let anchor = row.get(4)?;
            Ok(((anchor, true, node), PostView {
                message: node,
                seq: row.get::<_, Option<i64>>(5)?.and_then(|seq| u64::try_from(seq).ok()),
                from: Some(row.get(1)?),
                from_team: None,
                to: "handoff".to_owned(),
                body: row.get(2)?,
                reply_to: None,
                needs_reply: false,
                created_ms: row.get(3)?,
                options: Vec::new(),
                multiple: false,
                allow_custom: false,
                answered: false,
                selected_ids: Vec::new(),
                deliveries: Vec::new(),
                kind: Some("handoff".to_owned()),
                blobs: Vec::new(),
            }))
        })?;
        for entry in handoffs {
            activity.push(entry?);
        }
    }
    activity.sort_by_key(|(key, post)| (post.seq.or_else(|| commits.get(&(0, key.0)).copied()), *key));
    if activity.len() > POSTS {
        let drop_n = activity.len() - POSTS;
        activity.drain(..drop_n);
    }
    let activity = activity.into_iter().map(|(_, post)| post).collect();
    let mut main: Vec<_> = main_posts.into_iter()
        .map(|post| ((0, post.message), MainEntry::Post(post))).collect();
    {
        let mut stmt = conn.prepare_cached(
            "SELECT * FROM (SELECT s.uid, r.id, r.status, r.updated_ms,
                    CASE WHEN r.status = 'failed' THEN NULLIF(r.error_text, '') ELSE NULL END
                FROM run r
                JOIN member m ON m.session_id = r.session_id JOIN session s ON s.id = r.session_id
                WHERE m.team_id = ?1 AND r.status IN ('aborted', 'failed')
                ORDER BY r.id DESC LIMIT ?2) ORDER BY 2",
        )?;
        let runs = stmt.query_map(params![team, RUNS as i64], |row| {
            let run = row.get(1)?;
            let error = row
                .get::<_, Option<String>>(4)?
                .and_then(|raw| crate::kernel::sanitize_run_error(&raw));
            Ok(((1, run), MainEntry::Run {
                member: row.get(0)?,
                run,
                status: row.get(2)?,
                at_ms: row.get(3)?,
                seq: None,
                applied: None,
                diff_stats: None,
                error,
            }))
        })?;
        for run in runs {
            main.push(run?);
        }
    }
    {
        let mut stmt = conn.prepare_cached(
            "SELECT s.uid, r.at_ms, r.applied, r.diff_stats_json, r.session_id
             FROM team_retirement r JOIN member m ON m.session_id = r.session_id
             JOIN session s ON s.id = m.session_id WHERE m.team_id = ?1",
        )?;
        let mut rows = stmt.query([team])?;
        while let Some(row) = rows.next()? {
            let stats = serde_json::from_str(&row.get::<_, String>(3)?)
                .map_err(|err| KernelError::Invalid(err.to_string()))?;
            main.push(((2, row.get(4)?), MainEntry::Run {
                member: row.get(0)?,
                run: 0,
                status: "retired".to_owned(),
                at_ms: row.get(1)?,
                seq: None,
                applied: Some(row.get(2)?),
                diff_stats: Some(stats),
                error: None,
            }));
        }
    }
    main.sort_by_key(|(key, _)| (commits.get(key).copied().unwrap_or(key.1 as u64), *key));
    let main = main.into_iter().map(|(key, mut entry)| {
        entry.set_seq(commits.get(&key).copied());
        entry
    }).collect();
    let external_leads = {
        let mut stmt = conn.prepare_cached(
            "SELECT t.id, s.id, s.title, s.uid, t.receive_external
             FROM team t JOIN session s ON s.id = t.lead_session_id
             WHERE t.id <> ?1 AND s.archived = 0
               AND EXISTS (SELECT 1 FROM message m JOIN delivery d ON d.message_id = m.id
                   JOIN member x ON x.session_id = d.recipient WHERE x.team_id = t.id)
             ORDER BY t.id",
        )?;
        let rows = stmt
            .query_map([team], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get::<_, bool>(4)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut out = Vec::with_capacity(rows.len());
        for (team_id, lead_id, raw_title, lead_session, receive_external) in rows {
            let mut display = raw_title.trim().to_owned();
            if display.is_empty() { display = super::super::sessions::team_brief(conn, team_id)?; }
            if display.is_empty() { display = super::super::sessions::first_user_text(conn, lead_id)?; }
            if display.is_empty() { continue; }
            out.push(ExternalLeadOption { team: team_id, name: display, lead_session, receive_external });
        }
        out
    };
    let db_changes = {
        let mut stmt = conn.prepare_cached(
            "SELECT s.uid, f.file_path, f.before_blob_hash, f.after_blob_hash
             FROM fs_write_file f
             JOIN exec e ON e.call_node_id = f.call_node_id AND e.state = 'done'
             JOIN node n ON n.id = f.call_node_id
             JOIN member m ON m.session_id = n.session_id
             JOIN session s ON s.id = m.session_id
             WHERE m.team_id = ?1
             ORDER BY n.id, f.file_path",
        )?;
        let mut per_member: BTreeMap<String, BTreeMap<String, (bool, bool)>> = BTreeMap::new();
        let mut rows = stmt.query([team])?;
        while let Some(row) = rows.next()? {
            let uid: String = row.get(0)?;
            let path: String = row.get(1)?;
            let had_before = row.get::<_, Option<String>>(2)?.is_some();
            let has_after = row.get::<_, Option<String>>(3)?.is_some();
            per_member
                .entry(uid)
                .or_default()
                .entry(path)
                .and_modify(|(_, after)| *after = has_after)
                .or_insert((had_before, has_after));
        }
        let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
        for (uid, files) in per_member {
            let entries = files
                .into_iter()
                .map(|(path, (had_before, has_after))| {
                    let kind = match (had_before, has_after) {
                        (false, true) => "added",
                        (true, false) => "deleted",
                        _ => "modified",
                    };
                    (path, kind.to_owned())
                })
                .collect();
            out.insert(uid, entries);
        }
        out
    };
    Ok(SnapshotData {
        snapshot: TeamSnapshot {
            team,
            name,
            lead,
            preset,
            allow_full_preset: false,
            archived,
            wave_started_ms: wave_started_ms(conn, team, archived)?,
            last_seq: last_seq.max(0) as u64,
            receive_external,
            members,
            wait_for,
            main,
            activity,
            changes: Vec::new(),
            external_leads,
        },
        lead_meta_rev,
        workspace: PathBuf::from(workspace),
        member_contexts,
        db_changes,
    })
}

/// The team a post comes from: the team of the member that sent it, the team of the chat a
/// person posted in (`person:<team>`), or for the brief that started a team, the team of its one
/// recipient.
const ORIGIN: &str = "CASE
    WHEN m.source_node IS NOT NULL
        THEN (SELECT x.team_id FROM member x WHERE x.session_id = n.session_id)
    WHEN m.sender_scope LIKE 'person:%' THEN CAST(substr(m.sender_scope, 8) AS INTEGER)
    ELSE (SELECT x.team_id FROM delivery d JOIN member x ON x.session_id = d.recipient
        WHERE d.message_id = m.id)
END";

/// The newest posts of `team` that `filter` keeps, oldest first. A post belongs to the team it
/// comes from and to each team a member of which took a delivery of it. A team that a post came
/// to sees only its own recipients and their deliveries, never the rest of the list.
fn posts(
    conn: &Connection,
    team: i64,
    filter: &str,
    message: Option<i64>,
) -> Result<Vec<PostView>, KernelError> {
    let sql = format!(
        "SELECT * FROM (SELECT m.id, s.uid, m.target, m.body, m.reply_to, m.needs_reply, m.created_ms,
                {ORIGIN} AS origin,
                m.needs_reply AND (EXISTS (
                    SELECT 1 FROM member sender WHERE sender.session_id = n.session_id AND sender.status = 'exited'
                ) OR EXISTS (
                    SELECT 1 FROM message a WHERE a.reply_to = m.id
                    AND (a.source_node IS NULL OR EXISTS (
                        SELECT 1 FROM delivery d WHERE d.message_id = a.id AND d.recipient = n.session_id
                        AND d.status <> 'refused'
                    ) OR (m.source_node IS NULL AND a.target = 'user'))
                )) AS answered, m.sender_scope = 'system' AS system
            FROM message m LEFT JOIN node n ON n.id = m.source_node
            LEFT JOIN session s ON s.id = n.session_id
            WHERE (origin = ?1 OR EXISTS (SELECT 1 FROM delivery d JOIN member x
                ON x.session_id = d.recipient WHERE d.message_id = m.id AND x.team_id = ?1
                AND d.status <> 'refused'))
            AND (?3 IS NULL OR m.id = ?3) {filter} ORDER BY m.id DESC LIMIT ?2) ORDER BY 1"
    );
    let mut stmt = conn.prepare_cached(&sql)?;
    let rows = stmt
        .query_map(params![team, POSTS as i64, message], |row| {
            Ok(PostView {
                message: row.get(0)?,
                seq: None,
                from: row.get(1)?,
                to: row.get(2)?,
                body: row.get(3)?,
                reply_to: row.get(4)?,
                needs_reply: row.get(5)?,
                created_ms: row.get(6)?,
                from_team: row
                    .get::<_, Option<i64>>(7)?
                    .filter(|origin| *origin != team),
                options: Vec::new(),
                multiple: false,
                allow_custom: false,
                answered: row.get(8)?,
                selected_ids: Vec::new(),
                deliveries: Vec::new(),
                kind: row.get::<_, bool>(9)?.then(|| "system".to_owned()),
                blobs: Vec::new(),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    // ?2 limits a post from another team to the recipients in this team.
    let mut deliveries = conn.prepare_cached(
        "SELECT s.uid, d.status, d.reason FROM delivery d JOIN session s ON s.id = d.recipient
         WHERE d.message_id = ?1 AND (?2 IS NULL OR EXISTS (SELECT 1 FROM member x
             WHERE x.session_id = d.recipient AND x.team_id = ?2))
         ORDER BY d.recipient",
    )?;
    let mut out = Vec::with_capacity(rows.len());
    for mut post in rows {
        let details = super::mail::post_details(conn, post.message)?;
        post.options = details.options;
        post.multiple = details.multiple;
        post.allow_custom = details.allow_custom;
        post.selected_ids = details.selected_ids;
        post.blobs = crate::kernel::blob::message_refs(conn, post.message)?;
        let only = post.from_team.map(|_| team);
        post.deliveries = deliveries
            .query_map(params![post.message, only], |row| {
                Ok(DeliveryView {
                    to: row.get(0)?,
                    status: row.get(1)?,
                    reason: row.get(2)?,
                })
            })?
            .collect::<rusqlite::Result<_>>()?;
        if post.from_team.is_some() {
            post.to = post
                .deliveries
                .iter()
                .map(|delivery| delivery.to.as_str())
                .collect::<Vec<_>>()
                .join(",");
        }
        out.push(post);
    }
    Ok(out)
}

// Delivery changes keep a post at its original commit position.
const POST_COMMIT: &str = "SELECT MIN(c.seq)
    FROM member m JOIN change_log c ON c.session_id = m.session_id
    WHERE m.team_id = ?1
      AND json_extract(c.payload_json, '$.ev.scope') IN ('team_mail', 'team_wake', 'team_run')
      AND json_extract(c.payload_json, '$.ev.value.status') IN ('sent', 'delivered')
      AND json_extract(c.payload_json, '$.ev.value.message') = ?2";

/// The events of `team` after team sequence number `after`, one per number, from the logs of its
/// members.
fn events(conn: &Connection, team: i64, after: u64) -> Result<Vec<TeamJournalEvent>, KernelError> {
    let mut stmt = conn.prepare_cached(EVENTS)?;
    let rows = stmt.query_map(
        params![team, i64::try_from(after).unwrap_or(i64::MAX)],
        |row| Ok((row.get::<_, i64>(0)?.max(0) as u64, row.get::<_, String>(1)?,
            row.get::<_, String>(2)?, row.get::<_, i64>(3)?.max(0) as u64)),
    )?;
    let mut grouped: BTreeMap<u64, (u64, Vec<(String, Value)>)> = BTreeMap::new();
    for row in rows {
        let (seq, member, value, commit) = row?;
        let value: Value = serde_json::from_str(&value)
            .map_err(|err| KernelError::Invalid(format!("team event: {err}")))?;
        grouped.entry(seq).or_insert_with(|| (commit, Vec::new())).1.push((member, value));
    }
    grouped
        .into_iter()
        .map(|(seq, (commit, rows))| {
            let mut event = event(seq, rows);
            if let Some(message) = event.subject["message"].as_i64()
                && let Some(mut post) = posts(conn, team, "", Some(message))?.into_iter().next()
            {
                post.seq = if event.kind == "post" {
                    Some(commit)
                } else {
                    conn.query_row(POST_COMMIT, params![team, message], |row| row.get::<_, Option<i64>>(0))?
                        .and_then(|seq| u64::try_from(seq).ok())
                };
                event.subject["post"] = json!(post);
            }
            if let Some(entry) = event.subject.get_mut("entry") {
                entry["seq"] = json!(commit);
            }
            if event.kind == "run_closed"
                && matches!(event.subject["status"].as_str(), Some("aborted" | "failed"))
                && let (Some(member), Some(run), Some(status)) = (
                    event.subject["member"].as_str(),
                    event.subject["run"].as_i64(),
                    event.subject["status"].as_str(),
                )
            {
                let (at_ms, db_error): (i64, Option<String>) = conn.query_row(
                    "SELECT updated_ms, error_text FROM run WHERE id = ?1",
                    [run],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )?;
                let error = event.subject["error"]
                    .as_str()
                    .and_then(crate::kernel::sanitize_run_error)
                    .or_else(|| db_error.and_then(|raw| crate::kernel::sanitize_run_error(&raw)));
                event.subject["entry"] = json!(MainEntry::Run {
                    member: member.to_owned(),
                    run,
                    status: status.to_owned(),
                    at_ms,
                    seq: Some(commit),
                    applied: None,
                    diff_stats: None,
                    error,
                });
            }
            Ok(event)
        })
        .collect()
}

/// One event from the log entries of one team sequence number. A post has an entry on the
/// sender's log and one on each recipient's. The others have one entry.
fn event(seq: u64, rows: Vec<(String, Value)>) -> TeamJournalEvent {
    let mut subject = Map::new();
    let mut kind = String::new();
    let mut recipients = Vec::new();
    for (member, value) in rows {
        let status = value["status"].as_str().unwrap_or_default();
        match status {
            "sent" => {
                kind = "post".to_owned();
                // A person's post is on the lead's log and has no sending member.
                let from = if value["person"] == true {
                    Value::Null
                } else {
                    json!(member)
                };
                subject.insert("from".to_owned(), from);
                subject.insert("to".to_owned(), value["to"].clone());
            }
            "delivered" => {
                // A post from another team has no entry of its sender here. Its delivery names
                // the sender and the team, so the post still shows.
                if let Some(origin) = value.get("from_team") {
                    kind = "post".to_owned();
                    subject.insert("from".to_owned(), value["from"].clone());
                    subject.insert("from_team".to_owned(), origin.clone());
                }
                recipients.push(member);
            }
            "run_closed" => {
                kind = "run_closed".to_owned();
                subject.insert("member".to_owned(), json!(member));
                if let Some(run) = value.get("run") {
                    subject.insert("run".to_owned(), run.clone());
                }
                if let Some(run_status) = value.get("run_status") {
                    subject.insert("status".to_owned(), run_status.clone());
                }
                if let Some(error) = value.get("error") {
                    subject.insert("error".to_owned(), error.clone());
                }
            }
            "wait" => {
                kind = "wait".to_owned();
                subject.insert("member".to_owned(), json!(member));
                for key in ["kind", "target", "request_id"] {
                    if let Some(field) = value.get(key) {
                        subject.insert(key.to_owned(), field.clone());
                    }
                }
            }
            other => {
                kind = other.to_owned();
                subject.insert("member".to_owned(), json!(member));
                for key in [
                    "node",
                    "reason",
                    "limit",
                    "run",
                    "entry",
                    "diff_stats",
                    "patch_state",
                    "pending",
                    "context_ratio",
                    "context_pending_ratio",
                ] {
                    if let Some(field) = value.get(key) {
                        subject.insert(key.to_owned(), field.clone());
                    }
                }
            }
        }
        if let Some(message) = value.get("message") {
            subject.insert("message".to_owned(), message.clone());
        }
    }
    if kind == "post" {
        subject.insert("delivered".to_owned(), json!(recipients));
    }
    TeamJournalEvent {
        seq,
        kind,
        subject: Value::Object(subject),
    }
}

pub(in crate::kernel) fn recorded_stats(conn: &Connection, session: i64) -> Result<TeamDiffStats, KernelError> {
    let files: i64 = conn.query_row(
        "SELECT COUNT(DISTINCT f.file_path) FROM fs_write_file f
         JOIN exec e ON e.call_node_id = f.call_node_id AND e.state = 'done'
         JOIN node n ON n.id = f.call_node_id WHERE n.session_id = ?1",
        [session], |row| row.get(0),
    )?;
    Ok(TeamDiffStats { files: files.max(0) as u64, ..TeamDiffStats::default() })
}

pub(in crate::kernel) fn is_team_event(event: &ServerEvent) -> bool {
    matches!(event, ServerEvent::DocPatch { scope, .. } if SCOPES.contains(&scope.as_str()))
}

impl SessionKernel {
    fn team_members_changed(
        &self,
        team: i64,
        lead_meta_rev: i64,
        checked: &[String],
    ) -> Result<bool, KernelError> {
        self.with_db(|conn| {
            let lead: Option<(bool, i64)> = conn
                .query_row(
                    "SELECT s.archived, s.meta_rev FROM team t JOIN session s ON s.id = t.lead_session_id WHERE t.id = ?1",
                    [team],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            if lead != Some((false, lead_meta_rev)) {
                return Ok(true);
            }
            for uid in checked {
                let status: Option<String> = conn
                    .query_row(
                        "SELECT m.status FROM member m JOIN session s ON s.id = m.session_id
                         WHERE m.team_id = ?1 AND s.uid = ?2",
                        params![team, uid],
                        |row| row.get(0),
                    )
                    .optional()?;
                if status.as_deref() != Some("active") {
                    return Ok(true);
                }
            }
            Ok(false)
        })
    }

    /// The read-only view of team `team`. It reads one transaction, so its parts and `last_seq`
    /// agree.
    pub fn team_snapshot(&self, team: i64) -> Result<TeamSnapshot, KernelError> {
        self.reap_peers()?;
        let mut remaining_retries = None;
        loop {
            let SnapshotData {
                mut snapshot,
                lead_meta_rev,
                workspace,
                member_contexts,
                mut db_changes,
            } = self.with_db(|conn| {
                let tx = conn.transaction()?;
                snapshot(&tx, team)
            })?;
            let active_count = snapshot
                .members
                .iter()
                .filter(|m| !snapshot.archived && m.status == "active")
                .count();
            let retries = *remaining_retries.get_or_insert(active_count + 2);
            snapshot.allow_full_preset = self.allows_full_team(&workspace);
            let pulses: HashMap<_, _> = self
                .inner
                .team_pulses
                .team(team)
                .into_iter()
                .map(|pulse| (pulse.session_uid, pulse.activity))
                .collect();
            let waiting: HashSet<_> = snapshot.wait_for.iter().map(|wait| wait.member.as_str()).collect();
            let mut claimed = HashMap::<String, usize>::new();
            let mut copy_paths = Vec::with_capacity(snapshot.members.len());
            let mut checked_active = Vec::with_capacity(active_count);
            let mut retry = false;
            for (member, ctx) in snapshot.members.iter_mut().zip(member_contexts.iter()) {
                let (used, window, effective, ratio) =
                    self.member_context_summary(&ctx.nodes, ctx.used);
                member.context_used = used;
                member.context_window = window;
                member.context_effective = effective;
                member.context_ratio = ratio;
                member.model = self
                    .model_selection(&ctx.nodes)
                    .ok()
                    .flatten()
                    .map(|selection| selection.model);
                member.activity = pulses.get(&member.session).cloned().flatten().filter(|activity| {
                    !snapshot.archived && member.status == "active" && (member.run.is_some()
                        || (activity.kind == vf_harness_proto::team::TeamActivityKind::Waiting
                            && waiting.contains(member.session.as_str())))
                });
                let (state, stats, rows) = if snapshot.archived || member.status != "active" {
                    member.has_copy = false;
                    let state = if ctx.applied.is_some() {
                        TeamPatchState::Applied
                    } else {
                        TeamPatchState::Clean
                    };
                    (state, TeamDiffStats::default(), Vec::new())
                } else {
                    #[cfg(test)]
                    {
                        let mut slot = self.inner.on_snapshot_before_copy_read.lock().unwrap();
                        if slot.as_mut().is_some_and(|hook| hook(team, &member.session)) {
                            slot.take();
                        }
                    }
                    checked_active.push(member.session.clone());
                    let read = (|| -> Result<_, KernelError> {
                        let has_copy = self.copy_record(&member.session)?.is_some();
                        let summary = self.copy_summary(&member.session, ctx.applied.as_deref())?;
                        Ok((has_copy, summary))
                    })();
                    match read {
                        Ok((has_copy, summary)) => {
                            member.has_copy = has_copy;
                            summary
                        }
                        Err(err) => {
                            if self.team_members_changed(team, lead_meta_rev, &checked_active)? {
                                if retries == 0 {
                                    return Err(KernelError::Busy(
                                        "team state changed while reading snapshot".into(),
                                    ));
                                }
                                retry = true;
                                break;
                            }
                            return Err(err);
                        }
                    }
                };
                member.patch_state = state;
                let changes: Vec<_> = if member.has_copy || !rows.is_empty()
                    || self.was_member_copy(&member.session, std::path::Path::new(&ctx.workspace))
                {
                    member.diff_stats = stats;
                    rows.into_iter().map(|(path, kind)| (path, kind.to_owned())).collect()
                } else {
                    let changes = db_changes.remove(&member.session).unwrap_or_default();
                    member.diff_stats.files = changes.len() as u64;
                    changes
                };
                let mut paths: HashSet<String> = changes.iter().map(|(path, _)| path.clone()).collect();
                paths.extend(ctx.applied_paths.iter().cloned());
                for path in &paths {
                    *claimed.entry(path.clone()).or_default() += 1;
                }
                copy_paths.push(paths);
                snapshot
                    .changes
                    .extend(changes.into_iter().map(|(path, kind)| TeamChangeRow {
                        path,
                        kind,
                        member: Some(if member.lead { "lead".to_owned() } else { member.name.clone() }),
                        session: Some(member.session.clone()),
                    }));
            }
            if retry
                || (!checked_active.is_empty()
                    && self.team_members_changed(team, lead_meta_rev, &checked_active)?)
            {
                if retries == 0 {
                    return Err(KernelError::Busy(
                        "team state changed while reading snapshot".into(),
                    ));
                }
                if let Some(left) = remaining_retries.as_mut() {
                    *left -= 1;
                }
                continue;
            }
            for (member, paths) in snapshot.members.iter_mut().zip(copy_paths) {
                if member.patch_state == TeamPatchState::Pending
                    && paths
                        .iter()
                        .any(|path| claimed.get(path).copied().unwrap_or(0) > 1)
                {
                    member.patch_state = TeamPatchState::Conflict;
                }
            }
            return Ok(snapshot);
        }
    }

    /// The events of team `team` after team sequence number `after`, then each new one. The
    /// committed log is the only source: a commit in this process wakes the stream at once, and
    /// a commit of another process shows within the poll interval.
    pub fn subscribe_team(&self, team: i64, after: u64) -> Result<TeamStream, KernelError> {
        let mut live = self.inner.bus.teams.subscribe(team, std::path::PathBuf::new());
        self.with_db(|conn| lead_of(conn, team))?;
        let (tx, rx) = mpsc::channel(64);
        let kernel = self.clone();
        tokio::spawn(async move {
            let poll = kernel.log_poll_timer();
            tokio::pin!(poll);
            tokio::select! {
                () = kernel.inner.shutdown_token.cancelled() => (),
                () = async {
                    let mut last = after;
                    let cadence = Duration::from_millis(250);
                    let mut pulse_tick =
                        tokio::time::interval_at(tokio::time::Instant::now() + cadence, cadence);
                    pulse_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
                    let mut pending: BTreeMap<_, _> = kernel
                        .inner
                        .team_pulses
                        .team(team)
                        .into_iter()
                        .map(|pulse| (pulse.session_uid.clone(), pulse))
                        .collect();
                    loop {
                        let read = kernel.read_async(move |conn| events(conn, team, last)).await;
                        match read {
                            Ok(events) => {
                                for event in events {
                                    last = event.seq;
                                    if tx.send(TeamEvent::Journal(event)).await.is_err() {
                                        return;
                                    }
                                }
                            }
                            Err(err) => {
                                eprintln!("vf-harness: cannot read team {team} events: {err}");
                                return;
                            }
                        }
                        loop {
                            tokio::select! {
                                () = tx.closed() => return,
                                _ = pulse_tick.tick(), if !pending.is_empty() => {
                                    for subject in std::mem::take(&mut pending).into_values() {
                                        let pulse = TeamMemberActivityEvent {
                                            seq: 0, kind: TeamActivityEventKind::MemberActivity, subject,
                                        };
                                        if tx.send(TeamEvent::MemberActivity(pulse)).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                                recv = live.recv() => match recv {
                                    Ok(TeamSignal::Pulse(pulse)) => {
                                        pending.insert(pulse.session_uid.clone(), pulse);
                                    }
                                    Ok(TeamSignal::JournalCommitted) => break,
                                    Err(broadcast::error::RecvError::Lagged(_)) => {
                                        pending.extend(kernel.inner.team_pulses.team(team).into_iter()
                                            .map(|pulse| (pulse.session_uid.clone(), pulse)));
                                        break;
                                    }
                                    Err(broadcast::error::RecvError::Closed) => return,
                                },
                                () = kernel.cross_process_poll(poll.as_mut()) => break,
                            }
                        }
                    }
                } => (),
            }
        });
        Ok(TeamStream { rx })
    }
}
