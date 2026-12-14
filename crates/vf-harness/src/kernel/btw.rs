//! Side questions (`/btw`) and keeping one as a branch.
//!
//! A side question reads the committed path up to a complete turn boundary and asks the model
//! with the tools of a run step, `tool_choice: "none"` and `store: false`. It records only the
//! generation. It never writes a node, a run, the change log or a lease, so the branch and its
//! active run go on unchanged. `KeepBtw` writes the question and the answer as a new branch under
//! that boundary.

use std::collections::HashSet;

use serde_json::json;
use vf_harness_proto::events::BtwRequest;
use vf_harness_proto::tree::{Node, NodeKind, OpId, SessionAddr};

use super::model::{Delta, Message, ModelRequest, ModelTurn};
use super::{
    Ack, KernelError, SessionKernel, branch_moved, db, duplicate_ack, new_branch_id,
    op_fingerprint, team, tree,
};
use crate::builtin::session::SET_TITLE;
use crate::builtin::team::{SEND, START_MEMBER, WAIT_FOR};

/// Text put before the question of a side question.
pub const BTW_REMINDER: &str = "<system-reminder>Ephemeral side question (/btw). Answer directly \
    from the existing context without calling tools or proposing edits.</system-reminder>";

/// Meta of the nodes `KeepBtw` writes.
const BTW_SOURCE: &str = "btw";

/// Length of the longest prefix of `path` that answers each of its tool calls and does not end
/// on a reasoning node without its reply. A tool batch that still runs or waits for approval
/// keeps the boundary before the batch.
pub(crate) fn turn_boundary(path: &[Node]) -> usize {
    let mut open = HashSet::new();
    let mut boundary = 0;
    for (at, node) in path.iter().enumerate() {
        match node.kind {
            NodeKind::ToolCall => {
                open.insert(node.id);
            }
            NodeKind::ToolResult | NodeKind::SkippedToolResult => {
                if let Some(call) = node.call_node_id {
                    open.remove(&call);
                }
            }
            _ => {}
        }
        if open.is_empty() && node.kind != NodeKind::Reasoning {
            boundary = at + 1;
        }
    }
    boundary
}

/// The nearest complete turn boundary at or before `candidate_head`.
pub(crate) fn safe_turn_boundary(
    conn: &rusqlite::Connection,
    session_uid: &str,
    candidate_head: Option<i64>,
) -> Result<Option<i64>, KernelError> {
    let path = tree::path(conn, session_uid, candidate_head)?;
    let boundary = turn_boundary(&path);
    Ok(boundary
        .checked_sub(1)
        .and_then(|last| path.get(last))
        .map(|node| node.id))
}

/// A side question ready to send.
pub struct BtwCall {
    pub anchor_node_id: Option<i64>,
    /// The selected model, empty when the backend has no catalog.
    pub model: String,
    session_id: i64,
    registry_rev: u64,
    request: ModelRequest,
}

impl SessionKernel {
    /// Builds the request of a side question about `addr`. The head the client saw moves back to
    /// the nearest complete turn boundary, so the answer never reads half of a tool batch.
    pub fn prepare_btw(
        &self,
        addr: &SessionAddr,
        request: &BtwRequest,
    ) -> Result<BtwCall, KernelError> {
        let question = request.question.trim();
        if question.is_empty() {
            return Err(KernelError::Invalid("the question is empty".to_owned()));
        }
        let family = self.inner.model.family().to_owned();
        let (session_id, anchor, selection, snap, member, leads, names) = self.with_db(|conn| {
            let session = tree::session(conn, &addr.session)?;
            let branch = tree::branch(conn, session.id, addr)?;
            let mut path = tree::path(conn, &addr.session, branch.head)?;
            if let Some(head) = request.head {
                let at = path
                    .iter()
                    .position(|node| node.id == head)
                    .ok_or_else(|| {
                        KernelError::NotFound(format!(
                            "node {head} is not on branch {}",
                            addr.branch
                        ))
                    })?;
                path.truncate(at + 1);
            }
            path.truncate(turn_boundary(&path));
            let anchor = path.last().map(|node| node.id);
            let selection = self.model_selection(&path)?;
            let snap = self.pin_workspace_in(conn, addr)?;
            Ok((
                session.id,
                anchor,
                selection,
                snap,
                team::member_for(conn, session.id)?.is_some(),
                team::leads(conn, session.id)?,
                super::sessions::names_itself(conn, session.id)?,
            ))
        })?;
        let identity = self.inner.model.identity(selection.as_ref());
        let sections = snap.sections();
        // The same tools as a run step of this session, so the prompt prefix is the same.
        let mut tools = snap.tools();
        tools.retain(|tool| match tool.name.as_str() {
            SEND | WAIT_FOR => member,
            START_MEMBER => leads,
            SET_TITLE => names,
            _ => true,
        });
        let mut messages = self.with_db(|conn| {
            Self::project_path(
                conn,
                addr,
                session_id,
                anchor,
                (&family, identity),
                &sections,
            )
        })?;
        messages.push(Message::User {
            text: format!("{BTW_REMINDER}\n\n{question}"),
            steered: false,
            images: Vec::new(),
        });
        Ok(BtwCall {
            anchor_node_id: anchor,
            model: selection
                .as_ref()
                .map(|selected| selected.model.clone())
                .unwrap_or_default(),
            session_id,
            registry_rev: snap.rev,
            request: ModelRequest {
                selection,
                messages,
                tools,
                cache_key: Some(addr.session.clone()),
                disable_tool_calls: true,
                ephemeral_store: true,
            },
        })
    }

    /// Sends a side question. Only its generation row is written. Dropping the future drops the
    /// model stream.
    pub async fn run_btw(
        &self,
        call: BtwCall,
        sink: &(dyn Fn(Delta) + Send + Sync),
    ) -> Result<ModelTurn, KernelError> {
        let (turn, _) = self
            .side_request(
                call.session_id,
                call.registry_rev,
                0,
                None,
                self.inner.model.complete(call.request, sink),
            )
            .await?;
        Ok(turn)
    }

    /// Writes a side question and its answer as a new branch under `anchor_head`. The anchor must
    /// still be a complete turn boundary of this session. No branch head moves.
    pub(super) fn keep_btw(
        &self,
        addr: &SessionAddr,
        op: &OpId,
        anchor_head: Option<i64>,
        name: Option<&str>,
        question: &str,
        answer: &str,
    ) -> Result<Ack, KernelError> {
        if question.trim().is_empty() || answer.trim().is_empty() {
            return Err(KernelError::Invalid(
                "the question and the answer must not be empty".to_owned(),
            ));
        }
        let name = name.map(str::trim).filter(|name| !name.is_empty());
        let request = op_fingerprint(
            "keep_btw",
            json!({
                "addr": addr,
                "anchor_head": anchor_head,
                "name": name,
                "question": question,
                "answer": answer,
            }),
        );
        let (ack, envs) = self.write(|tx| {
            let s = tree::session(tx, &addr.session)?;
            team::admit_write(tx, s.id)?;
            if let Some(env) = tree::claim_op(tx, s.id, &op.0, &request)? {
                return Ok((duplicate_ack(&env), Vec::new()));
            }
            tree::branch(tx, s.id, addr)?;
            if let Some(anchor) = anchor_head {
                tree::node(tx, &addr.session, anchor)?;
                if safe_turn_boundary(tx, &addr.session, Some(anchor))? != Some(anchor) {
                    return Err(KernelError::Invalid(format!(
                        "node {anchor} is not a complete turn boundary"
                    )));
                }
            }
            let branch = new_branch_id();
            let name = name.map_or_else(
                || format!("btw-{}", branch.get(1..7).unwrap_or(&branch)),
                str::to_owned,
            );
            let new_addr = SessionAddr {
                session: addr.session.clone(),
                branch,
            };
            let meta = json!({ "source": BTW_SOURCE });
            let user = tree::insert_node(
                tx,
                s.id,
                tree::NewNode {
                    parent: anchor_head,
                    gen_id: None,
                    kind: NodeKind::User,
                    call_node_id: None,
                    call_id: None,
                    body: question,
                    meta: Some(meta.clone()),
                },
            )?;
            let assistant = tree::insert_node(
                tx,
                s.id,
                tree::NewNode {
                    parent: Some(user),
                    gen_id: None,
                    kind: NodeKind::Assistant,
                    call_node_id: None,
                    call_id: None,
                    body: answer,
                    meta: Some(meta),
                },
            )?;
            tx.execute(
                "INSERT INTO branch (session_id, id, name, head_node_id, rev, updated_ms)
                 VALUES (?1, ?2, ?3, ?4, 1, ?5)",
                rusqlite::params![s.id, new_addr.branch, name, assistant, db::now_ms()],
            )?;
            let mut envs = Vec::with_capacity(3);
            for id in [user, assistant] {
                let node = tree::node(tx, &addr.session, id)?;
                envs.push(tree::log(
                    tx,
                    s.id,
                    None,
                    &new_addr,
                    None,
                    tree::node_event(&new_addr, node),
                )?);
            }
            let moved = tree::log(
                tx,
                s.id,
                Some(op.0.as_str()),
                &new_addr,
                None,
                branch_moved(&new_addr, Some(assistant), 1),
            )?;
            let ack = Ack {
                seq: moved.seq,
                node: Some(assistant),
                branch: Some(new_addr.branch.clone()),
                ..Ack::default()
            };
            envs.push(moved);
            Ok((ack, envs))
        })?;
        self.emit(envs);
        self.sync_search();
        Ok(ack)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Value;
    use vf_harness_proto::tree::{Node, NodeKind};

    use super::turn_boundary;

    fn node(id: i64, kind: NodeKind, call: Option<i64>) -> Node {
        Node {
            id,
            session_uid: "s".to_owned(),
            parent_id: (id > 1).then_some(id - 1),
            gen_id: None,
            kind,
            call_node_id: call,
            call_id: None,
            body: String::new(),
            body_bytes: None,
            body_truncated: false,
            meta: None::<Value>,
            blobs: Vec::new(),
            created_ms: 0,
        }
    }

    #[test]
    fn turn_boundary_stops_before_open_batches_and_lone_reasoning() {
        use NodeKind::{Assistant, Reasoning, System, ToolCall, ToolResult, User};
        let cases: &[(&[(NodeKind, Option<i64>)], usize)] = &[
            (&[], 0),
            (&[(System, None)], 1),
            (&[(System, None), (User, None), (Reasoning, None)], 2),
            (
                &[
                    (System, None),
                    (User, None),
                    (Reasoning, None),
                    (Assistant, None),
                ],
                4,
            ),
            (
                &[
                    (User, None),
                    (Reasoning, None),
                    (ToolCall, None),
                    (ToolCall, None),
                    (ToolResult, Some(3)),
                ],
                1,
            ),
            (
                &[
                    (User, None),
                    (ToolCall, None),
                    (ToolCall, None),
                    (ToolResult, Some(2)),
                    (ToolResult, Some(3)),
                ],
                5,
            ),
        ];
        for (kinds, expected) in cases {
            let path: Vec<Node> = kinds
                .iter()
                .enumerate()
                .map(|(at, (kind, call))| node(at as i64 + 1, *kind, *call))
                .collect();
            assert_eq!(turn_boundary(&path), *expected, "{kinds:?}");
        }
    }
}
