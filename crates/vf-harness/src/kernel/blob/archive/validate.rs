//! Validate the complete graph before opening the destination transaction.

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;
use vf_harness_proto::events::ContentPart;
use vf_harness_proto::rollback::FileRollbackRange;
use vf_harness_proto::tree::{Node, NodeKind};

use super::{MAX_ARCHIVE, MAX_ROWS, Manifest, State, history, invalid, json_error};
use crate::ext::state::{MAX_SCOPE_BYTES, valid_key};
use crate::kernel::{KernelError, blob, content_text};

#[derive(PartialEq)]
pub(super) struct File {
    pub len: usize,
    pub recipe: String,
}

// Use the same list of structural links for validation and for translation.
// User arguments, plugin values and display data are opaque, even if they
// happen to contain properties with the same names.
pub(super) fn references(
    node: &mut Node,
    mut map: impl FnMut(i64, Option<NodeKind>) -> Result<i64, KernelError>,
) -> Result<(), KernelError> {
    if let Some(parent) = &mut node.parent_id {
        *parent = map(*parent, None)?;
    }
    if let Some(call) = &mut node.call_node_id {
        *call = map(*call, Some(NodeKind::ToolCall))?;
    }
    let Some(meta) = &mut node.meta else {
        return Ok(());
    };
    for (path, kind) in [
        ("/target", Some(NodeKind::ToolResult)),
        ("/retry_of", Some(NodeKind::ToolCall)),
        ("/covered_through", None),
        ("/refs/last_user", Some(NodeKind::User)),
    ] {
        if let Some(value) = meta.pointer_mut(path)
            && !value.is_null()
        {
            let id = value.as_i64().ok_or_else(|| invalid("bad metadata link"))?;
            *value = Value::from(map(id, kind)?);
        }
    }
    Ok(())
}

fn bindings(
    node: &Node,
    files: &mut BTreeMap<String, File>,
) -> Result<Option<FileRollbackRange>, KernelError> {
    let mut slots = HashMap::new();
    for b in &node.blobs {
        if b.slot.is_empty()
            || b.slot.contains('\0')
            || slots.insert(b.slot.as_str(), b).is_some()
            || b.mime.is_empty()
            || b.mime.chars().any(char::is_control)
            || b.byte_len > MAX_ARCHIVE as u64
            || b.content_hash.len() != 64
            || b.recipe_hash.len() != 64
            || blob::parse_hash(&b.content_hash)?.to_hex() != b.content_hash
            || blob::parse_hash(&b.recipe_hash)?.to_hex() != b.recipe_hash
        {
            return Err(invalid("invalid attachment binding"));
        }
        let file = File {
            len: b.byte_len as usize,
            recipe: b.recipe_hash.clone(),
        };
        if let Some(existing) = files.get(&b.content_hash) {
            if *existing != file {
                return Err(invalid("conflicting file descriptors"));
            }
        } else {
            files.insert(b.content_hash.clone(), file);
        }
    }
    if node.kind == NodeKind::User {
        let mut count = 0;
        if let Some(content) = node.meta.as_ref().and_then(|m| m.get("content")) {
            let parts: Vec<ContentPart> =
                serde_json::from_value(content.clone()).map_err(json_error)?;
            if content_text(&parts) != node.body {
                return Err(invalid("inconsistent prompt text"));
            }
            for part in parts {
                if let ContentPart::Blob { hash, mime } = part {
                    let slot = format!("attachment:{count}");
                    let b = slots
                        .get(slot.as_str())
                        .ok_or_else(|| invalid("missing prompt attachment"))?;
                    if hash.len() != 64
                        || blob::parse_hash(&hash)?.to_hex() != b.content_hash
                        || mime != b.mime
                    {
                        return Err(invalid("inconsistent prompt attachment"));
                    }
                    count += 1;
                }
            }
        }
        if count != slots.len() {
            return Err(invalid("unexpected prompt attachment"));
        }
    }
    history::check(node, &slots)
}

// Charge the compact JSON length of each visible plugin object. Entry lengths
// include a comma, so the total has one spare comma in place of the closing brace.
#[derive(Default)]
struct Scope<'a> {
    entries: HashMap<(&'a str, &'a str), usize>,
    sizes: HashMap<&'a str, usize>,
}

impl<'a> Scope<'a> {
    fn replace(&mut self, state: &'a State, size: usize) -> usize {
        let previous = self
            .entries
            .insert((&state.plugin, &state.key), size)
            .unwrap_or_default();
        let total = self.sizes.entry(state.plugin.as_str()).or_default();
        *total = *total - previous + size;
        previous
    }

    fn apply(&mut self, rows: &[&'a State]) -> Result<Vec<usize>, KernelError> {
        let mut undo = Vec::new();
        for row in rows {
            let size = match &row.value_json {
                Some(raw) => {
                    let value: Value = serde_json::from_str(raw).map_err(json_error)?;
                    serde_json::to_vec(&row.key).map_err(json_error)?.len()
                        + 2
                        + value.to_string().len()
                }
                None => 0,
            };
            undo.push(self.replace(row, size));
        }
        for row in rows {
            if self.sizes[row.plugin.as_str()] + 1 > MAX_SCOPE_BYTES {
                return Err(invalid("plugin state too large"));
            }
        }
        Ok(undo)
    }
}

impl Manifest {
    pub(super) fn validate(&mut self) -> Result<BTreeMap<String, File>, KernelError> {
        if self.nodes.len() + self.state.len() + self.branches.len() + self.generations.len()
            > MAX_ROWS
            || uuid::Uuid::parse_str(&self.session).is_err()
        {
            return Err(invalid("invalid session or row count"));
        }
        let mut gens = HashSet::new();
        for g in &self.generations {
            if g.id <= 0
                || !gens.insert(g.id)
                || g.registry_rev < 0
                || [g.tokens_in, g.tokens_out, g.cache_read, g.cache_write]
                    .into_iter()
                    .flatten()
                    .any(|n| n < 0)
            {
                return Err(invalid("invalid generation"));
            }
        }
        let mut ids = HashSet::new();
        let mut files = BTreeMap::new();
        let mut ranges: HashMap<i64, Vec<FileRollbackRange>> = HashMap::new();
        let mut children: HashMap<Option<i64>, Vec<usize>> = HashMap::new();
        let mut previous = 0;
        for (index, n) in self.nodes.iter().enumerate() {
            if n.id <= previous
                || n.session_uid != self.session
                || n.parent_id.is_some_and(|p| !ids.contains(&p))
                || n.gen_id.is_some_and(|g| !gens.contains(&g))
            {
                return Err(invalid("invalid node order, owner or parent"));
            }
            // A rollback can describe a previous head, detached by a move.
            // Validate its range on the path to that tip, not the current path.
            if let Some(range) = bindings(n, &mut files)? {
                if !ids.contains(&range.tip_node_id) {
                    return Err(invalid("unknown rollback tip"));
                }
                ranges.entry(range.tip_node_id).or_default().push(range);
            }
            previous = n.id;
            ids.insert(n.id);
            children.entry(n.parent_id).or_default().push(index);
        }
        let mut branches = HashSet::new();
        for b in &self.branches {
            if b.session_uid != self.session
                || b.name.trim().is_empty()
                || b.rev >= i64::MAX as u64
                || !identifier(&b.id)
                || matches!(b.id.as_str(), "." | "..")
                || !branches.insert(b.id.as_str())
                || b.head_node_id.is_some_and(|n| !ids.contains(&n))
            {
                return Err(invalid("invalid branch"));
            }
        }
        if !branches.contains("main") || !branches.contains(self.active_branch.as_str()) {
            return Err(invalid("missing main or active branch"));
        }
        let mut keys = HashSet::new();
        let mut states: HashMap<Option<i64>, Vec<&State>> = HashMap::new();
        for s in &self.state {
            if !identifier(&s.plugin)
                || !valid_key(&s.key)
                || !keys.insert((s.node, &s.plugin, &s.key))
                || s.node.is_some_and(|id| !ids.contains(&id))
                || s.node.is_none() && s.value_json.is_none()
            {
                return Err(invalid("invalid plugin state"));
            }
            states.entry(s.node).or_default().push(s);
        }
        if let Some(session) = states.get(&None) {
            Scope::default().apply(session)?;
        }
        // An iterative depth-first walk bounds stack use for long histories.
        // Only ancestors can be named by a result, retry, override or summary.
        struct Undo {
            sizes: Vec<usize>,
            settled: Option<i64>,
        }
        let mut chain = Vec::new();
        let mut scope = Scope::default();
        let mut path = HashMap::new();
        let mut pending = HashSet::new();
        let mut stack: Vec<(usize, Option<Undo>)> = children
            .remove(&None)
            .unwrap_or_default()
            .into_iter()
            .map(|idx| (idx, None))
            .collect();
        while let Some((idx, undo)) = stack.pop() {
            let n = &mut self.nodes[idx];
            let patches = states
                .get(&Some(n.id))
                .map(Vec::as_slice)
                .unwrap_or_default();
            if let Some(Undo { sizes, settled }) = undo {
                path.remove(&n.id);
                chain.pop();
                if n.kind == NodeKind::ToolCall {
                    pending.remove(&n.id);
                }
                if let Some(call) = settled {
                    pending.insert(call);
                }
                for (s, size) in patches.iter().zip(sizes) {
                    scope.replace(s, size);
                }
                continue;
            }
            if let Some(meta) = &n.meta {
                // Legacy compactions have no coverage marker. Explicit coverage
                // must agree with the boundary used to trim the model's path.
                if n.kind == NodeKind::Compaction
                    && let Some(covered) = meta.get("covered_through")
                    && (n.parent_id.is_none()
                        || covered.as_i64() != n.parent_id
                        || !pending.is_empty())
                {
                    return Err(invalid("invalid compaction boundary"));
                }
                for key in ["adopted_from", "subtask_branch"] {
                    if let Some(value) = meta.get(key)
                        && !value.as_str().is_some_and(|id| branches.contains(id))
                    {
                        return Err(invalid("unknown branch link"));
                    }
                }
            }
            let result = matches!(n.kind, NodeKind::ToolResult | NodeKind::SkippedToolResult);
            if result != n.call_node_id.is_some()
                || (result || n.kind == NodeKind::ToolCall) != n.call_id.is_some()
            {
                return Err(invalid("invalid tool link"));
            }
            if let Some(call) = n.call_node_id
                && path.get(&call) != Some(&(NodeKind::ToolCall, n.call_id.clone()))
            {
                return Err(invalid("tool result mismatches its call"));
            }
            references(n, |id, expected| {
                let (kind, _) = path
                    .get(&id)
                    .ok_or_else(|| invalid("link outside ancestor path"))?;
                if let Some(expected) = expected
                    && *kind != expected
                    && !(expected == NodeKind::ToolResult
                        && matches!(*kind, NodeKind::SkippedToolResult | NodeKind::User))
                {
                    return Err(invalid("wrong link target"));
                }
                Ok(id)
            })?;
            chain.push(n.id);
            for range in ranges.remove(&n.id).unwrap_or_default() {
                let start = (chain.len() as u64)
                    .checked_sub(range.steps)
                    .ok_or_else(|| invalid("rollback range exceeds history"))?;
                let anchor = start.checked_sub(1).map(|i| chain[i as usize]);
                if range.first_step != start + 1 || range.anchor_node_id != anchor {
                    return Err(invalid("inconsistent rollback range"));
                }
            }
            path.insert(n.id, (n.kind, n.call_id.clone()));
            if n.kind == NodeKind::ToolCall {
                pending.insert(n.id);
            }
            let undo = Undo {
                sizes: scope.apply(patches)?,
                settled: n.call_node_id.filter(|call| pending.remove(call)),
            };
            stack.push((idx, Some(undo)));
            if let Some(next) = children.remove(&Some(n.id)) {
                stack.extend(next.into_iter().map(|child| (child, None)));
            }
        }
        Ok(files)
    }
}

fn identifier(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 128
        && id
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.-".contains(&c))
}
