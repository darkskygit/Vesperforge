//! Grammar mask generation and caching for structured JSON and strict tool schemas.
//!
//! A grammar is a byte-level pushdown automaton plus transitions on dedicated control-token
//! IDs. For a state, the allowed vocabulary is a bitmap of `ceil(vocab_size / 32)` `u32`
//! words (about 31 KB for a 248K vocabulary), computed on the host in parallel and cached
//! per state:
//!
//! * structural states walk a byte trie of the vocabulary and prune at the first rejected
//!   byte;
//! * free-text states (inside a JSON string, a raw tool-argument string, open reasoning)
//!   admit every token of a precomputed safe class directly and simulate only the rest.
//!
//! Two grammars:
//!
//! * [`GrammarSpec::Json`]: `text.format` `json_object` or a JSON Schema subset (objects with
//!   `properties`/`required`/`additionalProperties`, arrays, strings with `enum`, numbers,
//!   integers, booleans, null, `enum`/`const` literals and `type` unions). Stop tokens are
//!   allowed only once the top-level value is complete.
//! * [`GrammarSpec::ToolCalls`]: strict function calling in a dialect's wire format (Qwen
//!   `<function=...>`/`<parameter=...>` text framing or GLM `<arg_key>/<arg_value>` IDs).
//!   Optional reasoning stays free until `</think>`, then only whitespace and calls follow;
//!   argument names, required arguments and typed values follow each tool's schema.
//!
//! Whitespace runs between JSON tokens are bounded so a constrained lane cannot loop on
//! whitespace forever.

use std::{
    collections::HashMap,
    fmt,
    hash::Hash,
    sync::{Arc, Mutex, OnceLock},
};

use rayon::prelude::*;
use serde_json::Value;

use crate::dialect::{Dialect, DialectKind, ToolDef, inkling2_call_head};

const MAX_WS: u8 = 16;
const MAX_DEPTH: usize = 32;
const MAX_INT_DIGITS: u8 = 64;
const MAX_EXP_DIGITS: u8 = 2;
const MAX_TOOL_ARGS: usize = 64;
const MASK_CACHE_ENTRIES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarError(pub String);

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GrammarError {}

fn error(message: impl Into<String>) -> GrammarError {
    GrammarError(message.into())
}

// ---------------------------------------------------------------------------------------
// Vocabulary.

/// Decode a byte-level BPE token spelling (GPT-2 `bytes_to_unicode` alphabet).
pub fn byte_level_decode(token: &str) -> Option<Vec<u8>> {
    static TABLE: OnceLock<[u16; 512]> = OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [0u16; 512];
        let mut next = 256u32;
        for byte in 0u32..256 {
            let printable = (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte);
            let code = if printable {
                byte
            } else {
                next += 1;
                next - 1
            };
            if (code as usize) < table.len() {
                table[code as usize] = byte as u16 + 1;
            }
        }
        table
    });
    let mut out = Vec::with_capacity(token.len());
    for c in token.chars() {
        let code = c as usize;
        if code >= table.len() || table[code] == 0 {
            return None;
        }
        out.push((table[code] - 1) as u8);
    }
    Some(out)
}

const FLAG_NO_NEWLINE: u8 = 1;
const FLAG_JSON_STRING_SAFE: u8 = 2;
/// The token's bytes are complete, valid UTF-8.
const FLAG_UTF8: u8 = 4;
const FLAG_NO_LT: u8 = 8;

/// Strict UTF-8 decoding state in one byte: the low two bits count the continuation bytes
/// still due, the rest names the range the next one must fall in (`0`: `80..BF`, `1`:
/// `A0..BF`, `2`: `80..9F`, `3`: `90..BF`, `4`: `80..8F`). This rejects overlong forms,
/// surrogates and code points above U+10FFFF, exactly like `str::from_utf8`.
fn utf8_start(b: u8) -> Option<u8> {
    Some(match b {
        0xC2..=0xDF => 1,
        0xE0 => 2 | 1 << 2,
        0xE1..=0xEC | 0xEE..=0xEF => 2,
        0xED => 2 | 2 << 2,
        0xF0 => 3 | 3 << 2,
        0xF1..=0xF3 => 3,
        0xF4 => 3 | 4 << 2,
        _ => return None,
    })
}

fn utf8_next(state: u8, b: u8) -> Option<u8> {
    let (lo, hi) = match state >> 2 {
        0 => (0x80, 0xBF),
        1 => (0xA0, 0xBF),
        2 => (0x80, 0x9F),
        3 => (0x90, 0xBF),
        _ => (0x80, 0x8F),
    };
    (lo..=hi).contains(&b).then(|| (state & 3) - 1)
}

/// Text state after byte `b` (`utf8` as above; `0` between code points).
fn utf8_step(utf8: u8, b: u8) -> Option<u8> {
    if utf8 != 0 {
        utf8_next(utf8, b)
    } else if b >= 0x80 {
        utf8_start(b)
    } else {
        Some(0)
    }
}

/// `bytes` is valid UTF-8 or a valid prefix of it.
fn utf8_prefix(bytes: &[u8]) -> bool {
    match std::str::from_utf8(bytes) {
        Ok(_) => true,
        Err(e) => e.error_len().is_none(),
    }
}

#[derive(Default)]
struct TrieNode {
    children: Vec<(u8, u32)>,
    tokens: Vec<u32>,
}

const FAST_CLASSES: [u8; 6] = [
    0,
    FLAG_NO_LT,
    FLAG_UTF8,
    FLAG_NO_NEWLINE | FLAG_UTF8,
    FLAG_NO_LT | FLAG_UTF8,
    FLAG_JSON_STRING_SAFE,
];

/// Byte spellings of ordinary tokens (`None` for control/special/unused IDs) and their trie.
pub struct Vocabulary {
    size: usize,
    bytes: Vec<Option<Box<[u8]>>>,
    ordinary_count: usize,
    special: Vec<u32>,
    fast_masks: [(TokenMask, Vec<u32>); 6],
    trie: Vec<TrieNode>,
}

impl fmt::Debug for Vocabulary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vocabulary")
            .field("size", &self.size)
            .field("ordinary", &self.ordinary_count)
            .finish()
    }
}

impl Vocabulary {
    fn fast_class_index(class: u8) -> usize {
        match class {
            0 => 0,
            FLAG_NO_LT => 1,
            FLAG_UTF8 => 2,
            c if c == FLAG_NO_NEWLINE | FLAG_UTF8 => 3,
            c if c == FLAG_NO_LT | FLAG_UTF8 => 4,
            FLAG_JSON_STRING_SAFE => 5,
            _ => unreachable!("unknown fast token class"),
        }
    }

    pub fn new(bytes: Vec<Option<Vec<u8>>>) -> Self {
        let size = bytes.len();
        let bytes: Vec<Option<Box<[u8]>>> = bytes.into_iter()
            .map(|token| token.filter(|b| !b.is_empty()).map(Vec::into_boxed_slice))
            .collect();
        let mut trie = vec![TrieNode::default()];
        let mut ordinary_count = 0usize;
        let mut special = Vec::new();
        let mut fast_masks = std::array::from_fn(|_| (TokenMask::empty(size), Vec::new()));
        for (id, token) in bytes.iter().enumerate() {
            let id_u32 = id as u32;
            let Some(token) = token else {
                special.push(id_u32);
                continue;
            };
            ordinary_count += 1;
            let mut flag = 0;
            if !token.contains(&b'\n') {
                flag |= FLAG_NO_NEWLINE;
            }
            if !token.contains(&b'<') {
                flag |= FLAG_NO_LT;
            }
            if std::str::from_utf8(token).is_ok() {
                flag |= FLAG_UTF8;
                if token.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
                    flag |= FLAG_JSON_STRING_SAFE;
                }
            }
            for (slot, &class) in fast_masks.iter_mut().zip(FAST_CLASSES.iter()) {
                if class == 0 || flag & class == class {
                    slot.0.set(id_u32);
                } else {
                    slot.1.push(id_u32);
                }
            }
            let mut node = 0usize;
            for &b in token.iter() {
                node = match trie[node].children.binary_search_by_key(&b, |&(c, _)| c) {
                    Ok(at) => trie[node].children[at].1 as usize,
                    Err(at) => {
                        let index = trie.len() as u32;
                        trie[node].children.insert(at, (b, index));
                        trie.push(TrieNode::default());
                        index as usize
                    }
                };
            }
            trie[node].tokens.push(id_u32);
        }
        Self { size, bytes, ordinary_count, special, fast_masks, trie }
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize)?.as_deref()
    }
}

/// Allowed-token bitmap: bit `id % 32` of word `id / 32`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenMask {
    pub words: Vec<u32>,
}

impl TokenMask {
    pub fn empty(vocab: usize) -> Self {
        Self { words: vec![0; vocab.div_ceil(32)] }
    }

    pub fn allows(&self, id: u32) -> bool {
        self.words.get(id as usize / 32).is_some_and(|word| word >> (id % 32) & 1 == 1)
    }

    pub fn set(&mut self, id: u32) {
        self.words[id as usize / 32] |= 1 << (id % 32);
    }

    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }
}

// ---------------------------------------------------------------------------------------
// JSON Schema subset.

#[derive(Clone, Debug, PartialEq)]
enum Node {
    Any,
    Object { props: Vec<(Vec<u8>, u32)>, required: u64, additional: Option<u32> },
    Array { items: u32 },
    Str { enums: Option<Vec<Vec<u8>>>, dsml: Vec<Vec<u8>> },
    Number { integer: bool },
    Lits(Vec<Vec<u8>>),
    Union(Vec<u32>),
}

const ANY: u32 = 0;
const ANY_OBJECT: u32 = 1;
const ANY_ARRAY: u32 = 2;
const ANY_STRING: u32 = 3;
const NUMBER: u32 = 4;
const BOOLEAN: u32 = 5;
const NULL: u32 = 6;

#[derive(Clone, Debug)]
struct Schemas {
    nodes: Vec<Node>,
}

/// JSON string body (escaped, without quotes) of a property name or enum value.
fn json_body(text: &str) -> Vec<u8> {
    let quoted = Value::String(text.into()).to_string();
    quoted.as_bytes()[1..quoted.len() - 1].to_vec()
}

struct SchemaContext<'a> {
    root: &'a Value,
    active: Vec<*const Value>,
    remaining: usize,
}

impl<'a> SchemaContext<'a> {
    fn new(root: &'a Value) -> Self {
        Self { root, active: Vec::new(), remaining: 65_536 }
    }

    fn target<'s>(&self, schema: &'s Value) -> Result<Option<(&'s str, &'a Value)>, GrammarError> {
        let Some(reference) = schema.get("$ref") else { return Ok(None) };
        let reference = reference.as_str().ok_or_else(|| error("$ref must be a string"))?;
        let allowed = |key: &str| matches!(key, "$ref" | "$defs" | "definitions" | "description" | "title" | "default");
        if schema.as_object().is_some_and(|object| object.keys().any(|key| !allowed(key))) {
            return Err(error("$ref siblings must be schema definitions or metadata"));
        }
        Ok(Some((reference, self.resolve(reference)?)))
    }

    fn resolve(&self, reference: &str) -> Result<&'a Value, GrammarError> {
        let pointer = reference.strip_prefix('#').filter(|pointer| {
            pointer.starts_with("/$defs/") || pointer.starts_with("/definitions/")
        }).ok_or_else(|| error(format!("unsupported schema reference {reference}")))?;
        for (index, byte) in pointer.bytes().enumerate() {
            if byte == b'~' && !matches!(pointer.as_bytes().get(index + 1), Some(b'0' | b'1')) {
                return Err(error(format!("invalid JSON pointer in schema reference {reference}")));
            }
        }
        self.root.pointer(pointer).ok_or_else(|| error(format!("unresolved schema reference {reference}")))
    }
}

/// Follow a chain of local aliases for callers that inspect a schema's shape.
pub(crate) fn resolve_schema_alias<'a>(root: &'a Value, schema: &'a Value) -> Result<&'a Value, GrammarError> {
    let ctx = SchemaContext::new(root);
    let mut schema = schema;
    let mut seen = Vec::new();
    while let Some((reference, target)) = ctx.target(schema)? {
        let identity = std::ptr::from_ref(target);
        if seen.contains(&identity) {
            return Err(error(format!("recursive schema reference {reference} is unsupported")));
        }
        if seen.len() >= MAX_DEPTH {
            return Err(error("schema reference chain is too deep"));
        }
        seen.push(identity);
        schema = target;
    }
    Ok(schema)
}

/// Validate a response schema before handing it to an inference backend.
pub fn validate_schema(schema: &Value, strict: bool) -> Result<(), GrammarError> {
    Schemas::new().compile(schema, strict, 0).map(|_| ())
}

impl Schemas {
    fn new() -> Self {
        Self {
            nodes: vec![
                Node::Any,
                Node::Object { props: Vec::new(), required: 0, additional: Some(ANY) },
                Node::Array { items: ANY },
                Node::Str { enums: None, dsml: Vec::new() },
                Node::Number { integer: false },
                Node::Lits(vec![b"true".to_vec(), b"false".to_vec()]),
                Node::Lits(vec![b"null".to_vec()]),
            ],
        }
    }

    fn push(&mut self, node: Node) -> u32 {
        self.nodes.push(node);
        (self.nodes.len() - 1) as u32
    }

    /// Compile a schema. `strict` follows the Responses strict contract: every object
    /// property is required and no additional properties are allowed.
    fn compile(&mut self, schema: &Value, strict: bool, depth: usize) -> Result<u32, GrammarError> {
        self.compile_with_root(schema, schema, strict, depth)
    }

    fn compile_with_root(
        &mut self,
        root: &Value,
        schema: &Value,
        strict: bool,
        depth: usize,
    ) -> Result<u32, GrammarError> {
        self.compile_at(schema, strict, depth, &mut SchemaContext::new(root))
    }

    fn compile_at(&mut self, schema: &Value, strict: bool, depth: usize, ctx: &mut SchemaContext<'_>) -> Result<u32, GrammarError> {
        ctx.remaining = ctx.remaining.checked_sub(1).ok_or_else(|| error("schema expands to too many nodes"))?;
        if depth > MAX_DEPTH {
            return Err(error("schema nests too deeply"));
        }
        let Some(object) = schema.as_object() else {
            return match schema {
                Value::Bool(true) => Ok(ANY),
                _ => Err(error("schema must be an object")),
            };
        };
        if let Some((reference, target)) = ctx.target(schema)? {
            let identity = std::ptr::from_ref(target);
            if ctx.active.contains(&identity) {
                return Err(error(format!("recursive schema reference {reference} is unsupported")));
            }
            ctx.active.push(identity);
            let node = self.compile_at(target, strict, depth + 1, ctx);
            ctx.active.pop();
            return node;
        }
        if let Some(value) = object.get("const") {
            return Ok(self.literals(std::slice::from_ref(value)));
        }
        if let Some(Value::Array(values)) = object.get("enum") {
            if values.is_empty() {
                return Err(error("empty enum"));
            }
            return Ok(self.literals(values));
        }
        if let Some(Value::Array(branches)) = object.get("anyOf").or_else(|| object.get("oneOf")) {
            let nodes = branches.iter().map(|b| self.compile_at(b, strict, depth + 1, ctx)).collect::<Result<Vec<_>, _>>()?;
            return self.union(nodes, object.get("anyOf").is_some());
        }
        let types: Vec<&str> = match object.get("type") {
            Some(Value::String(t)) => vec![t.as_str()],
            Some(Value::Array(list)) => list.iter().filter_map(Value::as_str).collect(),
            None if object.contains_key("properties") => vec!["object"],
            None if object.contains_key("items") => vec!["array"],
            None => return Ok(ANY),
            _ => return Err(error("invalid schema type")),
        };
        let mut nodes = Vec::new();
        for kind in types {
            nodes.push(match kind {
                "object" => {
                    let mut props = Vec::new();
                    let mut required = 0u64;
                    let required_names: Vec<&str> = object.get("required").and_then(Value::as_array)
                        .map(|names| names.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    if let Some(Value::Object(properties)) = object.get("properties") {
                        let mut names: Vec<&String> = properties.keys().collect();
                        names.sort();
                        if names.len() > MAX_TOOL_ARGS {
                            return Err(error("too many object properties"));
                        }
                        for (i, name) in names.iter().enumerate() {
                            let node = self.compile_at(&properties[name.as_str()], strict, depth + 1, ctx)?;
                            if strict || required_names.contains(&name.as_str()) {
                                required |= 1 << i;
                            }
                            props.push((json_body(name), node));
                        }
                    }
                    let additional = match object.get("additionalProperties") {
                        _ if strict => None,
                        Some(Value::Bool(false)) => None,
                        Some(Value::Object(_)) => Some(self.compile_at(&object["additionalProperties"], strict, depth + 1, ctx)?),
                        _ => Some(ANY),
                    };
                    self.push(Node::Object { props, required, additional })
                }
                "array" => {
                    let items = match object.get("items") {
                        Some(items) => self.compile_at(items, strict, depth + 1, ctx)?,
                        None => ANY,
                    };
                    self.push(Node::Array { items })
                }
                "string" => ANY_STRING,
                "number" => NUMBER,
                "integer" => self.push(Node::Number { integer: true }),
                "boolean" => BOOLEAN,
                "null" => NULL,
                other => return Err(error(format!("unsupported schema type {other}"))),
            });
        }
        self.union(nodes, true)
    }

    fn literals(&mut self, values: &[Value]) -> u32 {
        if values.iter().all(Value::is_string) {
            let enums = values.iter().map(|v| json_body(v.as_str().expect("string"))).collect();
            return self.push(Node::Str { enums: Some(enums), dsml: Vec::new() });
        }
        let lits = values.iter().map(|v| crate::dialect::canonical_json(v).into_bytes()).collect();
        self.push(Node::Lits(lits))
    }

    fn union(&mut self, mut nodes: Vec<u32>, can_merge: bool) -> Result<u32, GrammarError> {
        if can_merge && nodes.contains(&NUMBER) {
            nodes.retain(|node| !matches!(self.nodes[*node as usize], Node::Number { integer: true }));
        }
        if can_merge && nodes.len() > 1 && nodes.iter().all(|&id| self.is_string(id)) {
            let mut values = Vec::new();
            for id in nodes {
                match &self.nodes[id as usize] {
                    Node::Str { enums: Some(enums), .. } => values.extend(enums.iter().cloned()),
                    _ => return Ok(ANY_STRING),
                }
            }
            values.sort_unstable();
            values.dedup();
            return Ok(self.push(Node::Str { enums: Some(values), dsml: Vec::new() }));
        }
        if can_merge {
            let mut seen = std::collections::HashSet::new();
            nodes.retain(|node| seen.insert(*node));
        }
        match nodes.len() {
            0 => Err(error("empty schema union")),
            1 => Ok(nodes[0]),
            _ => {
                // Branches must be distinguishable by their first byte.
                let mut starts = [false; 256];
                for &node in &nodes {
                    for b in 0..=255u8 {
                        if self.starts(node, b) {
                            if starts[b as usize] {
                                return Err(error("schema union branches overlap on their first byte"));
                            }
                            starts[b as usize] = true;
                        }
                    }
                }
                Ok(self.push(Node::Union(nodes)))
            }
        }
    }

    fn starts(&self, node: u32, b: u8) -> bool {
        match &self.nodes[node as usize] {
            Node::Any => matches!(b, b'{' | b'[' | b'"' | b'-' | b'0'..=b'9' | b't' | b'f' | b'n'),
            Node::Object { .. } => b == b'{',
            Node::Array { .. } => b == b'[',
            Node::Str { .. } => b == b'"',
            Node::Number { .. } => b == b'-' || b.is_ascii_digit(),
            Node::Lits(lits) => lits.iter().any(|lit| lit.first() == Some(&b)),
            Node::Union(nodes) => nodes.iter().any(|&n| self.starts(n, b)),
        }
    }

    fn is_string(&self, node: u32) -> bool {
        matches!(self.nodes[node as usize], Node::Str { .. })
    }
}

// ---------------------------------------------------------------------------------------
// JSON pushdown automaton.

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumPhase {
    Start,
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

impl NumPhase {
    fn accepting(self) -> bool {
        matches!(self, Self::Zero | Self::Int | Self::Frac | Self::ExpDigits)
    }
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Esc {
    None,
    Backslash,
    Hex(u8),
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjPhase {
    Start,
    Key,
    Colon,
    AfterValue,
    AfterComma,
}

/// One open JSON value of a [`GrammarState`] stack (opaque outside this module).
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Frame {
    Value { node: u32, ws: u8 },
    Obj { node: u32, phase: ObjPhase, seen: u64, key: Vec<u8>, ws: u8 },
    Arr { node: u32, items: u8, after_value: bool, ws: u8 },
    Str { node: u32, buf: Option<Vec<u8>>, esc: Esc, utf8: u8 },
    /// `digits` counts the digits of the integer part, then of the exponent.
    Num { integer: bool, phase: NumPhase, digits: u8 },
    Lit { node: u32, buf: Vec<u8> },
}

enum Fed {
    Ok,
    /// The top value completed before this byte; feed the byte to the parent.
    Replay,
    Reject,
}

fn ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

impl Schemas {
    /// Feed one byte to a JSON stack.
    fn feed(&self, stack: &mut Vec<Frame>, b: u8) -> Fed {
        loop {
            let depth = stack.len();
            let Some(top) = stack.last_mut() else { return Fed::Replay };
            match self.step(top, b, depth) {
                Step::Stay => return Fed::Ok,
                Step::Pop => {
                    stack.pop();
                    return Fed::Ok;
                }
                Step::PopReplay => {
                    stack.pop();
                    continue;
                }
                Step::Push(frame, replay) => {
                    stack.push(frame);
                    if !replay {
                        return Fed::Ok;
                    }
                    // The pushed frame consumes `b` itself.
                    continue;
                }
                Step::Replace(frame, replay) => {
                    *stack.last_mut().expect("top") = frame;
                    if !replay {
                        return Fed::Ok;
                    }
                    continue;
                }
                Step::Reject => return Fed::Reject,
            }
        }
    }

    fn open(&self, node: u32, b: u8, depth: usize) -> Option<(Frame, bool)> {
        match &self.nodes[node as usize] {
            Node::Any => {
                let target = match b {
                    b'{' => ANY_OBJECT,
                    b'[' => ANY_ARRAY,
                    b'"' => ANY_STRING,
                    b'-' | b'0'..=b'9' => NUMBER,
                    b't' | b'f' => BOOLEAN,
                    b'n' => NULL,
                    _ => return None,
                };
                self.open(target, b, depth)
            }
            Node::Object { .. } if b == b'{' && depth <= MAX_DEPTH => {
                Some((Frame::Obj { node, phase: ObjPhase::Start, seen: 0, key: Vec::new(), ws: 0 }, false))
            }
            Node::Array { .. } if b == b'[' && depth <= MAX_DEPTH => {
                Some((Frame::Arr { node, items: 0, after_value: false, ws: 0 }, false))
            }
            Node::Str { enums, .. } if b == b'"' => {
                Some((Frame::Str { node, buf: enums.as_ref().map(|_| Vec::new()), esc: Esc::None, utf8: 0 }, false))
            }
            Node::Number { integer } if b == b'-' || b.is_ascii_digit() => {
                Some((Frame::Num { integer: *integer, phase: NumPhase::Start, digits: 0 }, true))
            }
            Node::Lits(lits) if lits.iter().any(|lit| lit.first() == Some(&b)) => {
                Some((Frame::Lit { node, buf: Vec::new() }, true))
            }
            Node::Union(nodes) => nodes.iter().find_map(|&n| self.open(n, b, depth)),
            _ => None,
        }
    }

    fn step(&self, top: &mut Frame, b: u8, depth: usize) -> Step {
        match top {
            Frame::Value { node, ws: count } => {
                if ws(b) {
                    if *count >= MAX_WS {
                        return Step::Reject;
                    }
                    *count += 1;
                    return Step::Stay;
                }
                match self.open(*node, b, depth) {
                    Some((frame, replay)) => Step::Replace(frame, replay),
                    None => Step::Reject,
                }
            }
            Frame::Obj { node, phase, seen, key, ws: count } => {
                let Node::Object { props, required, additional } = &self.nodes[*node as usize] else {
                    unreachable!("object frame")
                };
                let unseen = |seen: u64| props.iter().enumerate().filter(move |(i, _)| seen >> i & 1 == 0);
                let can_add_key = additional.is_some() || unseen(*seen).next().is_some();
                if *phase != ObjPhase::Key && ws(b) {
                    if *count >= MAX_WS {
                        return Step::Reject;
                    }
                    *count += 1;
                    return Step::Stay;
                }
                *count = 0;
                match phase {
                    ObjPhase::Start | ObjPhase::AfterComma => match b {
                        b'"' if can_add_key => {
                            *phase = ObjPhase::Key;
                            key.clear();
                            Step::Stay
                        }
                        b'}' if *phase == ObjPhase::Start && required & !*seen == 0 => Step::Pop,
                        _ => Step::Reject,
                    },
                    ObjPhase::Key => {
                        if b == b'"' {
                            if std::str::from_utf8(key).is_err() {
                                return Step::Reject;
                            }
                            let declared = props.iter().position(|(name, _)| name == key);
                            match declared {
                                Some(i) if *seen >> i & 1 == 1 => Step::Reject,
                                Some(_) => {
                                    *phase = ObjPhase::Colon;
                                    Step::Stay
                                }
                                None if additional.is_some() => {
                                    *phase = ObjPhase::Colon;
                                    Step::Stay
                                }
                                None => Step::Reject,
                            }
                        } else if b < 0x20 || b == b'\\' {
                            Step::Reject
                        } else {
                            key.push(b);
                            if !utf8_prefix(key) {
                                return Step::Reject;
                            }
                            if additional.is_none() && !unseen(*seen).any(|(_, (name, _))| name.starts_with(key)) {
                                return Step::Reject;
                            }
                            Step::Stay
                        }
                    }
                    ObjPhase::Colon => {
                        if b != b':' {
                            return Step::Reject;
                        }
                        let value = match props.iter().position(|(name, _)| name == key) {
                            Some(i) => {
                                *seen |= 1 << i;
                                props[i].1
                            }
                            None => additional.expect("checked at the key"),
                        };
                        key.clear();
                        *phase = ObjPhase::AfterValue;
                        Step::Push(Frame::Value { node: value, ws: 0 }, false)
                    }
                    ObjPhase::AfterValue => match b {
                        b',' if can_add_key => {
                            *phase = ObjPhase::AfterComma;
                            Step::Stay
                        }
                        b'}' if required & !*seen == 0 => Step::Pop,
                        _ => Step::Reject,
                    },
                }
            }
            Frame::Arr { node, items, after_value, ws: count } => {
                let Node::Array { items: item_node } = self.nodes[*node as usize] else { unreachable!("array frame") };
                if ws(b) {
                    if *count >= MAX_WS {
                        return Step::Reject;
                    }
                    *count += 1;
                    return Step::Stay;
                }
                *count = 0;
                if *after_value {
                    return match b {
                        b',' => {
                            *after_value = false;
                            Step::Stay
                        }
                        b']' => Step::Pop,
                        _ => Step::Reject,
                    };
                }
                if b == b']' && *items == 0 {
                    return Step::Pop;
                }
                *items = items.saturating_add(1);
                *after_value = true;
                Step::Push(Frame::Value { node: item_node, ws: 0 }, true)
            }
            Frame::Str { node, buf, esc, utf8 } => {
                if *utf8 > 0 {
                    let Some(next) = utf8_next(*utf8, b) else { return Step::Reject };
                    *utf8 = next;
                    return self.str_push(*node, buf, b);
                }
                match *esc {
                    Esc::Backslash => {
                        *esc = match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => Esc::None,
                            b'u' => Esc::Hex(4),
                            _ => return Step::Reject,
                        };
                        return Step::Stay;
                    }
                    Esc::Hex(left) => {
                        if !b.is_ascii_hexdigit() {
                            return Step::Reject;
                        }
                        *esc = if left == 1 { Esc::None } else { Esc::Hex(left - 1) };
                        return Step::Stay;
                    }
                    Esc::None => {}
                }
                match b {
                    b'"' => match buf {
                        Some(buf) => {
                            let Node::Str { enums: Some(enums), .. } = &self.nodes[*node as usize] else { unreachable!() };
                            if enums.iter().any(|e| e == buf) { Step::Pop } else { Step::Reject }
                        }
                        None => Step::Pop,
                    },
                    b'\\' if buf.is_none() => {
                        *esc = Esc::Backslash;
                        Step::Stay
                    }
                    b'\\' => Step::Reject,
                    0..=0x1F => Step::Reject,
                    0x80.. => {
                        let Some(state) = utf8_start(b) else { return Step::Reject };
                        *utf8 = state;
                        self.str_push(*node, buf, b)
                    }
                    _ => self.str_push(*node, buf, b),
                }
            }
            Frame::Num { integer, phase, digits } => {
                use NumPhase::*;
                // Every number stays a finite IEEE double (below 1e64 * 10^99): at most
                // MAX_INT_DIGITS integer digits and MAX_EXP_DIGITS exponent digits.
                let digit = b.is_ascii_digit();
                if digit && matches!(*phase, Int) && *digits >= MAX_INT_DIGITS
                    || digit && matches!(*phase, ExpDigits) && *digits >= MAX_EXP_DIGITS
                {
                    return Step::Reject;
                }
                let next = match (*phase, b) {
                    (Start, b'-') => Some(Minus),
                    (Start | Minus, b'0') => Some(Zero),
                    (Start | Minus, b'1'..=b'9') => Some(Int),
                    (Int, b'0'..=b'9') => Some(Int),
                    (Zero | Int, b'.') if !*integer => Some(Dot),
                    (Dot | Frac, b'0'..=b'9') => Some(Frac),
                    (Zero | Int | Frac, b'e' | b'E') if !*integer => Some(Exp),
                    (Exp, b'+' | b'-') => Some(ExpSign),
                    (Exp | ExpSign | ExpDigits, b'0'..=b'9') => Some(ExpDigits),
                    _ => None,
                };
                match next {
                    Some(next) => {
                        *digits = match (next, *phase) {
                            (Int, Int) | (ExpDigits, ExpDigits) => *digits + 1,
                            (Int | ExpDigits, _) => 1,
                            _ => *digits,
                        };
                        *phase = next;
                        Step::Stay
                    }
                    None if phase.accepting() => Step::PopReplay,
                    None => Step::Reject,
                }
            }
            Frame::Lit { node, buf } => {
                let Node::Lits(lits) = &self.nodes[*node as usize] else { unreachable!("literal frame") };
                buf.push(b);
                if lits.iter().any(|lit| lit.starts_with(buf)) {
                    return Step::Stay;
                }
                buf.pop();
                if lits.iter().any(|lit| lit == buf) { Step::PopReplay } else { Step::Reject }
            }
        }
    }

    fn str_push(&self, node: u32, buf: &mut Option<Vec<u8>>, b: u8) -> Step {
        if let Some(buf) = buf {
            buf.push(b);
            let Node::Str { enums: Some(enums), .. } = &self.nodes[node as usize] else { unreachable!() };
            if !enums.iter().any(|e| e.starts_with(buf)) {
                return Step::Reject;
            }
        }
        Step::Stay
    }

    /// The stack can end here (a following terminator closes a pending number/literal).
    fn can_end(&self, stack: &[Frame]) -> bool {
        match stack {
            [] => true,
            [Frame::Num { phase, .. }] => phase.accepting(),
            [Frame::Lit { node, buf }] => {
                matches!(&self.nodes[*node as usize], Node::Lits(lits) if lits.iter().any(|lit| lit == buf))
            }
            _ => false,
        }
    }

    fn plain_string_top(stack: &[Frame]) -> bool {
        matches!(stack.last(), Some(Frame::Str { buf: None, esc: Esc::None, utf8: 0, .. }))
    }
}

enum Step {
    Stay,
    Pop,
    PopReplay,
    Push(Frame, bool),
    Replace(Frame, bool),
    Reject,
}

// ---------------------------------------------------------------------------------------
// Grammars.

/// What a request constrains.
#[derive(Clone, Debug, PartialEq)]
pub enum GrammarSpec {
    /// Visible output is one JSON value matching `schema` (`None`: any JSON object).
    Json { schema: Option<Value>, strict: bool },
    /// Output is optional reasoning followed by one or more strict tool calls.
    ToolCalls { tools: Vec<ToolDef>, parallel: bool, starts_in_reasoning: bool },
}

#[derive(Clone, Copy, Debug, Default)]
pub enum JsonReasoning {
    #[default]
    None,
    DialectPrefix,
    ThinkTags { starts_in_reasoning: bool, open: Option<u32>, close: Option<u32> },
}

#[derive(Clone, Debug)]
struct WireTool {
    name: Vec<u8>,
    params: Vec<(Vec<u8>, u32, bool)>,
    required: u64,
    inkling2: Option<(Vec<u8>, u32)>,
    mistral5_obj: Option<u32>,
}

const QWEN_HEAD: &[u8] = b"\n<function=";
const QWEN_PARAM: &[u8] = b"<parameter=";
const QWEN_FUNC_END: &[u8] = b"</function>";
const QWEN_VALUE_END: &[u8] = b"\n</parameter>";

const BAILING_THINK_END: &[u8] = b"</think>";
const BAILING_TOOL_OPEN: &[u8] = b"<tool_call>";
const BAILING_TOOL_END: &[u8] = b"</tool_call>";
const BAILING_KEY_OPEN: &[u8] = b"<arg_key>";
const BAILING_KEY_END: &[u8] = b"</arg_key>";
const BAILING_VAL_OPEN: &[u8] = b"<arg_value>";
const BAILING_VAL_END: &[u8] = b"</arg_value>";
const BAILING_ROLE_END: &[u8] = b"<|role_end|>";

const DSML_CALLS_OPEN: &[u8] = b"<\xef\xbd\x9cDSML\xef\xbd\x9c calls>\n";
const DSML_CALLS_END: &[u8] = b"</\xef\xbd\x9cDSML\xef\xbd\x9c calls>";
const DSML_INVOKE_OPEN: &[u8] = b"<\xef\xbd\x9cDSML\xef\xbd\x9c invoke name=\"";
const DSML_INVOKE_END: &[u8] = b"</\xef\xbd\x9cDSML\xef\xbd\x9c invoke>";
const DSML_PARAM_OPEN: &[u8] = b"<\xef\xbd\x9cDSML\xef\xbd\x9c parameter name=\"";
const DSML_PARAM_END: &[u8] = b"</\xef\xbd\x9cDSML\xef\xbd\x9c parameter>";
const DSML_ATTR_STR_TRUE: &[u8] = b" string=\"true\">";
const DSML_ATTR_STR_FALSE: &[u8] = b" string=\"false\">";
const ERNIE_INVOKE_OPEN: &[u8] = b"<invoke name=\"";
const ERNIE_INVOKE_END: &[u8] = b"</invoke>";
const ERNIE_PARAM_OPEN: &[u8] = b"<parameter name=\"";
const ERNIE_PARAM_END: &[u8] = b"</parameter>";
const DSML_THINK_END: &[u8] = b"</think>";

/// Automaton state; equal states share one cached mask.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum GrammarState {
    Json { stack: Vec<Frame>, trailing: u8 },
    JsonThinkOpen { pos: u8, ws: u8 },
    Reasoning,
    Before { ws: u8 },
    QHead { pos: u8 },
    QName { buf: Vec<u8> },
    QNameNl { tool: u16 },
    QTag { tool: u16, seen: u64, buf: Vec<u8> },
    QKey { tool: u16, seen: u64, buf: Vec<u8> },
    QKeyNl { tool: u16, seen: u64, param: u16 },
    QStr { tool: u16, seen: u64, k: u8, utf8: u8 },
    QJson { tool: u16, seen: u64, stack: Vec<Frame> },
    QEnd { tool: u16, seen: u64, pos: u8 },
    QParamNl { tool: u16, seen: u64 },
    QFuncNl,
    AwaitClose,
    GName { buf: Vec<u8> },
    GKey { tool: u16, seen: u64, buf: Vec<u8> },
    GAwait { tool: u16, seen: u64, param: u16 },
    GStr { tool: u16, seen: u64, param: u16, utf8: u8 },
    GJson { tool: u16, seen: u64, stack: Vec<Frame> },
    GBetween { tool: u16, seen: u64 },
    DReason { pos: u8 },
    ErnieInvokeStart { ws: u8 },
    DCallsHead { pos: u8 },
    DInvokeHead { pos: u8 },
    DName { buf: Vec<u8> },
    DNameClose { tool: u16 },
    DNameNl { tool: u16 },
    DTag { tool: u16, seen: u64, buf: Vec<u8>, allow_nl: bool },
    DKey { tool: u16, seen: u64, buf: Vec<u8> },
    DAttr { tool: u16, seen: u64, param: u16, pos: u8 },
    DStr { tool: u16, seen: u64, k: u8, utf8: u8 },
    DEnum { tool: u16, seen: u64, node: u32, first: usize, last: usize, offset: usize },
    DJson { tool: u16, seen: u64, stack: Vec<Frame> },
    DEnd { tool: u16, seen: u64, pos: u8 },
    DParamNl { tool: u16, seen: u64 },
    DInvokeNl,
    DAfterInvoke { buf: Vec<u8> },
    BReason { buf: Vec<u8> },
    BHead { pos: u8 },
    BName { buf: Vec<u8> },
    BTag { tool: u16, seen: u64, buf: Vec<u8>, ws: u8 },
    BKey { tool: u16, seen: u64, buf: Vec<u8> },
    BKeyClose { tool: u16, seen: u64, param: u16, pos: u8 },
    BAwait { tool: u16, seen: u64, param: u16, pos: u8, nl: bool },
    BStr { tool: u16, seen: u64, k: u8, utf8: u8 },
    BJson { tool: u16, seen: u64, stack: Vec<Frame> },
    BEnd { tool: u16, seen: u64, pos: u8 },
    BAfterLt,
    BAfterEnd { pos: u8 },
    After { ws: u8 },
    Inkling2Start,
    Inkling2Header { name: Vec<u8>, allow_reasoning: bool },
    Inkling2Reasoning,
    Inkling2CallHead { tool: u16, pos: usize },
    Inkling2CallJson { stack: Vec<Frame>, trailing: u8 },
    Inkling2CallEnd,
    Inkling2After,
    M5JsonStart,
    M5BeforeCall { ws: u8 },
    M5Name { buf: Vec<u8> },
    M5Json { stack: Vec<Frame>, trailing: u8 },
    Dead,
}

/// Compiled grammar shared by every lane that uses the same spec and vocabulary.
pub struct Grammar {
    schemas: Schemas,
    root: u32,
    tool_mode: Option<(Dialect, Vec<WireTool>, bool)>,
    starts_in_reasoning: bool,
    reasoning_kind: Option<DialectKind>,
    json_reasoning: JsonReasoning,
    json_think_close: Option<u32>,
    mistral5_json: Option<(u32, u32)>,
    inkling2: Option<Dialect>,
    vocab: Arc<Vocabulary>,
    stop: Vec<u32>,
    cache: Mutex<HashMap<GrammarState, Arc<TokenMask>>>,
}

impl fmt::Debug for Grammar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Grammar").field("root", &self.root).field("vocab", &self.vocab).finish()
    }
}

impl Grammar {
    /// Compile `spec`. `stop` are the IDs that end generation (EOS); for tool calls the
    /// dialect provides the control IDs.
    pub fn compile(
        spec: &GrammarSpec,
        dialect: Option<&Dialect>,
        vocab: Arc<Vocabulary>,
        stop: &[u32],
    ) -> Result<Self, GrammarError> {
        Self::compile_with_reasoning(spec, dialect, vocab, stop, JsonReasoning::None)
    }

    fn empty(dialect: Option<&Dialect>, vocab: Arc<Vocabulary>, stop: &[u32]) -> Result<Self, GrammarError> {
        if stop.is_empty() {
            return Err(error("a grammar needs a stop token"));
        }
        Ok(Self {
            schemas: Schemas::new(),
            root: ANY_OBJECT,
            tool_mode: None,
            starts_in_reasoning: false,
            reasoning_kind: dialect.map(|dialect| dialect.kind),
            json_reasoning: JsonReasoning::None,
            json_think_close: None,
            mistral5_json: None,
            inkling2: dialect.filter(|dialect| dialect.kind == DialectKind::Inkling2).cloned(),
            vocab,
            stop: stop.to_vec(),
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Compile a JSON schema while resolving `$defs` and `definitions` against `root`.
    pub fn compile_schema_with_root(
        root: &Value,
        schema: &Value,
        strict: bool,
        vocab: Arc<Vocabulary>,
        stop: &[u32],
    ) -> Result<Self, GrammarError> {
        let mut schemas = Schemas::new();
        let mut grammar = Self::empty(None, vocab, stop)?;
        grammar.root = schemas.compile_with_root(root, schema, strict, 0)?;
        grammar.schemas = schemas;
        Ok(grammar)
    }

    /// Compile a JSON response whose prompt may already be inside a reasoning block.
    pub fn compile_with_reasoning(
        spec: &GrammarSpec,
        dialect: Option<&Dialect>,
        vocab: Arc<Vocabulary>,
        stop: &[u32],
        json_reasoning: JsonReasoning,
    ) -> Result<Self, GrammarError> {
        let mut schemas = Schemas::new();
        let mut grammar = Self::empty(dialect, vocab, stop)?;
        match spec {
            GrammarSpec::Json { schema, strict } => {
                grammar.json_reasoning = json_reasoning;
                if let Some(d) = dialect.filter(|d| d.kind == DialectKind::Mistral5) {
                    grammar.mistral5_json = Some((d.ids.think_open, d.ids.think_close));
                    grammar.json_think_close =
                        Some(d.ids.think_close).filter(|&id| id != u32::MAX);
                } else {
                    grammar.json_think_close = match json_reasoning {
                        JsonReasoning::ThinkTags { close, .. } => close,
                        JsonReasoning::DialectPrefix => dialect.map(|dialect| dialect.ids.think_close),
                        JsonReasoning::None => None,
                    }.filter(|id| *id != u32::MAX);
                    if matches!(json_reasoning, JsonReasoning::DialectPrefix) {
                        grammar.starts_in_reasoning = true;
                    }
                }
                grammar.root = match schema {
                    Some(schema) => schemas.compile(schema, *strict, 0)?,
                    None => ANY_OBJECT,
                };
            }
            GrammarSpec::ToolCalls { tools, parallel, starts_in_reasoning } => {
                let dialect = dialect.ok_or_else(|| error("tool grammars need a dialect"))?.clone();
                if tools.is_empty() {
                    return Err(error("strict tool calling needs at least one tool"));
                }
                if tools.len() > u16::MAX as usize {
                    return Err(error("too many tools"));
                }
                let mut wire = Vec::new();
                for tool in tools {
                    let root = tool.canonical.get("parameters").unwrap_or(&Value::Null);
                    let parameters = resolve_schema_alias(root, root)?;
                    let empty = serde_json::Map::new();
                    let props = parameters.get("properties").and_then(Value::as_object).unwrap_or(&empty);
                    if props.len() > MAX_TOOL_ARGS {
                        return Err(error(format!("tool {} has too many parameters", tool.name)));
                    }
                    let required: Vec<&str> = parameters.get("required").and_then(Value::as_array)
                        .map(|names| names.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    let mut names: Vec<&String> = props.keys().collect();
                    names.sort();
                    let mut params = Vec::new();
                    let mut mask = 0u64;
                    let mut ctx = SchemaContext::new(root);
                    for (i, name) in names.iter().enumerate() {
                        let node = schemas.compile_at(&props[name.as_str()], true, 1, &mut ctx)?;
                        if matches!(dialect.kind, DialectKind::DeepSeek41 | DialectKind::Ernie55)
                            && let Node::Str { enums: Some(enums), dsml } = &mut schemas.nodes[node as usize]
                        {
                            let end = if dialect.kind == DialectKind::Ernie55 { ERNIE_PARAM_END } else { DSML_PARAM_END };
                            for escaped in enums {
                                let mut quoted = vec![b'"'];
                                quoted.extend(escaped.iter());
                                quoted.push(b'"');
                                let value = serde_json::from_slice::<String>(&quoted).expect("serialized string");
                                let mut bytes = value.into_bytes();
                                if !bytes.windows(end.len()).any(|part| part == end) {
                                    bytes.extend_from_slice(end);
                                    dsml.push(bytes);
                                }
                            }
                            if dsml.is_empty() {
                                return Err(error(format!("parameter {name} has no representable string values")));
                            }
                            dsml.sort_unstable();
                        }
                        if required.contains(&name.as_str()) {
                            mask |= 1 << i;
                        }
                        params.push((name.as_bytes().to_vec(), node, schemas.is_string(node)));
                    }
                    let inkling2 = (dialect.kind == DialectKind::Inkling2).then(|| {
                        let props = names.iter().zip(&params)
                            .map(|(name, (_, node, _))| (json_body(name), *node)).collect();
                        let node = schemas.push(Node::Object { props, required: mask, additional: None });
                        (inkling2_call_head(&tool.name).into_bytes(), node)
                    });
                    let mistral5_obj = (dialect.kind == DialectKind::Mistral5).then(|| {
                        let props = names.iter().zip(&params)
                            .map(|(name, (_, node, _))| (json_body(name), *node)).collect();
                        schemas.push(Node::Object { props, required: mask, additional: None })
                    });
                    wire.push(WireTool { name: tool.name.as_bytes().to_vec(), params, required: mask, inkling2, mistral5_obj });
                }
                grammar.tool_mode = Some((dialect, wire, *parallel));
                grammar.starts_in_reasoning = *starts_in_reasoning;
            }
        }
        grammar.schemas = schemas;
        Ok(grammar)
    }

    pub fn vocab(&self) -> &Arc<Vocabulary> {
        &self.vocab
    }

    pub fn start(&self) -> GrammarState {
        if self.inkling2.is_some() {
            return GrammarState::Inkling2Start;
        }
        match self.json_reasoning {
            JsonReasoning::ThinkTags { starts_in_reasoning: true, .. } => return GrammarState::DReason { pos: 0 },
            JsonReasoning::ThinkTags { starts_in_reasoning: false, .. } => return GrammarState::JsonThinkOpen { pos: 0, ws: 0 },
            _ => {}
        }
        if self.mistral5_json.is_some() {
            return GrammarState::M5JsonStart;
        }
        if !self.starts_in_reasoning {
            return self.after_reasoning();
        }
        match self.reasoning_kind {
            Some(DialectKind::DeepSeek41) => GrammarState::DReason { pos: 0 },
            Some(DialectKind::Bailing) => GrammarState::BReason { buf: Vec::new() },
            _ => GrammarState::Reasoning,
        }
    }

    fn after_reasoning(&self) -> GrammarState {
        if self.tool_mode.is_some() {
            GrammarState::Before { ws: 0 }
        } else {
            GrammarState::Json { stack: vec![Frame::Value { node: self.root, ws: 0 }], trailing: 0 }
        }
    }

    pub fn accepting(&self, state: &GrammarState) -> bool {
        match state {
            GrammarState::Json { stack, .. } | GrammarState::M5Json { stack, .. } => {
                self.schemas.can_end(stack)
            }
            GrammarState::After { .. } | GrammarState::Inkling2After => true,
            _ => false,
        }
    }

    fn tools(&self) -> &[WireTool] {
        &self.tool_mode.as_ref().expect("tool grammar").1
    }

    fn dialect(&self) -> &Dialect {
        &self.tool_mode.as_ref().expect("tool grammar").0
    }

    fn open_call(&self) -> GrammarState {
        match self.dialect().kind {
            DialectKind::Glm53 => GrammarState::GName { buf: Vec::new() },
            DialectKind::Bailing => GrammarState::BName { buf: Vec::new() },
            DialectKind::DeepSeek41 => GrammarState::DCallsHead { pos: 0 },
            DialectKind::Ernie55 => GrammarState::ErnieInvokeStart { ws: 0 },
            DialectKind::Inkling2 => unreachable!("Inkling 2 tool name precedes its content token"),
            DialectKind::Mistral5 => GrammarState::M5Name { buf: Vec::new() },
            DialectKind::Qwen4 | DialectKind::Qwen38 => GrammarState::QHead { pos: 0 },
        }
    }

    fn bailing_value_state(&self, tool: u16, seen: u64, param: u16) -> GrammarState {
        let (_, node, string) = self.tools()[tool as usize].params[param as usize];
        let seen = seen | 1 << param;
        if string {
            GrammarState::BStr { tool, seen, k: 0, utf8: 0 }
        } else {
            GrammarState::BJson { tool, seen, stack: vec![Frame::Value { node, ws: 0 }] }
        }
    }

    fn dsml_value_state(&self, tool: u16, seen: u64, param: u16) -> GrammarState {
        let (_, node, string) = self.tools()[tool as usize].params[param as usize];
        let seen = seen | 1 << param;
        match &self.schemas.nodes[node as usize] {
            Node::Str { dsml, .. } if !dsml.is_empty() => {
                GrammarState::DEnum { tool, seen, node, first: 0, last: dsml.len(), offset: 0 }
            }
            _ if string => GrammarState::DStr { tool, seen, k: 0, utf8: 0 },
            _ => GrammarState::DJson { tool, seen, stack: vec![Frame::Value { node, ws: 0 }] },
        }
    }

    fn value_state(&self, tool: u16, seen: u64, param: u16, glm: bool) -> GrammarState {
        let (_, node, string) = self.tools()[tool as usize].params[param as usize];
        let seen = seen | 1 << param;
        match (glm, string) {
            (false, true) => GrammarState::QStr { tool, seen, k: 0, utf8: 0 },
            (false, false) => GrammarState::QJson { tool, seen, stack: vec![Frame::Value { node, ws: 0 }] },
            (true, true) => GrammarState::GStr { tool, seen, param, utf8: 0 },
            (true, false) => GrammarState::GJson { tool, seen, stack: vec![Frame::Value { node, ws: 0 }] },
        }
    }

    /// Transition on a control-token or stop ID.
    pub fn step_special(&self, state: &GrammarState, id: u32) -> Option<GrammarState> {
        if let Some(dialect) = &self.inkling2 {
            return self.inkling2_special(state, id, dialect);
        }
        let is_stop = self.stop.contains(&id);
        let Some((dialect, tools, parallel)) = &self.tool_mode else {
            return match state {
                GrammarState::M5JsonStart
                    if matches!(self.mistral5_json, Some((open, _)) if open != u32::MAX && id == open) =>
                {
                    Some(GrammarState::Reasoning)
                }
                GrammarState::Json { stack, .. } if is_stop && self.schemas.can_end(stack) => Some(GrammarState::Dead),
                GrammarState::Reasoning | GrammarState::DReason { .. } | GrammarState::BReason { .. }
                    if Some(id) == self.json_think_close =>
                {
                    Some(self.after_reasoning())
                }
                GrammarState::JsonThinkOpen { pos: 0, .. }
                    if matches!(self.json_reasoning, JsonReasoning::ThinkTags { open: Some(open), .. } if id == open) =>
                {
                    Some(GrammarState::DReason { pos: 0 })
                }
                _ => None,
            };
        };
        let ids = &dialect.ids;
        let unseen = |tool: u16, seen: u64| {
            tools[tool as usize].params.iter().enumerate().any(|(i, _)| seen >> i & 1 == 0)
        };
        let satisfied = |tool: u16, seen: u64| tools[tool as usize].required & !seen == 0;
        match state {
            GrammarState::Reasoning | GrammarState::DReason { .. } | GrammarState::BReason { .. }
                if id != u32::MAX && id == ids.think_close =>
            {
                if dialect.kind == DialectKind::Mistral5 {
                    Some(GrammarState::M5BeforeCall { ws: 0 })
                } else {
                    Some(GrammarState::Before { ws: 0 })
                }
            }
            GrammarState::Before { ws: 0 }
                if dialect.kind == DialectKind::Mistral5
                    && id != u32::MAX
                    && id == ids.think_open =>
            {
                Some(GrammarState::Reasoning)
            }
            GrammarState::M5BeforeCall { .. }
                if dialect.kind == DialectKind::Mistral5
                    && id != u32::MAX
                    && id == ids.tool_open =>
            {
                Some(GrammarState::M5Name { buf: Vec::new() })
            }
            GrammarState::M5Name { buf }
                if dialect.kind == DialectKind::Mistral5
                    && id == dialect.mistral5_ids().tool_args =>
            {
                let tool = tools.iter().position(|t| t.name == *buf)?;
                let node = tools[tool].mistral5_obj?;
                Some(GrammarState::M5Json {
                    stack: vec![Frame::Value { node, ws: 0 }],
                    trailing: 0,
                })
            }
            GrammarState::M5Json { stack, .. }
                if dialect.kind == DialectKind::Mistral5 && self.schemas.can_end(stack) =>
            {
                if is_stop {
                    Some(GrammarState::Dead)
                } else if id == ids.tool_open && *parallel {
                    Some(GrammarState::M5Name { buf: Vec::new() })
                } else {
                    None
                }
            }
            GrammarState::BReason { .. }
                if dialect.kind == DialectKind::Bailing
                    && id != u32::MAX
                    && id == ids.tool_open =>
            {
                Some(self.open_call())
            }
            GrammarState::Before { .. }
                if dialect.kind != DialectKind::DeepSeek41
                    && id != u32::MAX
                    && id == ids.tool_open =>
            {
                Some(self.open_call())
            }
            GrammarState::After { .. }
                if !matches!(dialect.kind, DialectKind::DeepSeek41 | DialectKind::Ernie55)
                    && id != u32::MAX
                    && id == ids.tool_open
                    && *parallel =>
            {
                Some(self.open_call())
            }
            GrammarState::After { .. } if is_stop => Some(GrammarState::Dead),
            GrammarState::DInvokeNl | GrammarState::DAfterInvoke { .. }
                if dialect.kind == DialectKind::Ernie55 && id == ids.tool_close
                    && !matches!(state, GrammarState::DAfterInvoke { buf } if !buf.is_empty()) =>
            {
                Some(GrammarState::After { ws: 0 })
            }
            GrammarState::AwaitClose if id == ids.tool_close => Some(GrammarState::After { ws: 0 }),
            GrammarState::GName { buf } => {
                let tool = tools.iter().position(|t| t.name == *buf)? as u16;
                if Some(id) == ids.arg_key_open && unseen(tool, 0) {
                    Some(GrammarState::GKey { tool, seen: 0, buf: Vec::new() })
                } else if id == ids.tool_close && satisfied(tool, 0) {
                    Some(GrammarState::After { ws: 0 })
                } else {
                    None
                }
            }
            GrammarState::GKey { tool, seen, buf } if Some(id) == ids.arg_key_close => {
                let param = tools[*tool as usize].params.iter().enumerate()
                    .position(|(i, (name, _, _))| name == buf && seen >> i & 1 == 0)? as u16;
                Some(GrammarState::GAwait { tool: *tool, seen: *seen, param })
            }
            GrammarState::GAwait { tool, seen, param } if Some(id) == ids.arg_value_open => {
                Some(self.value_state(*tool, *seen, *param, true))
            }
            GrammarState::GStr { tool, seen, utf8: 0, .. } if Some(id) == ids.arg_value_close => {
                Some(GrammarState::GBetween { tool: *tool, seen: *seen })
            }
            GrammarState::GJson { tool, seen, stack } if Some(id) == ids.arg_value_close && self.schemas.can_end(stack) => {
                Some(GrammarState::GBetween { tool: *tool, seen: *seen })
            }
            GrammarState::GBetween { tool, seen } => {
                if Some(id) == ids.arg_key_open && unseen(*tool, *seen) {
                    Some(GrammarState::GKey { tool: *tool, seen: *seen, buf: Vec::new() })
                } else if id == ids.tool_close && satisfied(*tool, *seen) {
                    Some(GrammarState::After { ws: 0 })
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn inkling2_special(&self, state: &GrammarState, id: u32, dialect: &Dialect) -> Option<GrammarState> {
        use GrammarState as S;

        let ids = &dialect.ids;
        let extra = dialect.inkling2_ids();
        let header = |allow_reasoning| S::Inkling2Header { name: Vec::new(), allow_reasoning };
        match state {
            S::Inkling2Start if Some(id) == ids.role_assistant => Some(header(true)),
            S::Inkling2Header { name, allow_reasoning: true } if name.is_empty() && id == ids.think_open => {
                Some(S::Inkling2Reasoning)
            }
            S::Inkling2Reasoning if id == ids.think_close => Some(S::Inkling2Start),
            S::Inkling2Header { name, .. } if name.is_empty() && id == extra.text && self.tool_mode.is_none() => {
                Some(self.after_reasoning())
            }
            S::Inkling2Header { name, .. } if id == ids.tool_open => {
                let (_, tools, _) = self.tool_mode.as_ref()?;
                let tool = tools.iter().position(|tool| tool.name == *name)? as u16;
                Some(S::Inkling2CallHead { tool, pos: 0 })
            }
            S::Json { stack, .. }
                if id == ids.think_close && self.schemas.can_end(stack) => Some(S::Inkling2After),
            S::Inkling2CallEnd if id == ids.tool_close => Some(S::Inkling2After),
            S::Inkling2After if self.stop.contains(&id) || id == extra.eos => Some(S::Dead),
            S::Inkling2After if Some(id) == ids.role_assistant
                && self.tool_mode.as_ref().is_some_and(|(_, _, parallel)| *parallel) => Some(header(false)),
            _ => None,
        }
    }

    /// Transition on one byte of an ordinary token.
    pub fn step_byte(&self, state: &GrammarState, b: u8) -> Option<GrammarState> {
        use GrammarState as S;
        let ernie = self.tool_mode.as_ref().is_some_and(|(dialect, _, _)| dialect.kind == DialectKind::Ernie55);
        let (invoke_open, invoke_end, param_open, param_end) = if ernie {
            (ERNIE_INVOKE_OPEN, ERNIE_INVOKE_END, ERNIE_PARAM_OPEN, ERNIE_PARAM_END)
        } else {
            (DSML_INVOKE_OPEN, DSML_INVOKE_END, DSML_PARAM_OPEN, DSML_PARAM_END)
        };
        match state {
            S::Dead | S::Inkling2Start | S::Inkling2CallEnd | S::Inkling2After => None,
            S::JsonThinkOpen { pos, ws: count } => {
                let open = crate::stream_parser::THINK_OPEN.as_bytes();
                if open[*pos as usize] == b {
                    if *pos as usize + 1 == open.len() {
                        Some(S::DReason { pos: 0 })
                    } else {
                        Some(S::JsonThinkOpen { pos: pos + 1, ws: *count })
                    }
                } else if *pos == 0 && ws(b) {
                    (*count < MAX_WS).then(|| S::JsonThinkOpen { pos: 0, ws: count + 1 })
                } else if *pos == 0 {
                    self.step_byte(&self.after_reasoning(), b)
                } else {
                    None
                }
            }
            S::Json { stack, trailing } => {
                let mut stack = stack.clone();
                if stack.is_empty() {
                    return (ws(b) && *trailing < MAX_WS).then(|| S::Json { stack, trailing: trailing + 1 });
                }
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok => Some(S::Json { stack, trailing: 0 }),
                    Fed::Replay => (ws(b) && *trailing < MAX_WS).then(|| S::Json { stack, trailing: 1 }),
                    Fed::Reject => None,
                }
            }
            S::Inkling2Header { name, allow_reasoning } => {
                let (_, tools, _) = self.tool_mode.as_ref()?;
                let mut name = name.clone();
                name.push(b);
                tools.iter().any(|tool| tool.name.starts_with(&name))
                    .then_some(S::Inkling2Header { name, allow_reasoning: *allow_reasoning })
            }
            S::Inkling2Reasoning => Some(S::Inkling2Reasoning),
            S::Inkling2CallHead { tool, pos } => {
                let (head, node) = self.tools()[*tool as usize].inkling2.as_ref().expect("Inkling 2 tool");
                if head[*pos] != b {
                    return None;
                }
                if *pos + 1 == head.len() {
                    Some(S::Inkling2CallJson { stack: vec![Frame::Value { node: *node, ws: 0 }], trailing: 0 })
                } else {
                    Some(S::Inkling2CallHead { tool: *tool, pos: pos + 1 })
                }
            }
            S::Inkling2CallJson { stack, trailing } => {
                let mut stack = stack.clone();
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok => Some(S::Inkling2CallJson { stack, trailing: 0 }),
                    Fed::Replay if b == b'}' => Some(S::Inkling2CallEnd),
                    Fed::Replay if ws(b) && *trailing < MAX_WS => {
                        Some(S::Inkling2CallJson { stack, trailing: trailing + 1 })
                    }
                    _ => None,
                }
            }
            S::Reasoning => Some(S::Reasoning),
            S::DReason { pos } => {
                let pos = *pos as usize;
                if DSML_THINK_END[pos] == b {
                    if pos + 1 == DSML_THINK_END.len() {
                        Some(self.after_reasoning())
                    } else {
                        Some(S::DReason { pos: pos as u8 + 1 })
                    }
                } else {
                    Some(S::DReason { pos: u8::from(b == b'<') })
                }
            }
            S::Before { ws: count } => {
                if ws(b) && *count < MAX_WS {
                    return Some(S::Before { ws: count + 1 });
                }
                if self.tool_mode.as_ref().is_some_and(|(d, _, _)| d.kind == DialectKind::DeepSeek41)
                    && b == DSML_CALLS_OPEN[0]
                {
                    return Some(S::DCallsHead { pos: 1 });
                }
                if self.tool_mode.as_ref().is_some_and(|(d, _, _)| d.kind == DialectKind::Bailing)
                    && b == BAILING_TOOL_OPEN[0]
                {
                    return Some(S::BHead { pos: 1 });
                }
                None
            }
            S::After { ws: count } => {
                if ws(b) && *count < MAX_WS {
                    return Some(S::After { ws: count + 1 });
                }
                if self.tool_mode.as_ref().is_some_and(|(d, _, _)| d.kind == DialectKind::Bailing)
                    && b == b'<'
                {
                    return Some(S::BAfterLt);
                }
                None
            }
            S::QHead { pos } => {
                (QWEN_HEAD[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == QWEN_HEAD.len() { S::QName { buf: Vec::new() } } else { S::QHead { pos: pos + 1 } }
                })
            }
            S::QName { buf } => {
                let tools = self.tools();
                if b == b'>' {
                    let tool = tools.iter().position(|t| t.name == *buf)? as u16;
                    return Some(S::QNameNl { tool });
                }
                let mut next = buf.clone();
                next.push(b);
                tools.iter().any(|t| t.name.starts_with(&next)).then_some(S::QName { buf: next })
            }
            S::QNameNl { tool } => (b == b'\n').then(|| S::QTag { tool: *tool, seen: 0, buf: Vec::new() }),
            S::QTag { tool, seen, buf } => {
                let wire = &self.tools()[*tool as usize];
                let mut next = buf.clone();
                next.push(b);
                let can_param = wire.params.iter().enumerate().any(|(i, _)| seen >> i & 1 == 0);
                let can_end = wire.required & !seen == 0;
                if can_param && QWEN_PARAM.starts_with(&next) {
                    return Some(if next == QWEN_PARAM {
                        S::QKey { tool: *tool, seen: *seen, buf: Vec::new() }
                    } else {
                        S::QTag { tool: *tool, seen: *seen, buf: next }
                    });
                }
                if can_end && QWEN_FUNC_END.starts_with(&next) {
                    return Some(if next == QWEN_FUNC_END { S::QFuncNl } else { S::QTag { tool: *tool, seen: *seen, buf: next } });
                }
                None
            }
            S::QKey { tool, seen, buf } => {
                let wire = &self.tools()[*tool as usize];
                if b == b'>' {
                    let param = wire.params.iter().enumerate()
                        .position(|(i, (name, _, _))| name == buf && seen >> i & 1 == 0)? as u16;
                    return Some(S::QKeyNl { tool: *tool, seen: *seen, param });
                }
                let mut next = buf.clone();
                next.push(b);
                wire.params.iter().enumerate()
                    .any(|(i, (name, _, _))| seen >> i & 1 == 0 && name.starts_with(&next))
                    .then_some(S::QKey { tool: *tool, seen: *seen, buf: next })
            }
            S::QKeyNl { tool, seen, param } => (b == b'\n').then(|| self.value_state(*tool, *seen, *param, false)),
            S::QStr { tool, seen, k, utf8 } => {
                let k = *k as usize;
                if *utf8 == 0 && QWEN_VALUE_END[k] == b {
                    return Some(if k + 1 == QWEN_VALUE_END.len() {
                        S::QParamNl { tool: *tool, seen: *seen }
                    } else {
                        S::QStr { tool: *tool, seen: *seen, k: k as u8 + 1, utf8: 0 }
                    });
                }
                let utf8 = utf8_step(*utf8, b)?;
                Some(S::QStr { tool: *tool, seen: *seen, k: u8::from(b == b'\n'), utf8 })
            }
            S::QJson { tool, seen, stack } => {
                let mut stack = stack.clone();
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok if stack.is_empty() => Some(S::QEnd { tool: *tool, seen: *seen, pos: 0 }),
                    Fed::Ok => Some(S::QJson { tool: *tool, seen: *seen, stack }),
                    Fed::Replay => self.step_byte(&S::QEnd { tool: *tool, seen: *seen, pos: 0 }, b),
                    Fed::Reject => None,
                }
            }
            S::QEnd { tool, seen, pos } => {
                (QWEN_VALUE_END[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == QWEN_VALUE_END.len() {
                        S::QParamNl { tool: *tool, seen: *seen }
                    } else {
                        S::QEnd { tool: *tool, seen: *seen, pos: pos + 1 }
                    }
                })
            }
            S::QParamNl { tool, seen } => (b == b'\n').then(|| S::QTag { tool: *tool, seen: *seen, buf: Vec::new() }),
            S::QFuncNl => (b == b'\n').then_some(S::AwaitClose),
            S::AwaitClose => None,
            S::GName { buf } => {
                let mut next = buf.clone();
                next.push(b);
                self.tools().iter().any(|t| t.name.starts_with(&next)).then_some(S::GName { buf: next })
            }
            S::GKey { tool, seen, buf } => {
                let mut next = buf.clone();
                next.push(b);
                self.tools()[*tool as usize].params.iter().enumerate()
                    .any(|(i, (name, _, _))| seen >> i & 1 == 0 && name.starts_with(&next))
                    .then_some(S::GKey { tool: *tool, seen: *seen, buf: next })
            }
            S::GAwait { .. } | S::GBetween { .. } => None,
            S::GStr { tool, seen, param, utf8 } => {
                Some(S::GStr { tool: *tool, seen: *seen, param: *param, utf8: utf8_step(*utf8, b)? })
            }
            S::GJson { tool, seen, stack } => {
                let mut stack = stack.clone();
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok => Some(S::GJson { tool: *tool, seen: *seen, stack }),
                    Fed::Replay | Fed::Reject => None,
                }
            }
            S::ErnieInvokeStart { ws: count } => {
                if ws(b) && *count < MAX_WS {
                    Some(S::ErnieInvokeStart { ws: count + 1 })
                } else {
                    self.step_byte(&S::DInvokeHead { pos: 0 }, b)
                }
            }
            S::DCallsHead { pos } => {
                (DSML_CALLS_OPEN[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == DSML_CALLS_OPEN.len() {
                        S::DInvokeHead { pos: 0 }
                    } else {
                        S::DCallsHead { pos: pos + 1 }
                    }
                })
            }
            S::DInvokeHead { pos } => {
                (invoke_open[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == invoke_open.len() {
                        S::DName { buf: Vec::new() }
                    } else {
                        S::DInvokeHead { pos: pos + 1 }
                    }
                })
            }
            S::DName { buf } => {
                let tools = self.tools();
                if b == b'"' {
                    let tool = tools.iter().position(|t| t.name == *buf)? as u16;
                    return Some(S::DNameClose { tool });
                }
                let mut next = buf.clone();
                next.push(b);
                tools.iter().any(|t| t.name.starts_with(&next)).then_some(S::DName { buf: next })
            }
            S::DNameClose { tool } => (b == b'>').then(|| {
                if ernie { S::DTag { tool: *tool, seen: 0, buf: Vec::new(), allow_nl: true } }
                else { S::DNameNl { tool: *tool } }
            }),
            S::DNameNl { tool } => {
                (b == b'\n').then(|| S::DTag { tool: *tool, seen: 0, buf: Vec::new(), allow_nl: true })
            }
            S::DTag { tool, seen, buf, allow_nl } => {
                let wire = &self.tools()[*tool as usize];
                let can_param = wire.params.iter().enumerate().any(|(i, _)| seen >> i & 1 == 0);
                let can_end = wire.required & !seen == 0;
                if buf.is_empty() && *allow_nl && (ernie && ws(b) || can_end && b == b'\n') {
                    return Some(S::DTag { tool: *tool, seen: *seen, buf: Vec::new(), allow_nl: false });
                }
                let mut next = buf.clone();
                next.push(b);
                if can_param && param_open.starts_with(&next) {
                    return Some(if next == param_open {
                        S::DKey { tool: *tool, seen: *seen, buf: Vec::new() }
                    } else {
                        S::DTag { tool: *tool, seen: *seen, buf: next, allow_nl: false }
                    });
                }
                if can_end && invoke_end.starts_with(&next) {
                    return Some(if next == invoke_end {
                        S::DInvokeNl
                    } else {
                        S::DTag { tool: *tool, seen: *seen, buf: next, allow_nl: false }
                    });
                }
                None
            }
            S::DKey { tool, seen, buf } => {
                let wire = &self.tools()[*tool as usize];
                if b == b'"' {
                    let param = wire
                        .params
                        .iter()
                        .enumerate()
                        .position(|(i, (name, _, _))| name == buf && seen >> i & 1 == 0)?
                        as u16;
                    return Some(S::DAttr { tool: *tool, seen: *seen, param, pos: 0 });
                }
                let mut next = buf.clone();
                next.push(b);
                wire.params
                    .iter()
                    .enumerate()
                    .any(|(i, (name, _, _))| seen >> i & 1 == 0 && name.starts_with(&next))
                    .then_some(S::DKey { tool: *tool, seen: *seen, buf: next })
            }
            S::DAttr { tool, seen, param, pos } => {
                let (_, _, is_string) = self.tools()[*tool as usize].params[*param as usize];
                let expected = if ernie { b">" } else if is_string { DSML_ATTR_STR_TRUE } else { DSML_ATTR_STR_FALSE };
                (expected[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == expected.len() {
                        self.dsml_value_state(*tool, *seen, *param)
                    } else {
                        S::DAttr { tool: *tool, seen: *seen, param: *param, pos: pos + 1 }
                    }
                })
            }
            S::DStr { tool, seen, k, utf8 } => {
                let k = *k as usize;
                if *utf8 == 0 && param_end[k] == b {
                    return Some(if k + 1 == param_end.len() {
                        S::DParamNl { tool: *tool, seen: *seen }
                    } else {
                        S::DStr { tool: *tool, seen: *seen, k: k as u8 + 1, utf8: 0 }
                    });
                }
                let utf8 = utf8_step(*utf8, b)?;
                Some(S::DStr {
                    tool: *tool,
                    seen: *seen,
                    k: u8::from(utf8 == 0 && b == b'<'),
                    utf8,
                })
            }
            S::DEnum { tool, seen, node, first, last, offset } => {
                let Node::Str { dsml, .. } = &self.schemas.nodes[*node as usize] else { unreachable!() };
                let candidates = &dsml[*first..*last];
                let start = candidates.partition_point(|value| value[*offset] < b);
                let count = candidates[start..].partition_point(|value| value[*offset] == b);
                if count == 0 {
                    return None;
                }
                let offset = offset + 1;
                if offset == candidates[start].len() {
                    Some(S::DParamNl { tool: *tool, seen: *seen })
                } else {
                    let first = first + start;
                    Some(S::DEnum { tool: *tool, seen: *seen, node: *node, first, last: first + count, offset })
                }
            }
            S::DJson { tool, seen, stack } => {
                let mut stack = stack.clone();
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok if stack.is_empty() => Some(S::DEnd { tool: *tool, seen: *seen, pos: 0 }),
                    Fed::Ok => Some(S::DJson { tool: *tool, seen: *seen, stack }),
                    Fed::Replay => self.step_byte(&S::DEnd { tool: *tool, seen: *seen, pos: 0 }, b),
                    Fed::Reject => None,
                }
            }
            S::DEnd { tool, seen, pos } => {
                (param_end[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == param_end.len() {
                        S::DParamNl { tool: *tool, seen: *seen }
                    } else {
                        S::DEnd { tool: *tool, seen: *seen, pos: pos + 1 }
                    }
                })
            }
            S::DParamNl { tool, seen } => {
                let next = S::DTag { tool: *tool, seen: *seen, buf: Vec::new(), allow_nl: ernie };
                if ernie { self.step_byte(&next, b) } else { (b == b'\n').then_some(next) }
            }
            S::DInvokeNl => {
                let next = S::DAfterInvoke { buf: Vec::new() };
                if ernie { self.step_byte(&next, b) } else { (b == b'\n').then_some(next) }
            }
            S::DAfterInvoke { buf } => {
                let parallel = self.tool_mode.as_ref().is_some_and(|(_, _, p)| *p);
                if ernie && buf.is_empty() && ws(b) {
                    return Some(S::DAfterInvoke { buf: Vec::new() });
                }
                let mut next = buf.clone();
                next.push(b);
                if parallel && invoke_open.starts_with(&next) {
                    return Some(if next == invoke_open {
                        S::DName { buf: Vec::new() }
                    } else {
                        S::DAfterInvoke { buf: next }
                    });
                }
                if !ernie && DSML_CALLS_END.starts_with(&next) {
                    return Some(if next == DSML_CALLS_END {
                        S::After { ws: 0 }
                    } else {
                        S::DAfterInvoke { buf: next }
                    });
                }
                None
            }
            S::BReason { buf } => {
                let mut next = buf.clone();
                next.push(b);
                if next == BAILING_THINK_END {
                    return Some(self.after_reasoning());
                }
                if self.tool_mode.is_some() && next == BAILING_TOOL_OPEN {
                    return Some(S::BName { buf: Vec::new() });
                }
                if BAILING_THINK_END.starts_with(&next) || BAILING_TOOL_OPEN.starts_with(&next) {
                    return Some(S::BReason { buf: next });
                }
                let mut trimmed = Vec::new();
                for start in 1..next.len() {
                    let tail = &next[start..];
                    if BAILING_THINK_END.starts_with(tail) || BAILING_TOOL_OPEN.starts_with(tail) {
                        trimmed = tail.to_vec();
                        break;
                    }
                }
                Some(S::BReason { buf: trimmed })
            }
            S::BHead { pos } => {
                (BAILING_TOOL_OPEN[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == BAILING_TOOL_OPEN.len() {
                        S::BName { buf: Vec::new() }
                    } else {
                        S::BHead { pos: pos + 1 }
                    }
                })
            }
            S::BName { buf } => {
                let tools = self.tools();
                if b == b'\n' {
                    let tool = tools.iter().position(|t| t.name == *buf)? as u16;
                    return Some(S::BTag { tool, seen: 0, buf: Vec::new(), ws: 0 });
                }
                if b == b'<' {
                    let tool = tools.iter().position(|t| t.name == *buf)? as u16;
                    return Some(S::BTag { tool, seen: 0, buf: vec![b'<'], ws: 0 });
                }
                let mut next = buf.clone();
                next.push(b);
                tools.iter().any(|t| t.name.starts_with(&next)).then_some(S::BName { buf: next })
            }
            S::BTag { tool, seen, buf, ws: count } => {
                let wire = &self.tools()[*tool as usize];
                let can_param = wire.params.iter().enumerate().any(|(i, _)| seen >> i & 1 == 0);
                let can_end = wire.required & !seen == 0;
                if buf.is_empty() && ws(b) && *count < MAX_WS {
                    return Some(S::BTag { tool: *tool, seen: *seen, buf: Vec::new(), ws: count + 1 });
                }
                let mut next = buf.clone();
                next.push(b);
                if can_param && BAILING_KEY_OPEN.starts_with(&next) {
                    return Some(if next == BAILING_KEY_OPEN {
                        S::BKey { tool: *tool, seen: *seen, buf: Vec::new() }
                    } else {
                        S::BTag { tool: *tool, seen: *seen, buf: next, ws: 0 }
                    });
                }
                if can_end && BAILING_TOOL_END.starts_with(&next) {
                    return Some(if next == BAILING_TOOL_END {
                        S::After { ws: 0 }
                    } else {
                        S::BTag { tool: *tool, seen: *seen, buf: next, ws: 0 }
                    });
                }
                None
            }
            S::BKey { tool, seen, buf } => {
                let wire = &self.tools()[*tool as usize];
                if b == b'<' {
                    let param = wire
                        .params
                        .iter()
                        .enumerate()
                        .position(|(i, (name, _, _))| name == buf && seen >> i & 1 == 0)?
                        as u16;
                    return Some(S::BKeyClose { tool: *tool, seen: *seen, param, pos: 1 });
                }
                let mut next = buf.clone();
                next.push(b);
                wire.params
                    .iter()
                    .enumerate()
                    .any(|(i, (name, _, _))| seen >> i & 1 == 0 && name.starts_with(&next))
                    .then_some(S::BKey { tool: *tool, seen: *seen, buf: next })
            }
            S::BKeyClose { tool, seen, param, pos } => {
                (BAILING_KEY_END[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == BAILING_KEY_END.len() {
                        S::BAwait { tool: *tool, seen: *seen, param: *param, pos: 0, nl: true }
                    } else {
                        S::BKeyClose { tool: *tool, seen: *seen, param: *param, pos: pos + 1 }
                    }
                })
            }
            S::BAwait { tool, seen, param, pos, nl } => {
                if *pos == 0 && *nl && ws(b) {
                    return Some(S::BAwait { tool: *tool, seen: *seen, param: *param, pos: 0, nl: false });
                }
                (BAILING_VAL_OPEN[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == BAILING_VAL_OPEN.len() {
                        self.bailing_value_state(*tool, *seen, *param)
                    } else {
                        S::BAwait { tool: *tool, seen: *seen, param: *param, pos: pos + 1, nl: false }
                    }
                })
            }
            S::BStr { tool, seen, k, utf8 } => {
                let k = *k as usize;
                if *utf8 == 0 && BAILING_VAL_END[k] == b {
                    return Some(if k + 1 == BAILING_VAL_END.len() {
                        S::BTag { tool: *tool, seen: *seen, buf: Vec::new(), ws: 0 }
                    } else {
                        S::BStr { tool: *tool, seen: *seen, k: k as u8 + 1, utf8: 0 }
                    });
                }
                let utf8 = utf8_step(*utf8, b)?;
                Some(S::BStr {
                    tool: *tool,
                    seen: *seen,
                    k: u8::from(utf8 == 0 && b == b'<'),
                    utf8,
                })
            }
            S::BJson { tool, seen, stack } => {
                let mut stack = stack.clone();
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok if stack.is_empty() => Some(S::BEnd { tool: *tool, seen: *seen, pos: 0 }),
                    Fed::Ok => Some(S::BJson { tool: *tool, seen: *seen, stack }),
                    Fed::Replay => self.step_byte(&S::BEnd { tool: *tool, seen: *seen, pos: 0 }, b),
                    Fed::Reject => None,
                }
            }
            S::BEnd { tool, seen, pos } => {
                (BAILING_VAL_END[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == BAILING_VAL_END.len() {
                        S::BTag { tool: *tool, seen: *seen, buf: Vec::new(), ws: 0 }
                    } else {
                        S::BEnd { tool: *tool, seen: *seen, pos: pos + 1 }
                    }
                })
            }
            S::BAfterLt => {
                let parallel = self.tool_mode.as_ref().is_some_and(|(_, _, p)| *p);
                if parallel && b == b't' {
                    Some(S::BHead { pos: 2 })
                } else if b == b'|' {
                    Some(S::BAfterEnd { pos: 2 })
                } else {
                    None
                }
            }
            S::BAfterEnd { pos } => {
                (BAILING_ROLE_END[*pos as usize] == b).then(|| {
                    if *pos as usize + 1 == BAILING_ROLE_END.len() {
                        S::Dead
                    } else {
                        S::BAfterEnd { pos: pos + 1 }
                    }
                })
            }
            S::M5JsonStart => self.step_byte(&self.after_reasoning(), b),
            S::M5BeforeCall { ws: count } => {
                (ws(b) && *count < MAX_WS).then(|| S::M5BeforeCall { ws: count + 1 })
            }
            S::M5Name { buf } => {
                let mut next = buf.clone();
                next.push(b);
                self.tools()
                    .iter()
                    .any(|t| t.name.starts_with(&next))
                    .then_some(S::M5Name { buf: next })
            }
            S::M5Json { stack, trailing } => {
                let mut stack = stack.clone();
                if stack.is_empty() {
                    return (ws(b) && *trailing < MAX_WS).then(|| S::M5Json { stack, trailing: trailing + 1 });
                }
                match self.schemas.feed(&mut stack, b) {
                    Fed::Ok => Some(S::M5Json { stack, trailing: 0 }),
                    Fed::Replay => (ws(b) && *trailing < MAX_WS).then(|| S::M5Json { stack, trailing: 1 }),
                    Fed::Reject => None,
                }
            }
        }
    }

    fn step_byte_mut(&self, state: &mut GrammarState, b: u8) -> bool {
        use GrammarState as S;
        match state {
            S::Reasoning | S::Inkling2Reasoning => true,
            S::DReason { pos } => {
                let p = *pos as usize;
                if DSML_THINK_END[p] == b {
                    if p + 1 == DSML_THINK_END.len() {
                        *state = self.after_reasoning();
                    } else {
                        *pos = p as u8 + 1;
                    }
                } else {
                    *pos = u8::from(b == b'<');
                }
                true
            }
            S::Json { stack, trailing } | S::M5Json { stack, trailing } => {
                if stack.is_empty() {
                    if ws(b) && *trailing < MAX_WS {
                        *trailing += 1;
                        return true;
                    }
                    return false;
                }
                match self.schemas.feed(stack, b) {
                    Fed::Ok => {
                        *trailing = 0;
                        true
                    }
                    Fed::Replay => {
                        if ws(b) && *trailing < MAX_WS {
                            *trailing = 1;
                            true
                        } else {
                            false
                        }
                    }
                    Fed::Reject => false,
                }
            }
            S::Inkling2CallJson { stack, trailing } => match self.schemas.feed(stack, b) {
                Fed::Ok => {
                    *trailing = 0;
                    true
                }
                Fed::Replay if b == b'}' => {
                    *state = S::Inkling2CallEnd;
                    true
                }
                Fed::Replay if ws(b) && *trailing < MAX_WS => {
                    *trailing += 1;
                    true
                }
                _ => false,
            },
            S::QStr { tool, seen, k, utf8 } => {
                let ki = *k as usize;
                if *utf8 == 0 && QWEN_VALUE_END[ki] == b {
                    if ki + 1 == QWEN_VALUE_END.len() {
                        *state = S::QParamNl { tool: *tool, seen: *seen };
                    } else {
                        *k = ki as u8 + 1;
                    }
                    return true;
                }
                let Some(next_utf8) = utf8_step(*utf8, b) else {
                    return false;
                };
                *utf8 = next_utf8;
                *k = u8::from(b == b'\n');
                true
            }
            S::QJson { tool, seen, stack } => match self.schemas.feed(stack, b) {
                Fed::Ok if stack.is_empty() => {
                    *state = S::QEnd { tool: *tool, seen: *seen, pos: 0 };
                    true
                }
                Fed::Ok => true,
                Fed::Replay => {
                    let Some(next) = self.step_byte(&S::QEnd { tool: *tool, seen: *seen, pos: 0 }, b) else {
                        return false;
                    };
                    *state = next;
                    true
                }
                Fed::Reject => false,
            },
            S::GStr { utf8, .. } => {
                let Some(next_utf8) = utf8_step(*utf8, b) else {
                    return false;
                };
                *utf8 = next_utf8;
                true
            }
            S::GJson { stack, .. } => matches!(self.schemas.feed(stack, b), Fed::Ok),
            S::DStr { tool, seen, k, utf8 } => {
                let ernie = self
                    .tool_mode
                    .as_ref()
                    .is_some_and(|(dialect, _, _)| dialect.kind == DialectKind::Ernie55);
                let param_end = if ernie { ERNIE_PARAM_END } else { DSML_PARAM_END };
                let ki = *k as usize;
                if *utf8 == 0 && param_end[ki] == b {
                    if ki + 1 == param_end.len() {
                        *state = S::DParamNl { tool: *tool, seen: *seen };
                    } else {
                        *k = ki as u8 + 1;
                    }
                    return true;
                }
                let Some(next_utf8) = utf8_step(*utf8, b) else {
                    return false;
                };
                *utf8 = next_utf8;
                *k = u8::from(next_utf8 == 0 && b == b'<');
                true
            }
            S::DJson { tool, seen, stack } => match self.schemas.feed(stack, b) {
                Fed::Ok if stack.is_empty() => {
                    *state = S::DEnd { tool: *tool, seen: *seen, pos: 0 };
                    true
                }
                Fed::Ok => true,
                Fed::Replay => {
                    let Some(next) = self.step_byte(&S::DEnd { tool: *tool, seen: *seen, pos: 0 }, b) else {
                        return false;
                    };
                    *state = next;
                    true
                }
                Fed::Reject => false,
            },
            S::BReason { buf } => {
                buf.push(b);
                if buf.as_slice() == BAILING_THINK_END {
                    *state = self.after_reasoning();
                    return true;
                }
                if self.tool_mode.is_some() && buf.as_slice() == BAILING_TOOL_OPEN {
                    *state = S::BName { buf: Vec::new() };
                    return true;
                }
                if BAILING_THINK_END.starts_with(buf) || BAILING_TOOL_OPEN.starts_with(buf) {
                    return true;
                }
                let mut keep = None;
                for start in 1..buf.len() {
                    let tail = &buf[start..];
                    if BAILING_THINK_END.starts_with(tail) || BAILING_TOOL_OPEN.starts_with(tail) {
                        keep = Some(start);
                        break;
                    }
                }
                match keep {
                    Some(start) => {
                        buf.drain(..start);
                    }
                    None => buf.clear(),
                }
                true
            }
            S::BStr { tool, seen, k, utf8 } => {
                let ki = *k as usize;
                if *utf8 == 0 && BAILING_VAL_END[ki] == b {
                    if ki + 1 == BAILING_VAL_END.len() {
                        *state = S::BTag { tool: *tool, seen: *seen, buf: Vec::new(), ws: 0 };
                    } else {
                        *k = ki as u8 + 1;
                    }
                    return true;
                }
                let Some(next_utf8) = utf8_step(*utf8, b) else {
                    return false;
                };
                *utf8 = next_utf8;
                *k = u8::from(next_utf8 == 0 && b == b'<');
                true
            }
            S::BJson { tool, seen, stack } => match self.schemas.feed(stack, b) {
                Fed::Ok if stack.is_empty() => {
                    *state = S::BEnd { tool: *tool, seen: *seen, pos: 0 };
                    true
                }
                Fed::Ok => true,
                Fed::Replay => {
                    let Some(next) = self.step_byte(&S::BEnd { tool: *tool, seen: *seen, pos: 0 }, b) else {
                        return false;
                    };
                    *state = next;
                    true
                }
                Fed::Reject => false,
            },
            _ => match self.step_byte(state, b) {
                Some(next) => {
                    *state = next;
                    true
                }
                None => false,
            },
        }
    }

    /// Advance by one generated token.
    pub fn advance(&self, state: &GrammarState, id: u32) -> Option<GrammarState> {
        if let Some(bytes) = self.vocab.token_bytes(id) {
            let mut next = state.clone();
            for &b in bytes {
                if !self.step_byte_mut(&mut next, b) {
                    return None;
                }
            }
            Some(next)
        } else {
            self.step_special(state, id)
        }
    }

    /// Free-text class of a state: tokens of this class are allowed without simulation.
    fn fast_class(&self, state: &GrammarState) -> Option<u8> {
        match state {
            GrammarState::Reasoning | GrammarState::Inkling2Reasoning => Some(0),
            GrammarState::DReason { pos: 0 } => Some(FLAG_NO_LT),
            GrammarState::BReason { buf } if buf.is_empty() => Some(FLAG_NO_LT),
            GrammarState::GStr { utf8: 0, .. } => Some(FLAG_UTF8),
            GrammarState::QStr { k: 0, utf8: 0, .. } => Some(FLAG_NO_NEWLINE | FLAG_UTF8),
            GrammarState::DStr { k: 0, utf8: 0, .. }
            | GrammarState::BStr { k: 0, utf8: 0, .. } => Some(FLAG_NO_LT | FLAG_UTF8),
            GrammarState::Json { stack, .. }
            | GrammarState::M5Json { stack, .. }
            | GrammarState::Inkling2CallJson { stack, .. }
            | GrammarState::QJson { stack, .. }
            | GrammarState::GJson { stack, .. }
            | GrammarState::DJson { stack, .. }
            | GrammarState::BJson { stack, .. }
                if Schemas::plain_string_top(stack) =>
            {
                Some(FLAG_JSON_STRING_SAFE)
            }
            _ => None,
        }
    }

    /// Allowed-token bitmap of `state` (cached).
    pub fn mask(&self, state: &GrammarState) -> Arc<TokenMask> {
        if let Some(mask) = self.cache.lock().expect("mask cache").get(state) {
            return mask.clone();
        }
        let mask = Arc::new(self.compute_mask(state));
        let mut cache = self.cache.lock().expect("mask cache");
        if cache.len() >= MASK_CACHE_ENTRIES {
            cache.clear();
        }
        cache.insert(state.clone(), mask.clone());
        mask
    }

    fn compute_mask(&self, state: &GrammarState) -> TokenMask {
        let vocab = &self.vocab;
        let mut mask = if let Some(class) = self.fast_class(state) {
            let (base, exceptions) = &vocab.fast_masks[Vocabulary::fast_class_index(class)];
            let mut mask = base.clone();
            if exceptions.len() >= 2048 {
                let extra: Vec<u32> = exceptions
                    .par_iter()
                    .copied()
                    .filter(|&id| self.advance(state, id).is_some())
                    .collect();
                for id in extra {
                    mask.set(id);
                }
            } else {
                for &id in exceptions {
                    if self.advance(state, id).is_some() {
                        mask.set(id);
                    }
                }
            }
            mask
        } else {
            let allowed: Vec<u32> = vocab.trie[0].children.par_iter().flat_map_iter(|&(b, child)| {
                let mut out = Vec::new();
                if let Some(next) = self.step_byte(state, b) {
                    self.walk(child, &next, &mut out);
                }
                out
            }).collect();
            let mut mask = TokenMask::empty(vocab.size);
            for id in allowed {
                mask.set(id);
            }
            mask
        };
        for &id in &vocab.special {
            if self.step_special(state, id).is_some() {
                mask.set(id);
            }
        }
        mask
    }

    fn walk(&self, node: u32, state: &GrammarState, out: &mut Vec<u32>) {
        let node = &self.vocab.trie[node as usize];
        out.extend_from_slice(&node.tokens);
        for &(b, child) in &node.children {
            if let Some(next) = self.step_byte(state, b) {
                self.walk(child, &next, out);
            }
        }
    }
}

/// Per-lane cursor over a shared [`Grammar`].
#[derive(Clone, Debug)]
pub struct Constraint {
    grammar: Arc<Grammar>,
    state: GrammarState,
}

impl Constraint {
    pub fn new(grammar: Arc<Grammar>) -> Self {
        let state = grammar.start();
        Self { grammar, state }
    }

    pub fn mask(&self) -> Arc<TokenMask> {
        self.grammar.mask(&self.state)
    }

    pub fn advance(&mut self, id: u32) -> Result<(), GrammarError> {
        self.state = self.grammar.advance(&self.state, id)
            .ok_or_else(|| error(format!("token {id} violates the output grammar")))?;
        Ok(())
    }

    pub fn accepting(&self) -> bool {
        self.grammar.accepting(&self.state) || self.state == GrammarState::Dead
    }

    pub fn finished(&self) -> bool {
        self.state == GrammarState::Dead
    }

    pub fn state(&self) -> &GrammarState {
        &self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_vocab() -> Arc<Vocabulary> {
        // 256 single bytes, a few multi-byte pieces and two specials (EOS 300, spare 301).
        let mut bytes: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        for piece in ["{\"", "\":", "true", "null", "\"}", "  ", "12", "abc", "\n</parameter>\n"] {
            bytes.push(Some(piece.as_bytes().to_vec()));
        }
        bytes.resize(300, None);
        bytes.push(None);
        bytes.push(None);
        Arc::new(Vocabulary::new(bytes))
    }

    fn accepts(grammar: &Grammar, text: &str) -> bool {
        let mut state = grammar.start();
        for &b in text.as_bytes() {
            match grammar.step_byte(&state, b) {
                Some(next) => state = next,
                None => return false,
            }
        }
        grammar.step_special(&state, 300).is_some()
    }

    #[test]
    fn json_object_accepts_objects_only() {
        let g = Grammar::compile(&GrammarSpec::Json { schema: None, strict: false }, None, byte_vocab(), &[300]).unwrap();
        assert!(accepts(&g, r#"{"a":[1,2.5e-3,{"b":null}],"c":"x\"\u00e9"}"#));
        assert!(accepts(&g, "{ }"));
        assert!(!accepts(&g, "[1]"));
        assert!(!accepts(&g, r#"{"a":01}"#));
        assert!(!accepts(&g, r#"{"a":1,}"#));
        assert!(!accepts(&g, r#"{"a":1"#));
    }

    #[test]
    fn schema_enforces_required_types_and_enums() {
        let schema = serde_json::json!({
            "type":"object",
            "properties":{"n":{"type":"integer"},"kind":{"enum":["a","bc"]},"ok":{"type":"boolean"},
                          "tags":{"type":"array","items":{"type":"string"}}},
            "required":["n","kind"],
            "additionalProperties": false
        });
        let g = Grammar::compile(&GrammarSpec::Json { schema: Some(schema), strict: false }, None, byte_vocab(), &[300]).unwrap();
        assert!(accepts(&g, r#"{"n":12,"kind":"bc"}"#));
        assert!(accepts(&g, r#"{"kind":"a","n":-3,"ok":true,"tags":["x",""]}"#));
        assert!(!accepts(&g, r#"{"n":1.5,"kind":"a"}"#));
        assert!(!accepts(&g, r#"{"n":1,"kind":"b"}"#));
        assert!(!accepts(&g, r#"{"n":1}"#));
        assert!(!accepts(&g, r#"{"n":1,"kind":"a","extra":1}"#));
        assert!(!accepts(&g, r#"{"n":1,"n":2,"kind":"a"}"#));
    }

    #[test]
    fn local_refs_resolve_nested_optional_properties_and_pointer_escapes() {
        let schema = serde_json::json!({
            "$defs": {"a/b~c": {"type":"object","required":["id"],"properties":{"id":{"type":"integer"}}}},
            "definitions": {"nested": {"$ref":"#/$defs/a~1b~0c","description":"nested item"}},
            "type":"object","properties":{"item":{"anyOf":[{"$ref":"#/definitions/nested"},{"type":"null"}]}}
        });
        for strict in [false, true] {
            let grammar = Grammar::compile(
                &GrammarSpec::Json { schema: Some(schema.clone()), strict },
                None, byte_vocab(), &[300],
            ).unwrap();
            assert!(accepts(&grammar, r#"{"item":{"id":7}}"#));
            assert!(accepts(&grammar, r#"{"item":null}"#));
            assert!(!accepts(&grammar, r#"{"item":7}"#));
            assert!(!accepts(&grammar, r#"{"item":{"id":"7"}}"#));
            assert_eq!(accepts(&grammar, "{}"), !strict);
            assert_eq!(accepts(&grammar, r#"{"item":{"id":7,"extra":true}}"#), !strict);
        }
    }

    #[test]
    fn compile_schema_with_root_resolves_defs_for_subschema() {
        let root = serde_json::json!({
            "$defs": {
                "Count": {"type": "integer"},
                "Pair": {
                    "type": "object",
                    "properties": {"count": {"$ref": "#/$defs/Count"}},
                    "required": ["count"],
                    "additionalProperties": false
                }
            },
            "type": "object",
            "properties": {
                "count": {"$ref": "#/$defs/Count"},
                "pair": {"$ref": "#/$defs/Pair"}
            }
        });
        let count_prop = &root["properties"]["count"];
        let count_grammar = Grammar::compile_schema_with_root(&root, count_prop, false, byte_vocab(), &[300]).unwrap();
        assert!(accepts(&count_grammar, "42"));
        assert!(!accepts(&count_grammar, r#""42""#));

        let pair_prop = &root["properties"]["pair"];
        let pair_grammar = Grammar::compile_schema_with_root(&root, pair_prop, false, byte_vocab(), &[300]).unwrap();
        assert!(accepts(&pair_grammar, r#"{"count":3}"#));
        assert!(!accepts(&pair_grammar, r#"{"count":"3"}"#));
    }

    #[test]
    fn refs_reject_remote_dangling_and_recursive_targets() {
        use serde_json::json;
        for (body, message) in [
            (json!({"$ref":"https://example.com/schema"}), "unsupported"),
            (json!({"$ref":"#/$defs/missing"}), "unresolved"),
            (json!({"$ref":"#/$defs/A"}), "recursive"),
            (json!({"anyOf":[{"$ref":"#/$defs/A"},{"type":"null"}]}), "recursive"),
            (json!({"type":"array","items":{"$ref":"#/$defs/A"}}), "recursive"),
        ] {
            let schema = json!({"$defs":{"A":body},"$ref":"#/$defs/A"});
            assert!(validate_schema(&schema, false).unwrap_err().0.contains(message));
        }
    }

    #[test]
    fn strict_tool_grammar_compiles_aliases_from_its_parameter_root() {
        use serde_json::json;
        let ids = crate::dialect::ControlIds::resolve(DialectKind::Qwen4, |token| match token {
            "<think>" => Some(301), "</think>" => Some(302),
            "<tool_call>" => Some(303), "</tool_call>" => Some(304),
            "<|im_start|>" => Some(305), "<|im_end|>" => Some(300),
            _ => None,
        }, &[300]).unwrap();
        let dialect = Dialect::new(DialectKind::Qwen4, ids).unwrap();
        let tool = ToolDef::from_value(&json!({"name":"lookup","parameters":{
            "$ref":"#/$defs/Root","$defs":{
                "Root":{"type":"object","properties":{"query":{"$ref":"#/$defs/String"}},"required":["query"]},
                "String":{"enum":["east","west"]}
            }
        }})).unwrap();
        assert_eq!(tool.parameter_schema("query").unwrap()["enum"], json!(["east","west"]));
        let spec = GrammarSpec::ToolCalls { tools: vec![tool], parallel: true, starts_in_reasoning: false };
        let grammar = Grammar::compile(&spec, Some(&dialect), byte_vocab(), &[300]).unwrap();
        let params = &grammar.tools()[0].params;
        assert_eq!(params.len(), 1);
        assert!(params[0].2);
        assert_eq!(grammar.tools()[0].required, 1);
    }

    #[test]
    fn json_grammar_activates_after_the_reasoning_close() {
        let spec = GrammarSpec::Json { schema: None, strict: true };
        let grammar = Grammar::compile_with_reasoning(&spec, None, byte_vocab(), &[300],
            JsonReasoning::ThinkTags { starts_in_reasoning: false, open: Some(301), close: None }).unwrap();
        assert!(accepts(&grammar, r#"<think>reason</think>{"ok":true}"#));
        assert!(!accepts(&grammar, "<think>reason"));
        assert!(!accepts(&grammar, "<think>reason</think>[]"));
        assert!(accepts(&grammar, "{}"));
        let state = grammar.advance(&grammar.start(), 301).unwrap();
        assert!(matches!(state, GrammarState::DReason { .. }));
        let ids = crate::dialect::ControlIds::resolve(
            DialectKind::Bailing, |token| (token == "<|role_end|>").then_some(300), &[300]
        ).unwrap();
        let dialect = Dialect::new(DialectKind::Bailing, ids).unwrap();
        let grammar = Grammar::compile_with_reasoning(
            &spec, Some(&dialect), byte_vocab(), &[300], JsonReasoning::DialectPrefix
        ).unwrap();
        assert!(accepts(&grammar, "reason</think>{}"));
        assert!(!accepts(&grammar, "reason</think>[]"));
    }

    #[test]
    fn masks_match_byte_simulation() {
        let g = Grammar::compile(&GrammarSpec::Json { schema: None, strict: false }, None, byte_vocab(), &[300]).unwrap();
        let mut state = g.start();
        for &b in br#"{"key":"va"# {
            state = g.step_byte(&state, b).unwrap();
        }
        let mask = g.mask(&state);
        for id in 0..302u32 {
            assert_eq!(mask.allows(id), g.advance(&state, id).is_some(), "token {id}");
        }
        assert!(!mask.allows(300));
        let start_mask = g.mask(&g.start());
        for id in 0..302u32 {
            assert_eq!(start_mask.allows(id), g.advance(&g.start(), id).is_some(), "token {id}");
        }
    }

    #[test]
    fn strings_and_keys_admit_only_valid_utf8() {
        let g = Grammar::compile(&GrammarSpec::Json { schema: None, strict: false }, None, byte_vocab(), &[300]).unwrap();
        assert!(accepts(&g, "{\"cl\u{e9}\":\"\u{65e5}\u{1f680}\"}"));
        for bad in [&b"{\"a\":\"\xfd\"}"[..], b"{\"\xc3\":1}", b"{\"a\":\"\xe0\x80\x80\"}",
                    b"{\"a\":\"\xed\xa0\x80\"}", b"{\"a\":\"\xf4\x90\x80\x80\"}", b"{\"\x80\":1}"] {
            let mut state = Some(g.start());
            for &b in bad {
                state = state.and_then(|s| g.step_byte(&s, b));
            }
            assert!(state.is_none_or(|s| g.step_special(&s, 300).is_none()), "{bad:?}");
        }
    }

    #[test]
    fn byte_level_alphabet_round_trips() {
        assert_eq!(byte_level_decode("Ġhello").unwrap(), b" hello");
        assert_eq!(byte_level_decode("Ċ").unwrap(), b"\n");
        assert_eq!(byte_level_decode("ä½ł").unwrap(), "你".as_bytes());
    }

    #[test]
    fn bailing_grammar_allows_thinking_direct_tool_call_and_role_end() {
        let ids = crate::dialect::ControlIds::resolve(
            DialectKind::Bailing,
            |tok| (tok == "<|role_end|>").then_some(300),
            &[300],
        )
        .unwrap();
        let dialect = Dialect::new(DialectKind::Bailing, ids).unwrap();
        let tools = vec![ToolDef {
            name: "lookup".into(),
            canonical: serde_json::json!({
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "limit": {"type": "integer"}
                    },
                    "required": ["city"]
                }
            }),
        }];
        let g = Grammar::compile(
            &GrammarSpec::ToolCalls { tools, parallel: true, starts_in_reasoning: true },
            Some(&dialect),
            byte_vocab(),
            &[300],
        )
        .unwrap();

        let feed_bytes = |text: &str, expect_dead: bool| {
            let mut state = g.start();
            for &b in text.as_bytes() {
                state = g.step_byte(&state, b).unwrap_or_else(|| panic!("rejected byte {b:?} in {text:?}"));
            }
            if expect_dead {
                assert_eq!(state, GrammarState::Dead, "{text:?}");
            } else {
                assert!(g.step_special(&state, 300).is_some(), "stop not allowed after {text:?}");
            }
        };

        feed_bytes("thought</think>\n<tool_call>lookup\n<arg_key>city</arg_key>\n<arg_value>Tokyo</arg_value>\n<arg_key>limit</arg_key>\n<arg_value>3</arg_value>\n</tool_call><|role_end|>", true);
        feed_bytes("unclosed thought<tool_call>lookup<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>", false);

        let mut bad = g.start();
        for &b in b"thought<tool_call>unknown" {
            bad = match g.step_byte(&bad, b) {
                Some(next) => next,
                None => return,
            };
        }
        panic!("unknown tool name should have been rejected by bailing grammar");
    }

    #[test]
    fn fast_class_masks_and_in_place_advance_match_reference() {
        let mut raw_tokens: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        for piece in [
            "hello",
            "\"quoted\"",
            "a\\nb",
            "line1\nline2",
            "tag<open",
            "</think>",
            "\n</parameter>",
            "</arg_value>",
            "<tool_call>",
            "{\"x\":1}",
            "abc",
        ] {
            raw_tokens.push(Some(piece.as_bytes().to_vec()));
        }
        // Add enough exception tokens to cover the parallel exception branch (>= 2048).
        for i in 0..2200u32 {
            raw_tokens.push(Some(format!("\"{i}\n<\\").into_bytes()));
        }
        let special_start = raw_tokens.len() as u32;
        for _ in 0..16 {
            raw_tokens.push(None);
        }
        let vocab = Arc::new(Vocabulary::new(raw_tokens));
        let eos = special_start;
        let think_open = special_start + 1;
        let think_close = special_start + 2;
        let tool_open = special_start + 3;
        let tool_close = special_start + 4;
        let arg_key_open = special_start + 5;
        let arg_key_close = special_start + 6;
        let arg_val_open = special_start + 7;
        let arg_val_close = special_start + 8;
        let im_start = special_start + 9;

        let check_state = |g: &Grammar, state: &GrammarState, label: &str| {
            let mask = g.compute_mask(state);
            for id in 0..vocab.size() as u32 {
                let reference = if let Some(bytes) = vocab.token_bytes(id) {
                    let mut cur = state.clone();
                    let mut ok = true;
                    for &b in bytes {
                        match g.step_byte(&cur, b) {
                            Some(next) => cur = next,
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok.then_some(cur)
                } else {
                    g.step_special(state, id)
                };
                let got = g.advance(state, id);
                assert_eq!(got, reference, "{label}: advance mismatch on token {id}");
                assert_eq!(
                    mask.allows(id),
                    reference.is_some(),
                    "{label}: mask mismatch on token {id}"
                );
            }
        };

        // 1. JSON string (FLAG_JSON_STRING_SAFE) and Reasoning (class 0).
        let json_g = Grammar::compile_with_reasoning(
            &GrammarSpec::Json { schema: None, strict: false },
            None,
            vocab.clone(),
            &[eos],
            JsonReasoning::ThinkTags {
                starts_in_reasoning: true,
                open: Some(think_open),
                close: Some(think_close),
            },
        )
        .unwrap();
        check_state(&json_g, &GrammarState::Reasoning, "Reasoning");
        check_state(&json_g, &GrammarState::DReason { pos: 0 }, "DReason");
        let mut json_str = json_g.after_reasoning();
        for &b in br#"{"k":"v"# {
            json_str = json_g.step_byte(&json_str, b).unwrap();
        }
        check_state(&json_g, &json_str, "JsonStr");

        // 2. Qwen QStr (FLAG_NO_NEWLINE | FLAG_UTF8).
        let tool = ToolDef::from_value(&serde_json::json!({
            "name": "lookup",
            "parameters": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"]
            }
        }))
        .unwrap();
        let qwen_ids = crate::dialect::ControlIds::resolve(
            DialectKind::Qwen4,
            |tok| match tok {
                "<think>" => Some(think_open),
                "</think>" => Some(think_close),
                "<tool_call>" => Some(tool_open),
                "</tool_call>" => Some(tool_close),
                "<|im_start|>" => Some(im_start),
                "<|im_end|>" => Some(eos),
                _ => None,
            },
            &[eos],
        )
        .unwrap();
        let qwen_g = Grammar::compile(
            &GrammarSpec::ToolCalls { tools: vec![tool.clone()], parallel: true, starts_in_reasoning: true },
            Some(&Dialect::new(DialectKind::Qwen4, qwen_ids).unwrap()),
            vocab.clone(),
            &[eos],
        )
        .unwrap();
        check_state(&qwen_g, &GrammarState::QStr { tool: 0, seen: 1, k: 0, utf8: 0 }, "QStr");

        // 3. GLM GStr (FLAG_UTF8).
        let glm_ids = crate::dialect::ControlIds::resolve(
            DialectKind::Glm53,
            |tok| match tok {
                "<think>" => Some(think_open),
                "</think>" => Some(think_close),
                "<tool_call>" => Some(tool_open),
                "</tool_call>" => Some(tool_close),
                "<arg_key>" => Some(arg_key_open),
                "</arg_key>" => Some(arg_key_close),
                "<arg_value>" => Some(arg_val_open),
                "</arg_value>" => Some(arg_val_close),
                "<|system|>" => Some(special_start + 10),
                "<|user|>" => Some(special_start + 11),
                "<|assistant|>" => Some(special_start + 12),
                "<|observation|>" => Some(special_start + 13),
                "[gMASK]" => Some(special_start + 14),
                "<sop>" => Some(special_start + 15),
                _ => None,
            },
            &[eos],
        )
        .unwrap();
        let glm_g = Grammar::compile(
            &GrammarSpec::ToolCalls { tools: vec![tool.clone()], parallel: true, starts_in_reasoning: false },
            Some(&Dialect::new(DialectKind::Glm53, glm_ids).unwrap()),
            vocab.clone(),
            &[eos],
        )
        .unwrap();
        check_state(&glm_g, &GrammarState::GStr { tool: 0, seen: 1, param: 0, utf8: 0 }, "GStr");

        // 4. Bailing BStr (FLAG_NO_LT | FLAG_UTF8) and BReason (FLAG_NO_LT).
        let bailing_ids = crate::dialect::ControlIds::resolve(
            DialectKind::Bailing,
            |tok| (tok == "<|role_end|>").then_some(eos),
            &[eos],
        )
        .unwrap();
        let bailing_g = Grammar::compile(
            &GrammarSpec::ToolCalls { tools: vec![tool], parallel: true, starts_in_reasoning: true },
            Some(&Dialect::new(DialectKind::Bailing, bailing_ids).unwrap()),
            vocab.clone(),
            &[eos],
        )
        .unwrap();
        check_state(&bailing_g, &GrammarState::BReason { buf: Vec::new() }, "BReason");
        check_state(&bailing_g, &GrammarState::BStr { tool: 0, seen: 1, k: 0, utf8: 0 }, "BStr");
    }

    #[test]
    fn byte_level_decode_covers_all_256_bytes_and_rejects_invalid() {
        let mut next = 256u32;
        for byte in 0u32..256 {
            let printable = (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte);
            let code = if printable {
                byte
            } else {
                let c = next;
                next += 1;
                c
            };
            let s = char::from_u32(code).unwrap().to_string();
            assert_eq!(byte_level_decode(&s), Some(vec![byte as u8]), "byte {byte}");
        }
        assert_eq!(byte_level_decode("\u{0200}"), None);
        assert_eq!(byte_level_decode("\u{0000}"), None);
    }
}
