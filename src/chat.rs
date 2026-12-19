use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::error::Error;
use std::fs;
use std::io::{self, BufRead, BufReader};
use std::path::{Path, PathBuf};

use minijinja::{AutoEscape, Environment, ErrorKind, context};
use serde_json::{Value, json};
use tokenizers::models::bpe::{BPE, Vocab};
use tokenizers::pre_tokenizers::{byte_level::ByteLevel, sequence::Sequence};
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    AddedToken, Encoding, OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer,
    SplitDelimiterBehavior, Tokenizer,
};

use crate::dialect::{Codec, ControlIds, Dialect, DialectKind, HistoryItem, RenderOptions};
use crate::gguf::{self, Checkpoint};
use crate::inkling2_loader::Inkling2Config;

pub type CliResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

const QWEN4_BASE_TOKENS: usize = 248_044;
const QWEN4_SPECIAL_SLOTS: usize = 276;
const QWEN4_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

pub enum ChatTokenizer {
    Hf(Tokenizer),
    Tiktoken(Qwen4Tiktoken),
}

pub enum EncodedIds {
    Hf(Encoding),
    Tiktoken(Vec<u32>),
}

impl EncodedIds {
    pub fn get_ids(&self) -> &[u32] {
        match self {
            Self::Hf(encoding) => encoding.get_ids(),
            Self::Tiktoken(ids) => ids,
        }
    }
}

impl ChatTokenizer {
    fn from_gguf(checkpoint: &Checkpoint, tokens: &[&str]) -> CliResult<Self> {
        if checkpoint.get("tokenizer.ggml.model") != "gpt2" {
            return Err("GGUF tokenizer must use byte-level BPE".into());
        }
        let pre = checkpoint.get("tokenizer.ggml.pre").as_str().unwrap_or("gpt-2");
        if tokens.len() == QWEN4_BASE_TOKENS + QWEN4_SPECIAL_SLOTS
            && (pre == "qwen4" || matches!(checkpoint.architecture(), "qwen4" | "qwen4moe" | "qwen4exp"))
        {
            return Ok(Self::Tiktoken(Qwen4Tiktoken::from_gguf(tokens, QWEN4_BASE_TOKENS)?));
        }
        let vocab: Vocab = tokens.iter().enumerate().map(|(id, token)| (token.to_string(), id as u32)).collect();
        if vocab.len() != tokens.len() {
            return Err("Duplicate token in GGUF vocabulary".into());
        }
        let merges = checkpoint.strings("tokenizer.ggml.merges")?
            .into_iter()
            .map(|merge| merge.split_once(' ').filter(|(left, right)| {
                !left.is_empty() && !right.is_empty() && !right.contains(' ')
            }).map(|(left, right)| (left.to_owned(), right.to_owned())).ok_or("Invalid GGUF BPE merge"))
            .collect::<Result<Vec<_>, _>>()?;
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .ignore_merges(matches!(pre, "qwen4" | "glm4" | "glm5"))
            .build()?;
        let mut tokenizer = Tokenizer::new(bpe);
        let mut byte_level = ByteLevel::new(
            checkpoint.get("tokenizer.ggml.add_space_prefix").as_bool().unwrap_or(false),
            false,
            true,
        );
        match pre {
            "gpt-2" | "gpt2" | "default" => {
                tokenizer.with_pre_tokenizer(Some(byte_level));
            }
            "qwen35" | "qwen4" | "qwen2" | "glm4" | "glm5" | "chatglm-bpe" => {
                let pattern = match pre {
                    "qwen35" | "qwen4" => QWEN4_PATTERN.to_owned(),
                    _ => {
                        let digits = if pre == "qwen2" { r"\p{N}" } else { r"\p{N}{1,3}" };
                        format!(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^
\p{{L}}\p{{N}}]?\p{{L}}+|{digits}| ?[^\s\p{{L}}\p{{N}}]+[
]*|\s*[
]+|\s+(?!\S)|\s+")
                    }
                };
                byte_level = byte_level.use_regex(false);
                let split = Split::new(SplitPattern::Regex(pattern), SplitDelimiterBehavior::Isolated, false)?;
                tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte_level.into()])));
            }
            _ => return Err(format!("Unsupported GGUF pre-tokenizer {pre}").into()),
        }
        tokenizer.with_decoder(Some(byte_level));
        if !checkpoint.get("tokenizer.ggml.token_type").is_null() {
            let types = checkpoint.get("tokenizer.ggml.token_type").as_array()
                .filter(|types| types.len() == tokens.len())
                .ok_or("Invalid GGUF token type table")?;
            let mut special = Vec::new();
            for (token, kind) in tokens.iter().zip(types) {
                if matches!(kind.as_i64(), Some(3 | 4)) {
                    special.push(AddedToken::from(*token, true));
                }
            }
            tokenizer.add_special_tokens(&special);
        }
        Ok(Self::Hf(tokenizer))
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> CliResult<EncodedIds> {
        Ok(match self {
            Self::Hf(tokenizer) => EncodedIds::Hf(tokenizer.encode(text, add_special_tokens)?),
            Self::Tiktoken(tokenizer) => {
                EncodedIds::Tiktoken(tokenizer.encode_segment(text, add_special_tokens)?)
            }
        })
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Hf(tokenizer) => tokenizer.token_to_id(token),
            Self::Tiktoken(tokenizer) => tokenizer
                .special
                .get(token)
                .or_else(|| tokenizer.ranks.get(token.as_bytes()))
                .copied(),
        }
    }

    /// Exact raw bytes of an ordinary (non-special) token ID, including incomplete UTF-8 byte
    /// pieces in byte-level BPE / Tiktoken vocabularies; returns `None` for special or out-of-range IDs.
    #[allow(dead_code)]
    pub fn raw_token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        match self {
            Self::Hf(tokenizer) => {
                let token = tokenizer.id_to_token(id)?;
                if tokenizer.get_added_vocabulary().is_special_token(&token) {
                    return None;
                }
                crate::grammar::byte_level_decode(&token).or_else(|| {
                    let text = tokenizer.decode(&[id], false).ok()?;
                    (!text.contains('\u{FFFD}')).then(|| text.into_bytes())
                })
            }
            Self::Tiktoken(tokenizer) => {
                let bytes = tokenizer.token_bytes(id, true).ok()?;
                (!bytes.is_empty()).then(|| bytes.to_vec())
            }
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> CliResult<String> {
        match self {
            Self::Hf(tokenizer) => tokenizer.decode(ids, skip_special_tokens),
            Self::Tiktoken(tokenizer) => {
                let mut bytes = Vec::new();
                for &id in ids {
                    bytes.extend_from_slice(tokenizer.token_bytes(id, skip_special_tokens)?);
                }
                Ok(String::from_utf8_lossy(&bytes).into_owned())
            }
        }
    }

    #[allow(dead_code)]
    pub fn decode_stream(
        &self,
        skip_special_tokens: bool,
    ) -> ChatDecodeStream<impl FnMut(u32) -> CliResult<Option<String>> + '_> {
        let mut hf = match self {
            Self::Hf(tokenizer) => Some(tokenizer.decode_stream(skip_special_tokens)),
            Self::Tiktoken(_) => None,
        };
        let mut pending = Vec::new();
        ChatDecodeStream(move |id| match self {
            Self::Hf(_) => hf.as_mut().unwrap().step(id),
            Self::Tiktoken(tokenizer) => {
                pending.extend_from_slice(tokenizer.token_bytes(id, skip_special_tokens)?);
                // Keep a trailing incomplete code point for the next token. The
                // final whole-response decode handles any incomplete tail.
                let mut consumed = 0;
                while consumed < pending.len() {
                    match std::str::from_utf8(&pending[consumed..]) {
                        Ok(_) => {
                            consumed = pending.len();
                        }
                        Err(error) => {
                            consumed += error.valid_up_to();
                            let Some(invalid) = error.error_len() else {
                                break;
                            };
                            consumed += invalid;
                        }
                    }
                }
                if consumed == 0 {
                    return Ok(None);
                }
                let text = String::from_utf8_lossy(&pending[..consumed]).into_owned();
                pending.drain(..consumed);
                Ok(Some(text))
            }
        })
    }
}

#[allow(dead_code)]
pub struct ChatDecodeStream<F>(F);

impl<F: FnMut(u32) -> CliResult<Option<String>>> ChatDecodeStream<F> {
    #[allow(dead_code)]
    pub fn step(&mut self, token: u32) -> CliResult<Option<String>> {
        (self.0)(token)
    }
}

pub struct Qwen4Tiktoken {
    ranks: HashMap<Vec<u8>, u32>,
    tokens: Vec<Vec<u8>>,
    special: HashMap<String, u32>,
    split: Split,
}

impl Qwen4Tiktoken {
    fn from_reader(reader: impl BufRead, config: &Value, base_count: usize) -> CliResult<Self> {
        let mut ranks = HashMap::with_capacity(base_count);
        let mut tokens = vec![Vec::new(); base_count];
        for (line_no, line) in reader.lines().enumerate() {
            let line = line?;
            let mut fields = line.split_ascii_whitespace();
            let entry = fields.next().zip(fields.next());
            let Some((bytes, rank)) = entry.filter(|_| fields.next().is_none()) else {
                return Err(format!("Invalid tiktoken entry on line {}", line_no + 1).into());
            };
            let bytes = decode_base64(bytes)
                .ok_or_else(|| format!("Invalid tiktoken base64 on line {}", line_no + 1))?;
            let rank: u32 = rank.parse()?;
            let slot = tokens
                .get_mut(rank as usize)
                .ok_or_else(|| format!("Tiktoken rank {rank} exceeds vocabulary"))?;
            if !slot.is_empty() || ranks.insert(bytes.clone(), rank).is_some() {
                return Err(format!("Duplicate tiktoken entry on line {}", line_no + 1).into());
            }
            *slot = bytes;
        }
        if ranks.len() != base_count || (0..=u8::MAX).any(|byte| !ranks.contains_key(&[byte][..])) {
            return Err("Tiktoken vocabulary is incomplete".into());
        }

        let mut special = HashMap::with_capacity(QWEN4_SPECIAL_SLOTS);
        for rank in base_count..base_count + QWEN4_SPECIAL_SLOTS {
            let content = config["added_tokens_decoder"][rank.to_string()]["content"].as_str();
            let text = content.map_or_else(|| format!("<|reserved_token_{rank}|>"), str::to_owned);
            if text.is_empty() || special.insert(text.clone(), rank as u32).is_some() {
                return Err(format!("Invalid special token at rank {rank}").into());
            }
            tokens.push(text.into_bytes());
        }
        let pattern = config["pretokenize_regex"]
            .as_str()
            .unwrap_or(QWEN4_PATTERN);
        let split = Split::new(
            SplitPattern::Regex(pattern.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )?;
        Ok(Self {
            ranks,
            tokens,
            special,
            split,
        })
    }

    fn from_gguf(vocabulary: &[&str], base_count: usize) -> CliResult<Self> {
        let mut byte_mapping = [None; 512];
        for code in ByteLevel::alphabet() {
            let bytes = crate::grammar::byte_level_decode(&code.to_string()).unwrap();
            byte_mapping[code as usize] = Some(bytes[0]);
        }
        let mut ranks = HashMap::with_capacity(base_count);
        let mut tokens = Vec::with_capacity(vocabulary.len());
        let mut special = HashMap::with_capacity(vocabulary.len() - base_count);
        for (rank, &token) in vocabulary.iter().enumerate() {
            if token.is_empty() {
                return Err(format!("Empty GGUF token at rank {rank}").into());
            }
            let bytes = if rank < base_count {
                let bytes = token.chars()
                    .map(|code| byte_mapping.get(code as usize).copied().flatten())
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| format!("Invalid byte-level GGUF token at rank {rank}"))?;
                if ranks.insert(bytes.clone(), rank as u32).is_some() {
                    return Err(format!("Duplicate GGUF token at rank {rank}").into());
                }
                bytes
            } else {
                if special.insert(token.to_owned(), rank as u32).is_some() {
                    return Err(format!("Duplicate GGUF special token at rank {rank}").into());
                }
                token.as_bytes().to_vec()
            };
            tokens.push(bytes);
        }
        if (0..=u8::MAX).any(|byte| !ranks.contains_key(&[byte][..])) {
            return Err("GGUF tiktoken vocabulary is missing a byte token".into());
        }
        let split = Split::new(
            SplitPattern::Regex(QWEN4_PATTERN.to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )?;
        Ok(Self { ranks, tokens, special, split })
    }

    fn token_bytes(&self, id: u32, skip_special: bool) -> CliResult<&[u8]> {
        let bytes = self
            .tokens
            .get(id as usize)
            .ok_or_else(|| format!("Unknown tiktoken ID {id}"))?;
        if skip_special && id as usize >= self.ranks.len() {
            Ok(&[])
        } else {
            Ok(bytes)
        }
    }

    fn encode_segment(&self, mut text: &str, allow_special: bool) -> CliResult<Vec<u32>> {
        let mut ids = Vec::new();
        if allow_special {
            while let Some((offset, length, id)) = self
                .special
                .iter()
                .filter_map(|(literal, &id)| {
                    text.find(literal).map(|offset| (offset, literal.len(), id))
                })
                .min_by_key(|&(offset, length, _)| (offset, Reverse(length)))
            {
                self.encode_ordinary(&text[..offset], &mut ids)?;
                ids.push(id);
                text = &text[offset + length..];
            }
        }
        self.encode_ordinary(text, &mut ids)?;
        Ok(ids)
    }

    fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) -> CliResult<()> {
        if !text.is_empty() {
            let mut pretokenized = PreTokenizedString::from(text);
            self.split.pre_tokenize(&mut pretokenized)?;
            for (piece, _, _) in
                pretokenized.get_splits(OffsetReferential::Original, OffsetType::Byte)
            {
                self.encode_piece(piece.as_bytes(), ids);
            }
        }
        Ok(())
    }

    fn encode_piece(&self, piece: &[u8], ids: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(piece) {
            ids.push(id);
            return;
        }

        let len = piece.len();
        let mut next: Vec<_> = (1..=len + 1).collect();
        let mut previous: Vec<_> = (0..=len).map(|i| i.saturating_sub(1)).collect();
        let mut pairs = BinaryHeap::new();
        let queue_pair = |pairs: &mut BinaryHeap<_>, next: &[usize], left: usize| {
            let middle = next[left];
            if middle < len {
                let end = next[middle];
                if let Some(&rank) = self.ranks.get(&piece[left..end]) {
                    pairs.push(Reverse((rank, left, middle, end)));
                }
            }
        };
        for left in 0..len {
            queue_pair(&mut pairs, &next, left);
        }
        // The lowest ranked adjacent pair wins, with leftmost ties. Stale
        // candidates are discarded when either of their two spans changes.
        while let Some(Reverse((_, left, middle, end))) = pairs.pop() {
            if next[left] != middle || next[middle] != end {
                continue;
            }
            next[left] = end;
            next[middle] = usize::MAX;
            previous[end] = left;
            if left != 0 {
                queue_pair(&mut pairs, &next, previous[left]);
            }
            queue_pair(&mut pairs, &next, left);
        }
        let mut start = 0;
        while start < len {
            let end = next[start];
            ids.push(self.ranks[&piece[start..end]]);
            start = end;
        }
    }
}

fn decode_base64(text: &str) -> Option<Vec<u8>> {
    let (chunks, remainder) = text.as_bytes().as_chunks::<4>();
    if !remainder.is_empty() || chunks.is_empty() {
        return None;
    }
    let digit = |b| match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    let mut bytes = Vec::with_capacity(chunks.len() * 3);
    for (i, &[a, b, c, d]) in chunks.iter().enumerate() {
        let (a, b) = (digit(a)?, digit(b)?);
        bytes.push(a << 2 | b >> 4);
        if c == b'=' {
            return (i + 1 == chunks.len() && d == b'=' && b & 15 == 0).then_some(bytes);
        }
        let c = digit(c)?;
        bytes.push(b << 4 | c >> 2);
        if d == b'=' {
            return (i + 1 == chunks.len() && c & 3 == 0).then_some(bytes);
        }
        bytes.push(c << 6 | digit(d)?);
    }
    Some(bytes)
}

fn qwen4_prompt_segments<'a>(
    user: &'a str,
    system: Option<&'a str>,
    images: usize,
    thinking: bool,
) -> Vec<(&'a str, bool)> {
    let mut segments = Vec::new();
    let effort = if thinking {
        "Reasoning effort is set to high."
    } else {
        "Reasoning effort is set to off."
    };
    for text in std::iter::once(effort).chain(system) {
        segments.extend([
            ("<|im_start|>system\n", true),
            (text, false),
            ("<|im_end|>\n", true),
        ]);
    }
    segments.push(("<|im_start|>user\n", true));
    segments.extend(std::iter::repeat_n(
        ("<|vision_start|><|image_pad|><|vision_end|>", true),
        images,
    ));
    segments.extend([
        (user, false),
        ("<|im_end|>\n", true),
        ("<|im_start|>assistant\n", true),
        ("<think>", true),
    ]);
    if !thinking {
        segments.push(("</think>", true));
    }
    segments
}

fn encode_qwen4_segments(
    tokenizer: &Qwen4Tiktoken,
    segments: &[(&str, bool)],
) -> CliResult<Vec<u32>> {
    let mut ids = Vec::new();
    for &(text, special) in segments {
        ids.extend(tokenizer.encode_segment(text, special)?);
    }
    Ok(ids)
}

fn qwen4_prompt(
    tokenizer: &Qwen4Tiktoken,
    user: &str,
    system: Option<&str>,
    images: usize,
    thinking: bool,
) -> CliResult<(String, Vec<u32>)> {
    let segments = qwen4_prompt_segments(user, system, images, thinking);
    let prompt = segments.iter().map(|&(text, _)| text).collect();
    let ids = encode_qwen4_segments(tokenizer, &segments)?;
    Ok((prompt, ids))
}

enum ChatTemplate {
    Jinja(String, PathBuf),
    Qwen4,
    DeepSeek41,
    Inkling2,
    Ernie55(crate::ernie55_chat::ErnieChatTokenizer),
    Raw,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub presence_penalty: Option<f32>,
}

fn parse_generation_defaults(generation_config: &Value) -> GenerationDefaults {
    if generation_config["do_sample"] == Value::Bool(false) {
        return GenerationDefaults {
            temperature: Some(0.0),
            top_p: Some(1.0),
            top_k: None,
            presence_penalty: None,
        };
    }
    let temperature = generation_config["temperature"]
        .as_f64()
        .filter(|value| value.is_finite() && (0.0..=2.0).contains(value))
        .map(|value| {
            let value = value as f32;
            if value == 0.0 { 0.0 } else { value }
        });
    let top_p = generation_config["top_p"]
        .as_f64()
        .filter(|value| value.is_finite() && *value > 0.0 && *value <= 1.0)
        .map(|value| value as f32)
        .filter(|value| value.is_finite() && *value > 0.0 && *value <= 1.0);
    let top_k = generation_config["top_k"]
        .as_u64()
        .and_then(|value| u32::try_from(value).ok())
        .filter(|&value| value > 0);
    let presence_penalty = generation_config["presence_penalty"]
        .as_f64()
        .filter(|value| value.is_finite() && (-2.0..=2.0).contains(value))
        .map(|value| {
            let value = value as f32;
            if value == 0.0 { 0.0 } else { value }
        });
    GenerationDefaults {
        temperature,
        top_p,
        top_k,
        presence_penalty,
    }
}

pub struct Chat {
    pub tokenizer: ChatTokenizer,
    pub eos_token_ids: Vec<u32>,
    pub generation_defaults: GenerationDefaults,
    template: ChatTemplate,
    image_token: &'static str,
    gguf_tokens: Option<(Option<String>, String)>,
    is_deepseek41: bool,
    inkling2_ordinary: Option<Tokenizer>,
    /// DeepSeek-V4.1 text encoder without the added-token table, so prompt text never
    /// produces a control ID (`special: false` added tokens match even with special
    /// tokens off).
    deepseek41_literal: Option<Tokenizer>,
}

struct PromptCodec<'a>(&'a Chat);

impl Codec for PromptCodec<'_> {
    fn encode_text(&self, text: &str) -> Vec<u32> {
        self.0.encode_dialect_text(text).unwrap_or_default()
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.0.tokenizer.decode(ids, false).unwrap_or_default()
    }
}

#[allow(dead_code)]
fn is_deepseek41_model_type(model_type: Option<&str>) -> bool {
    matches!(
        model_type,
        Some("deepseek_v41" | "deepseek_v41_text" | "deepseek_v41_flash" | "deepseek41")
    )
}

#[allow(dead_code)]
fn is_deepseek41_template(template: &str) -> bool {
    template.contains("<｜DSML｜ calls>")
        || template.contains("｜DSML｜")
        || template.contains("<!effort=")
}

/// Copy of a Hugging Face tokenizer with no added tokens, padding or truncation, or `None`
/// when it has no added tokens. The original tokenizer keeps its table for decoding.
#[allow(dead_code)]
fn literal_tokenizer(tokenizer: &ChatTokenizer) -> CliResult<Option<Tokenizer>> {
    let ChatTokenizer::Hf(tokenizer) = tokenizer else {
        return Ok(None);
    };
    let mut json: Value = serde_json::from_str(&tokenizer.to_string(false)?)?;
    if json["added_tokens"].as_array().is_none_or(Vec::is_empty) {
        return Ok(None);
    }
    json["added_tokens"] = json!([]);
    json["padding"] = Value::Null;
    json["truncation"] = Value::Null;
    Ok(Some(Tokenizer::from_bytes(serde_json::to_vec(&json)?)?))
}

impl Chat {
    /// Render a text transcript of system, user and assistant messages for generation.
    pub fn transcript(&self, messages: &[Value], thinking: bool) -> CliResult<Vec<u32>> {
        if let ChatTemplate::Qwen4 = self.template {
            let mut ids = Vec::new();
            let mut append = |text: &str, special| -> CliResult<()> {
                ids.extend_from_slice(self.tokenizer.encode(text, special)?.get_ids());
                Ok(())
            };
            let mut off = !thinking;
            if off && !messages.iter().any(|msg| msg["role"] == "system") {
                append("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", true)?;
                off = false;
            }
            for msg in messages {
                let role = msg["role"].as_str().ok_or("Chat message needs a string role")?;
                append(&format!("<|im_start|>{role}\n"), true)?;
                if role == "assistant" {
                    append("<think>", true)?;
                    if let Some(reasoning) = msg["reasoning_content"].as_str() {
                        append(reasoning, false)?;
                    }
                    append("</think>", true)?;
                }
                let content = msg["content"].as_str().ok_or("Chat message needs string content")?;
                if role == "system" && off {
                    append(&format!("Reasoning effort is set to off.\n\n{content}"), false)?;
                    off = false;
                } else {
                    append(content, false)?;
                }
                append("<|im_end|>\n", true)?;
            }
            append("<|im_start|>assistant\n<think>", true)?;
            if !thinking {
                append("</think>", true)?;
            }
            return Ok(ids);
        }
        if self.is_deepseek41 && matches!(self.template, ChatTemplate::DeepSeek41 | ChatTemplate::Jinja(..)) {
            let rendered = render_deepseek41(messages, None, Some(thinking), None, true, true)?;
            return self.encode_deepseek41_prompt(&rendered);
        }
        let ChatTemplate::Jinja(template, path) = &self.template else {
            return Err("This chat template does not render text transcripts".into());
        };
        let rendered = self.render_jinja_messages(template, path, messages, thinking)?;
        let recognize_special = matches!(self.tokenizer, ChatTokenizer::Tiktoken(_));
        Ok(self
            .tokenizer
            .encode(&rendered, recognize_special)?
            .get_ids()
            .to_vec())
    }

    #[allow(dead_code)]
    pub fn template_source(&self) -> Option<&str> {
        match &self.template {
            ChatTemplate::Jinja(source, _) => Some(source),
            ChatTemplate::Qwen4
            | ChatTemplate::DeepSeek41
            | ChatTemplate::Inkling2
            | ChatTemplate::Ernie55(_)
            | ChatTemplate::Raw => None,
        }
    }

    #[allow(dead_code)]
    pub fn dialect_kind(&self) -> Option<DialectKind> {
        match &self.template {
            ChatTemplate::Ernie55(_) => Some(DialectKind::Ernie55),
            ChatTemplate::Inkling2 => Some(DialectKind::Inkling2),
            ChatTemplate::Qwen4 => Some(DialectKind::Qwen4),
            ChatTemplate::DeepSeek41 => Some(DialectKind::DeepSeek41),
            ChatTemplate::Jinja(src, _) => {
                if self.is_deepseek41 {
                    Some(DialectKind::DeepSeek41)
                } else if self.image_token == "<|image|>" {
                    Some(DialectKind::Glm53)
                } else {
                    DialectKind::from_template(src)
                }
            }
            ChatTemplate::Raw => None,
        }
    }

    pub fn load(model: &Path) -> CliResult<Self> {
        Self::load_with_raw(model, false)
    }

    #[allow(dead_code)]
    pub fn load_with_raw(model: &Path, raw: bool) -> CliResult<Self> {
        if gguf::is_gguf(model) {
            return Self::from_gguf_with_raw(model, &Checkpoint::open(model)?, raw);
        }
        let tokenizer_config_path = model.join("tokenizer_config.json");
        let tokenizer_config = read_optional_json(&tokenizer_config_path)?;
        let generation_config = read_optional_json(&model.join("generation_config.json"))?;
        let config = read_optional_json(&model.join("config.json"))?;
        let compat = model.join("tokenizer-compat");
        let compat_config_path = compat.join("tokenizer_config.json");
        let compat_config = read_optional_json(&compat_config_path)?;

        let root_tokenizer = model.join("tokenizer.json");
        let ranks_path = model.join("tiktoken.model");
        let is_inkling2 = Inkling2Config::recognizes(&config);
        let is_ernie55 = crate::ernie55_loader::Ernie55Config::recognizes(&config);
        let root_template = if raw {
            Some(ChatTemplate::Raw)
        } else if is_ernie55 {
            Some(ChatTemplate::Ernie55(crate::ernie55_chat::ErnieChatTokenizer::from_file(&root_tokenizer)?))
        } else if is_inkling2 {
            Some(ChatTemplate::Inkling2)
        } else {
            load_template(&tokenizer_config_path, &tokenizer_config)?
        };
        let qwen4 = tokenizer_config["tokenizer_class"] == "Qwen4Tokenizer";
        let has_hf = root_tokenizer.try_exists()?;
        let native = (!has_hf || qwen4 && root_template.is_none()) && ranks_path.try_exists()?;
        let tokenizer = if native {
            let reader = BufReader::new(fs::File::open(&ranks_path)?);
            ChatTokenizer::Tiktoken(
                Qwen4Tiktoken::from_reader(reader, &tokenizer_config, QWEN4_BASE_TOKENS)
                    .map_err(|error| format!("Load {}: {error}", ranks_path.display()))?,
            )
        } else {
            let compat_tokenizer = compat.join("tokenizer.json");
            let path = if has_hf {
                root_tokenizer
            } else if compat_tokenizer.try_exists()? {
                compat_tokenizer
            } else {
                return Err(format!(
                    "Missing {} in checkpoint directory {}",
                    root_tokenizer.display(),
                    model.display()
                )
                .into());
            };
            ChatTokenizer::Hf(
                Tokenizer::from_file(&path)
                    .map_err(|error| format!("Load {}: {error}", path.display()))?,
            )
        };
        let is_deepseek41_cfg = is_deepseek41_model_type(config["model_type"].as_str())
            || is_deepseek41_model_type(config["text_config"]["model_type"].as_str());
        let template = match root_template {
            Some(template) => template,
            None if native && qwen4 => ChatTemplate::Qwen4,
            None if is_deepseek41_cfg => ChatTemplate::DeepSeek41,
            None => load_template(&compat_config_path, &compat_config)?
                .ok_or_else(|| format!("No chat template in {} (pass --raw for raw completion)", model.display()))?,
        };
        let is_deepseek41 = is_deepseek41_cfg
            || matches!(
                &template,
                ChatTemplate::Jinja(src, _) if is_deepseek41_template(src)
            );
        let eos_token_ids = eos_token_ids(
            &generation_config,
            &config,
            [&tokenizer_config, &compat_config],
            &tokenizer,
        )?;

        if is_ernie55 && !raw {
            ControlIds::resolve(DialectKind::Ernie55, |token| tokenizer.token_to_id(token), &eos_token_ids)?;
        }
        let inkling2_ordinary = match &tokenizer {
            ChatTokenizer::Hf(tokenizer) if is_inkling2 && !raw => {
                let mut ordinary = tokenizer.clone();
                ordinary.set_encode_special_tokens(true);
                Some(ordinary)
            }
            _ if is_inkling2 => return Err("Inkling 2 requires its Hugging Face tokenizer".into()),
            _ => None,
        };
        let generation_defaults = parse_generation_defaults(&generation_config);
        let deepseek41_literal = if is_deepseek41 && !raw { literal_tokenizer(&tokenizer)? } else { None };
        Ok(Self {
            tokenizer,
            eos_token_ids,
            generation_defaults,
            template,
            gguf_tokens: None,
            image_token: if is_deepseek41 {
                "<｜deepseek_image｜>"
            } else if config["model_type"] == "glm5_next" {
                "<|image|>"
            } else {
                "<|image_pad|>"
            },
            is_deepseek41,
            inkling2_ordinary,
            deepseek41_literal,
        })
    }

    #[allow(dead_code)]
    pub fn from_gguf(path: &Path, checkpoint: &Checkpoint) -> CliResult<Self> {
        Self::from_gguf_with_raw(path, checkpoint, false)
    }

    #[allow(dead_code)]
    pub fn from_gguf_with_raw(path: &Path, checkpoint: &Checkpoint, raw: bool) -> CliResult<Self> {
        let tokens = checkpoint.strings("tokenizer.ggml.tokens")?;
        let tokenizer = ChatTokenizer::from_gguf(checkpoint, &tokens)?;
        let is_deepseek41_cfg = is_deepseek41_model_type(Some(checkpoint.architecture()));
        let template = if raw {
            ChatTemplate::Raw
        } else {
            match checkpoint.get("tokenizer.chat_template").as_str() {
                Some(template) => ChatTemplate::Jinja(template.to_owned(), path.to_owned()),
                None if matches!(tokenizer, ChatTokenizer::Tiktoken(_)) => ChatTemplate::Qwen4,
                None if is_deepseek41_cfg => ChatTemplate::DeepSeek41,
                None => return Err("GGUF has no embedded chat template (pass --raw for raw completion)".into()),
            }
        };
        let is_deepseek41 = is_deepseek41_cfg
            || matches!(
                &template,
                ChatTemplate::Jinja(src, _) if is_deepseek41_template(src)
            );
        let eos_token_ids = checkpoint.eos_ids()?;
        let bos_id = checkpoint.get("tokenizer.ggml.bos_token_id").as_u64();
        let bos = bos_id.and_then(|id| tokens.get(id as usize)).map(|token| token.to_string());
        let eos = tokens[eos_token_ids[0] as usize].to_owned();
        let deepseek41_literal = if is_deepseek41 && !raw { literal_tokenizer(&tokenizer)? } else { None };
        Ok(Self {
            tokenizer,
            eos_token_ids,
            generation_defaults: GenerationDefaults::default(),
            template,
            gguf_tokens: Some((bos, eos)),
            image_token: if is_deepseek41 {
                "<｜deepseek_image｜>"
            } else if checkpoint.is_glm() {
                "<|image|>"
            } else {
                "<|image_pad|>"
            },
            is_deepseek41,
            inkling2_ordinary: None,
            deepseek41_literal,
        })
    }

    /// Encode prompt payloads with the tokenizer's dedicated control IDs disabled for Inkling 2
    /// and DeepSeek-V4.1.
    pub fn encode_dialect_text(&self, text: &str) -> CliResult<Vec<u32>> {
        if let ChatTemplate::Ernie55(tokenizer) = &self.template {
            return Ok(tokenizer.encode_text(text)?);
        }
        if let Some(tokenizer) = self.inkling2_ordinary.as_ref().or(self.deepseek41_literal.as_ref()) {
            return Ok(tokenizer.encode(text, false)?.get_ids().to_vec());
        }
        Ok(self.tokenizer.encode(text, false)?.get_ids().to_vec())
    }

    /// Encode a rendered DeepSeek-V4.1 prompt: control spans become their IDs and the text
    /// between them encodes as ordinary text.
    pub fn encode_deepseek41_prompt(&self, prompt: &Ds41Prompt) -> CliResult<Vec<u32>> {
        let mut ids = Vec::new();
        let mut cursor = 0;
        for &(start, end) in &prompt.special_spans {
            if start > cursor {
                ids.extend(self.encode_dialect_text(&prompt.text[cursor..start])?);
            }
            let token = &prompt.text[start..end];
            ids.push(
                self.tokenizer
                    .token_to_id(token)
                    .ok_or_else(|| format!("Tokenizer does not define control token {token}"))?,
            );
            cursor = end;
        }
        if cursor < prompt.text.len() {
            ids.extend(self.encode_dialect_text(&prompt.text[cursor..])?);
        }
        Ok(ids)
    }

    #[allow(dead_code)]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos_token_ids.contains(&token)
    }

    #[allow(dead_code)]
    pub fn eos_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    pub fn prompt(
        &self,
        user: &str,
        system: Option<&str>,
        image_count: usize,
        thinking: bool,
    ) -> CliResult<(String, Vec<u32>)> {
        self.prompt_with_effort(user, system, image_count, Some(thinking), None)
    }

    #[allow(dead_code)]
    pub fn prompt_with_effort(
        &self,
        user: &str,
        system: Option<&str>,
        image_count: usize,
        thinking: Option<bool>,
        reasoning_effort: Option<&str>,
    ) -> CliResult<(String, Vec<u32>)> {
        let (prompt, tokens) = match &self.template {
            ChatTemplate::Ernie55(tokenizer) => {
                if image_count != 0 {
                    return Err("ERNIE 5.5 accepts text prompts only".into());
                }
                let kind = DialectKind::Ernie55;
                let ids = ControlIds::resolve(kind, |token| self.tokenizer.token_to_id(token), &self.eos_token_ids)?;
                let dialect = Dialect::new(kind, ids)?;
                let mut history = Vec::new();
                if let Some(text) = system {
                    history.push(HistoryItem::System(text.into()));
                }
                history.push(HistoryItem::User(user.into()));
                let options = RenderOptions { thinking: thinking != Some(false), ..Default::default() };
                let rendered = dialect.render_ernie55(&history, &options, reasoning_effort, None)?;
                (rendered.text(), tokenizer.encode(&rendered)?)
            }
            ChatTemplate::Inkling2 => {
                if image_count != 0 {
                    return Err("Inkling 2 accepts text prompts only".into());
                }
                let kind = DialectKind::Inkling2;
                let ids = ControlIds::resolve(kind, |token| self.tokenizer.token_to_id(token), &self.eos_token_ids)?;
                let dialect = Dialect::new(kind, ids)?;
                let mut history = Vec::new();
                if let Some(text) = system {
                    history.push(HistoryItem::System(text.into()));
                }
                history.push(HistoryItem::User(user.into()));
                let effort = if thinking == Some(false) { Some("none") } else { reasoning_effort };
                let options = RenderOptions { thinking: thinking != Some(false), ..RenderOptions::default() };
                let plan = dialect.assemble_with_effort(&history, &options, effort, &PromptCodec(self))?;
                (self.tokenizer.decode(&plan.ids, false)?, plan.ids)
            }
            ChatTemplate::DeepSeek41 | ChatTemplate::Jinja(..) if self.is_deepseek41 => {
                let mut messages = Vec::new();
                if let Some(system) = system {
                    messages.push(json!({ "role": "system", "content": system }));
                }
                let content = if image_count == 0 {
                    json!(user)
                } else {
                    let mut parts = vec![json!({ "type": "image" }); image_count];
                    parts.push(json!({ "type": "text", "text": user }));
                    json!(parts)
                };
                messages.push(json!({ "role": "user", "content": content }));
                let effort = reasoning_effort.map(|s| json!(s));
                let prompt = render_deepseek41(&messages, None, thinking, effort.as_ref(), true, true)?;
                let tokens = self.encode_deepseek41_prompt(&prompt)?;
                (prompt.text, tokens)
            }
            ChatTemplate::DeepSeek41 => unreachable!("the built-in DeepSeek-V4.1 template implies its checkpoint"),
            ChatTemplate::Jinja(template, path) => {
                let prompt = self.render_jinja(
                    template,
                    path,
                    user,
                    system,
                    image_count,
                    thinking.unwrap_or(true),
                )?;
                let tokens = self.encode_jinja_prompt(
                    &prompt,
                    user,
                    system,
                    image_count,
                    thinking.unwrap_or(true),
                )?;
                (prompt, tokens)
            }
            ChatTemplate::Qwen4 => {
                let ChatTokenizer::Tiktoken(tokenizer) = &self.tokenizer else {
                    unreachable!("native Qwen4 template requires its tiktoken vocabulary");
                };
                qwen4_prompt(tokenizer, user, system, image_count, thinking.unwrap_or(true))?
            }
            ChatTemplate::Raw => {
                if image_count != 0 {
                    return Err("--raw accepts text prompts only".into());
                }
                if system.is_some() {
                    return Err("--raw cannot be combined with --system".into());
                }
                let encoded = self.tokenizer.encode(user, false)?;
                let tokens = match encoded {
                    EncodedIds::Tiktoken(ids) => ids,
                    hf => hf.get_ids().to_vec(),
                };
                (user.to_owned(), tokens)
            }
        };
        if tokens.is_empty() {
            return Err("The chat template returned an empty prompt".into());
        }
        if image_count != 0 {
            let image_token_id = self
                .tokenizer
                .token_to_id(self.image_token)
                .ok_or("Tokenizer has no checkpoint image token")?;
            let placeholders = tokens.iter().filter(|&&id| id == image_token_id).count();
            if placeholders != image_count {
                return Err(format!(
                    "Chat template produced {placeholders} image placeholders for {image_count} images"
                ).into());
            }
        }
        Ok((prompt, tokens))
    }

    fn encode_jinja_prompt(
        &self,
        prompt: &str,
        user: &str,
        system: Option<&str>,
        image_count: usize,
        thinking: bool,
    ) -> CliResult<Vec<u32>> {
        match &self.tokenizer {
            ChatTokenizer::Hf(tokenizer) => Ok(tokenizer.encode(prompt, false)?.get_ids().to_vec()),
            ChatTokenizer::Tiktoken(tokenizer) => {
                // Recover the native control boundaries only when every rendered byte matches.
                let segments = qwen4_prompt_segments(user, system, image_count, thinking);
                let suffix = segments
                    .iter()
                    .try_fold(prompt, |rest, &(text, _)| rest.strip_prefix(text));
                if suffix == Some("") {
                    return encode_qwen4_segments(tokenizer, &segments);
                }
                tokenizer.encode_segment(prompt, true)
            }
        }
    }

    fn render_jinja(
        &self,
        template: &str,
        path: &Path,
        user: &str,
        system: Option<&str>,
        image_count: usize,
        thinking: bool,
    ) -> CliResult<String> {
        let mut messages = Vec::new();
        if let Some(system) = system {
            messages.push(json!({ "role": "system", "content": system }));
        }
        let content = if image_count == 0 {
            json!(user)
        } else {
            let mut parts = vec![json!({ "type": "image" }); image_count];
            parts.push(json!({ "type": "text", "text": user }));
            json!(parts)
        };
        messages.push(json!({ "role": "user", "content": content }));

        self.render_jinja_messages(template, path, &messages, thinking)
    }

    fn render_jinja_messages(
        &self, template: &str, path: &Path, messages: &[Value], thinking: bool,
    ) -> CliResult<String> {
        let mut environment = Environment::new();
        environment.set_auto_escape_callback(|_| AutoEscape::None);
        environment.set_trim_blocks(true);
        environment.set_lstrip_blocks(true);
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_function("raise_exception", |message: String| {
            Err::<String, _>(minijinja::Error::new(ErrorKind::InvalidOperation, message))
        });

        let name = path.to_string_lossy();
        let normalized = normalize_jinja_generation_tags(template);
        environment.add_template(&name, &normalized)?;
        let template = environment.get_template(&name)?;

        let context = context! {
            messages => messages,
            add_generation_prompt => true,
            add_vision_id => false,
            enable_thinking => thinking,
        };
        Ok(if let Some((bos_token, eos_token)) = &self.gguf_tokens {
            template.render(context! { bos_token, eos_token, ..context })?
        } else {
            template.render(context)?
        })
    }
}

#[allow(dead_code)]
const DS41_IMG: &str = "<｜deepseek_image｜>";

/// A rendered DeepSeek-V4.1 prompt and the byte spans of its control tokens. Text outside the
/// spans encodes as ordinary text, so control spellings that callers supply never become IDs.
#[allow(dead_code)]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ds41Prompt {
    pub text: String,
    pub special_spans: Vec<(usize, usize)>,
}

#[allow(dead_code)]
impl Ds41Prompt {
    fn push_text(&mut self, text: &str) {
        self.text.push_str(text);
    }

    fn push_special(&mut self, token: &str) {
        let start = self.text.len();
        self.text.push_str(token);
        self.special_spans.push((start, self.text.len()));
    }

    /// Assistant text keeps the grounding markers the model may generate.
    fn push_assistant_text(&mut self, text: &str) {
        crate::dialect::split_deepseek41_grounding(text, |piece, marker| match marker {
            Some(_) => self.push_special(piece),
            None => self.push_text(piece),
        });
    }

    fn push_prompt(&mut self, prompt: &Ds41Prompt, assistant: bool) {
        let mut cursor = 0;
        for &(start, end) in &prompt.special_spans {
            self.push_plain(&prompt.text[cursor..start], assistant);
            self.push_special(&prompt.text[start..end]);
            cursor = end;
        }
        self.push_plain(&prompt.text[cursor..], assistant);
    }

    fn push_plain(&mut self, text: &str, assistant: bool) {
        if assistant {
            self.push_assistant_text(text);
        } else {
            self.push_text(text);
        }
    }

    /// Template text whose `｜DSML｜`, `<think>` and `</think>` spellings are control tokens.
    fn push_template(&mut self, text: &str) {
        let mut rest = text;
        while !rest.is_empty() {
            let next = ["｜DSML｜", "<think>", "</think>"]
                .into_iter()
                .filter_map(|token| rest.find(token).map(|at| (at, token)))
                .min_by_key(|&(at, _)| at);
            let Some((at, token)) = next else {
                self.push_text(rest);
                break;
            };
            self.push_text(&rest[..at]);
            self.push_special(token);
            rest = &rest[at + token.len()..];
        }
    }

    fn join(parts: Vec<Ds41Prompt>, separator: &str) -> Ds41Prompt {
        let mut out = Ds41Prompt::default();
        for (i, part) in parts.iter().enumerate() {
            if i > 0 {
                out.push_text(separator);
            }
            out.push_prompt(part, false);
        }
        out
    }
}

#[allow(dead_code)]
fn ds41_image_text_error() -> Box<dyn Error + Send + Sync> {
    format!("Text block contains image placeholder {DS41_IMG}. Images should be separate content blocks.").into()
}

/// Text of the text and image blocks, joined by blank lines. Other block types are dropped.
#[allow(dead_code)]
fn ds41_joined_text(blocks: &[Value]) -> CliResult<Ds41Prompt> {
    let mut parts = Vec::new();
    for block in blocks {
        match block["type"].as_str() {
            Some("text") => {
                let text = block["text"].as_str().unwrap_or("");
                if text.contains(DS41_IMG) {
                    return Err(ds41_image_text_error());
                }
                let mut part = Ds41Prompt::default();
                part.push_text(text);
                parts.push(part);
            }
            Some("image" | "image_url") => {
                let mut part = Ds41Prompt::default();
                part.push_special(DS41_IMG);
                parts.push(part);
            }
            _ => {}
        }
    }
    Ok(Ds41Prompt::join(parts, "\n\n"))
}

#[allow(dead_code)]
fn ds41_qualified_name(name: &str, ns: Option<&Value>) -> CliResult<String> {
    let mut ns_str = ns.and_then(|v| {
        if v.is_object() {
            v["name"].as_str()
        } else {
            v.as_str()
        }
    });
    let mut tool_name = name;
    if let Some((prefix, rest)) = name.split_once("::") {
        if let Some(explicit) = ns_str
            && explicit != prefix
        {
            return Err(format!("Conflicting tool namespaces: {explicit} != {prefix}").into());
        }
        ns_str = Some(prefix);
        tool_name = rest;
    }
    if tool_name.contains("::") {
        return Err(format!("Tool name must not contain '::': {tool_name}").into());
    }
    if let Some(ns_val) = ns_str
        && ns_val.contains("::")
    {
        return Err(format!("Tool namespace must not contain '::': {ns_val}").into());
    }
    Ok(match ns_str {
        None => tool_name.to_owned(),
        Some(ns_val) => format!("{ns_val}::{tool_name}"),
    })
}

#[allow(dead_code)]
fn ds41_render_tools(out: &mut Ds41Prompt, tools: &[Value]) -> CliResult<()> {
    let mut schemas = Vec::with_capacity(tools.len());
    for tool in tools {
        let fn_obj = tool.get("function").unwrap_or(tool);
        let ns = tool.get("namespace").filter(|v| !v.is_null()).or_else(|| fn_obj.get("namespace"));
        let mut schema = serde_json::Map::new();
        if let Some(map) = fn_obj.as_object() {
            for (k, v) in map {
                if k != "namespace" {
                    schema.insert(k.clone(), v.clone());
                }
            }
        }
        let raw_name = fn_obj["name"].as_str().unwrap_or("");
        schema.insert("name".into(), Value::String(ds41_qualified_name(raw_name, ns)?));
        if let Some(desc) = ns.and_then(|v| v.as_object()).and_then(|m| m.get("description")).and_then(Value::as_str)
            && !desc.is_empty()
        {
            let fn_desc = fn_obj["description"].as_str().unwrap_or("");
            schema.insert("description".into(), Value::String(format!("{desc}\n{fn_desc}")));
        }
        schemas.push(crate::dialect::template_json(&Value::Object(schema)));
    }
    out.push_template(crate::dialect::DEEPSEEK41_TOOLS_HEAD);
    out.push_text(&schemas.join("\n"));
    out.push_text("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    Ok(())
}

/// Tool call arguments as an object. JSON strings, including double-encoded ones, are
/// decoded first. Anything else is wrapped as `{"arguments": value}`.
#[allow(dead_code)]
fn ds41_call_arguments(raw: &Value) -> serde_json::Map<String, Value> {
    let mut value = raw.clone();
    for _ in 0..2 {
        let Some(text) = value.as_str() else { break };
        match serde_json::from_str::<Value>(text) {
            Ok(decoded) => value = decoded,
            Err(_) => break,
        }
    }
    match value {
        Value::Object(map) => map,
        _ => serde_json::Map::from_iter([("arguments".to_owned(), raw.clone())]),
    }
}

/// Render a DeepSeek-V4.1 conversation the way the `1214` chat template and encoder do.
#[allow(dead_code)]
pub fn render_deepseek41(
    messages: &[Value],
    tools: Option<&[Value]>,
    thinking: Option<bool>,
    reasoning_effort: Option<&Value>,
    drop_thinking: bool,
    add_generation_prompt: bool,
) -> CliResult<Ds41Prompt> {
    let effort = match reasoning_effort {
        None | Some(Value::Null) => json!("high"),
        Some(v) => v.clone(),
    };
    let budget: u8 = if let Some(s) = effort.as_str() {
        match s {
            "none" | "medium" | "high" | "xhigh" => 75,
            "minimal" | "low" => 50,
            "max" => 100,
            other => {
                return Err(format!(
                    "Invalid reasoning effort: {other}, should be int within [1,100] or one of \"low\", \"high\", \"max\""
                ).into());
            }
        }
    } else if let Some(n) = effort.as_i64()
        && (1..=100).contains(&n)
    {
        n as u8
    } else {
        return Err(format!(
            "Invalid reasoning effort: {effort}, should be int within [1,100] or one of \"low\", \"high\", \"max\""
        ).into());
    };
    let thinking_mode = match thinking {
        Some(flag) => flag,
        None => effort.as_str() != Some("none"),
    };

    // 1. Merge tool results and consecutive user turns into user messages with content_blocks.
    let mut merged: Vec<Value> = Vec::new();
    for msg in messages {
        let role = msg["role"].as_str().unwrap_or("");
        let mut content = msg.get("content").cloned().unwrap_or(Value::Null);
        if role == "user" && !msg["content_blocks"].is_null() {
            content = msg["content_blocks"].clone();
        } else if role == "tool"
            && msg["content_blocks"].as_array().is_some_and(|a| !a.is_empty())
            && !content.is_string()
        {
            content = msg["content_blocks"].clone();
        }
        if let Some(s) = content.as_str()
            && s.contains(DS41_IMG)
        {
            return Err(format!(
                "Message content contains image special token {DS41_IMG}. Images should be provided as image content blocks."
            ).into());
        }
        let rc = msg.get("reasoning_content").filter(|v| !v.is_null()).or_else(|| msg.get("thinking").filter(|v| !v.is_null()));
        if let Some(s) = rc.and_then(Value::as_str)
            && s.contains(DS41_IMG)
        {
            return Err(format!("reasoning_content contains image special token {DS41_IMG}").into());
        }

        if role == "tool" {
            let block_content = if content.is_array() {
                content
            } else {
                json!(content.as_str().unwrap_or(""))
            };
            let tblock = json!({
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"].as_str().unwrap_or(""),
                "content": block_content,
            });
            let can_append = merged.last().is_some_and(|prev| prev["role"] == "user");
            if can_append {
                let prev = merged.last_mut().unwrap();
                prev["content_blocks"].as_array_mut().unwrap().push(tblock);
            } else {
                merged.push(json!({ "role": "user", "content_blocks": [tblock] }));
            }
        } else if role == "user" {
            let blocks: Vec<Value> = if let Some(arr) = content.as_array() {
                arr.clone()
            } else {
                vec![json!({ "type": "text", "text": content.as_str().unwrap_or("") })]
            };
            let can_append = merged.last().is_some_and(|prev| prev["role"] == "user" && prev["task"].is_null());
            if can_append {
                let prev = merged.last_mut().unwrap();
                prev["content_blocks"].as_array_mut().unwrap().extend(blocks);
            } else {
                let mut m = msg.clone();
                m["content_blocks"] = Value::Array(blocks);
                merged.push(m);
            }
        } else {
            merged.push(msg.clone());
        }
    }

    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        if merged.first().is_some_and(|m| m["role"] == "system") {
            let first = &mut merged[0];
            if first["tools"].as_array().is_none_or(Vec::is_empty) {
                first["tools"] = Value::Array(tool_list.to_vec());
            }
        } else {
            merged.insert(0, json!({ "role": "system", "content": "", "tools": tool_list }));
        }
    }

    // 2. Reorder tool results to match the preceding assistant turn's tool_calls[i].id order.
    let mut ordered_msgs: Vec<Value> = Vec::with_capacity(merged.len());
    let mut last_ids: Vec<String> = Vec::new();
    for mut m in merged {
        let role = m["role"].as_str().unwrap_or("");
        if role == "assistant"
            && let Some(tcs) = m["tool_calls"].as_array()
            && !tcs.is_empty()
        {
            last_ids = tcs
                .iter()
                .map(|tc| {
                    tc["id"]
                        .as_str()
                        .or_else(|| tc["function"]["id"].as_str())
                        .unwrap_or("")
                        .to_owned()
                })
                .collect();
            ordered_msgs.push(m);
        } else if role == "user"
            && let Some(blocks) = m["content_blocks"].as_array()
            && !blocks.is_empty()
        {
            let mut trs: Vec<(usize, Value)> = Vec::new();
            for b in blocks {
                if b["type"] == "tool_result" {
                    let use_id = b["tool_use_id"].as_str().unwrap_or("");
                    let order = last_ids
                        .iter()
                        .position(|id| !id.is_empty() && id == use_id)
                        .unwrap_or(0);
                    trs.push((order, b.clone()));
                }
            }
            if trs.len() > 1 {
                trs.sort_by_key(|(ord, _)| *ord);
                let mut tr_iter = trs.into_iter().map(|(_, b)| b);
                let rebuilt: Vec<Value> = blocks
                    .iter()
                    .map(|b| {
                        if b["type"] == "tool_result" {
                            tr_iter.next().unwrap()
                        } else {
                            b.clone()
                        }
                    })
                    .collect();
                m["content_blocks"] = Value::Array(rebuilt);
            }
            ordered_msgs.push(m);
        } else {
            ordered_msgs.push(m);
        }
    }

    // 3. Find last real user turn (tool_result-only user turns do not advance last_user).
    let mut last_user: isize = -1;
    let mut has_tools = false;
    for (idx, m) in ordered_msgs.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or("");
        let starts_turn = if role == "system" && idx > 0 {
            true
        } else if role == "user" {
            match m["content_blocks"].as_array() {
                None => true,
                Some(blocks) if blocks.is_empty() => true,
                Some(blocks) => blocks
                    .iter()
                    .any(|b| matches!(b["type"].as_str(), Some("text" | "image" | "image_url"))),
            }
        } else {
            false
        };
        if starts_turn {
            last_user = idx as isize;
        }
        if m["tools"].as_array().is_some_and(|t| !t.is_empty()) {
            has_tools = true;
        }
    }
    let effective_drop = drop_thinking && !has_tools;

    // 4. Render prompt with single BOS.
    let mut out = Ds41Prompt::default();
    out.push_special("<｜begin▁of▁sentence｜>");
    for (idx, m) in ordered_msgs.iter().enumerate() {
        let role = m["role"].as_str().unwrap_or("");
        let mut content_value = &m["content"];
        if role != "user"
            && !content_value.is_string()
            && m["content_blocks"].as_array().is_some_and(|a| !a.is_empty())
        {
            content_value = &m["content_blocks"];
        }
        let content = if let Some(arr) = content_value.as_array() {
            ds41_joined_text(arr)?
        } else {
            let mut text = Ds41Prompt::default();
            text.push_text(content_value.as_str().unwrap_or(""));
            text
        };

        if idx == 0 {
            if thinking_mode || role == "system" {
                out.push_special("<｜System｜>");
            }
            if thinking_mode {
                out.push_text(&format!(
                    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
                ));
            }
        }

        match role {
            "system" => {
                if idx > 0 {
                    out.push_special("<｜System｜>");
                }
                out.push_prompt(&content, false);
                if let Some(tlist) = m["tools"].as_array().filter(|t| !t.is_empty()) {
                    out.push_text("\n\n");
                    ds41_render_tools(&mut out, tlist)?;
                }
                if !m["response_format"].is_null() {
                    out.push_text("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    out.push_text(&crate::dialect::template_json(&m["response_format"]));
                }
            }
            "user" => {
                out.push_special("<｜User｜>");
                let mut parts = Vec::new();
                if let Some(blocks) = m["content_blocks"].as_array() {
                    for b in blocks {
                        let mut part = Ds41Prompt::default();
                        match b["type"].as_str().unwrap_or("") {
                            "text" => {
                                let text = b["text"].as_str().unwrap_or("");
                                if text.contains(DS41_IMG) {
                                    return Err(ds41_image_text_error());
                                }
                                part.push_text(text);
                            }
                            "image" | "image_url" => part.push_special(DS41_IMG),
                            "tool_result" => {
                                part.push_text("<tool_result>");
                                if let Some(arr) = b["content"].as_array() {
                                    let mut sub = Vec::new();
                                    for s in arr {
                                        let mut piece = Ds41Prompt::default();
                                        match s["type"].as_str().unwrap_or("") {
                                            "text" => {
                                                let text = s["text"].as_str().unwrap_or("");
                                                if text.contains(DS41_IMG) {
                                                    return Err(ds41_image_text_error());
                                                }
                                                piece.push_text(text);
                                            }
                                            "image" | "image_url" => piece.push_special(DS41_IMG),
                                            other => piece.push_text(&format!("[Unsupported {other}]")),
                                        }
                                        sub.push(piece);
                                    }
                                    part.push_prompt(&Ds41Prompt::join(sub, "\n\n"), false);
                                } else {
                                    let text = b["content"].as_str().unwrap_or("");
                                    if text.contains(DS41_IMG) {
                                        return Err(ds41_image_text_error());
                                    }
                                    part.push_text(text);
                                }
                                part.push_text("</tool_result>");
                            }
                            other => part.push_text(&format!("[Unsupported {other}]")),
                        }
                        parts.push(part);
                    }
                }
                out.push_prompt(&Ds41Prompt::join(parts, "\n\n"), false);
            }
            "latest_reminder" => {
                out.push_special("<｜latest_reminder｜>");
                out.push_prompt(&content, false);
            }
            "assistant" => {
                let prev_has_task = idx > 0 && !ordered_msgs[idx - 1]["task"].is_null();
                if thinking_mode && !prev_has_task && (!effective_drop || idx as isize > last_user) {
                    let rc = m
                        .get("reasoning_content")
                        .filter(|v| !v.is_null())
                        .or_else(|| m.get("thinking").filter(|v| !v.is_null()))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    out.push_assistant_text(rc);
                    out.push_special("</think>");
                }
                out.push_prompt(&content, true);
                if let Some(tcs) = m["tool_calls"].as_array().filter(|t| !t.is_empty()) {
                    out.push_template("\n\n<｜DSML｜ calls>\n");
                    for (i, tc) in tcs.iter().enumerate() {
                        if i > 0 {
                            out.push_text("\n");
                        }
                        let fn_obj = &tc["function"];
                        let ns = tc
                            .get("namespace")
                            .filter(|v| !v.is_null())
                            .or_else(|| fn_obj.get("namespace"));
                        let name = ds41_qualified_name(fn_obj["name"].as_str().unwrap_or(""), ns)?;
                        out.push_template("<｜DSML｜ invoke name=\"");
                        out.push_text(&name);
                        out.push_text("\">\n");
                        for (j, (k, v)) in ds41_call_arguments(&fn_obj["arguments"]).iter().enumerate() {
                            if j > 0 {
                                out.push_text("\n");
                            }
                            let (is_str, val) = match v {
                                Value::String(s) => ("true", s.clone()),
                                other => ("false", crate::dialect::template_json(other)),
                            };
                            out.push_template("<｜DSML｜ parameter name=\"");
                            out.push_assistant_text(k);
                            out.push_text(&format!("\" string=\"{is_str}\">"));
                            out.push_assistant_text(&val);
                            out.push_template("</｜DSML｜ parameter>");
                        }
                        out.push_template("\n</｜DSML｜ invoke>");
                    }
                    out.push_template("\n</｜DSML｜ calls>");
                }
                if !m["wo_eos"].as_bool().unwrap_or(false) {
                    out.push_special("<｜end▁of▁sentence｜>");
                }
            }
            other => return Err(format!("Unknown role: {other}").into()),
        }

        let is_last = idx + 1 == ordered_msgs.len();
        let next_is_assistant = !is_last
            && matches!(
                ordered_msgs[idx + 1]["role"].as_str(),
                Some("assistant" | "latest_reminder")
            );
        if is_last || next_is_assistant {
            if let Some(task) = m["task"].as_str() {
                let task_token = match task {
                    "action" => "<｜action｜>",
                    "query" => "<｜query｜>",
                    "authority" => "<｜authority｜>",
                    "domain" => "<｜domain｜>",
                    "title" => "<｜title｜>",
                    "read_url" => "<｜read_url｜>",
                    other => return Err(format!("Invalid task: '{other}'").into()),
                };
                if task == "action" {
                    out.push_special("<｜Assistant｜>");
                    out.push_special(if thinking_mode { "<think>" } else { "</think>" });
                }
                out.push_special(task_token);
            } else if (role == "user" || (role == "system" && idx > 0))
                && (add_generation_prompt || !is_last)
            {
                out.push_special("<｜Assistant｜>");
                if thinking_mode && (!effective_drop || idx as isize >= last_user) {
                    out.push_special("<think>");
                } else {
                    out.push_special("</think>");
                }
            }
        }
    }
    Ok(out)
}

fn normalize_jinja_generation_tags(template: &str) -> std::borrow::Cow<'_, str> {
    if !template.contains("generation") {
        return std::borrow::Cow::Borrowed(template);
    }
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find("{%") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        let Some(close) = after_open.find("%}") else {
            out.push_str(&rest[open..]);
            rest = "";
            break;
        };
        let inner = &after_open[..close];
        let (lead, body) = match inner.as_bytes().first() {
            Some(b'-' | b'+') => (&inner[..1], &inner[1..]),
            _ => ("", inner),
        };
        let (body, trail) = match body.as_bytes().last() {
            Some(b'-' | b'+') => (&body[..body.len() - 1], &body[body.len() - 1..]),
            _ => (body, ""),
        };
        match body.trim() {
            "generation" => {
                out.push_str("{%");
                out.push_str(lead);
                out.push_str(" if true ");
                out.push_str(trail);
                out.push_str("%}");
            }
            "endgeneration" => {
                out.push_str("{%");
                out.push_str(lead);
                out.push_str(" endif ");
                out.push_str(trail);
                out.push_str("%}");
            }
            _ => {
                out.push_str(&rest[open..open + 2 + close + 2]);
            }
        }
        rest = &after_open[close + 2..];
    }
    out.push_str(rest);
    std::borrow::Cow::Owned(out)
}

fn read_optional_json(path: &Path) -> CliResult<Value> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes)
            .map_err(|error| format!("Parse {}: {error}", path.display()).into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Value::Null),
        Err(error) => Err(format!("Read {}: {error}", path.display()).into()),
    }
}

fn load_template(path: &Path, config: &Value) -> CliResult<Option<ChatTemplate>> {
    let template_path = path.with_file_name("chat_template.jinja");
    match fs::read_to_string(&template_path) {
        Ok(template) => return Ok(Some(ChatTemplate::Jinja(template, template_path))),
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Read {}: {error}", template_path.display()).into()),
    }
    Ok(config["chat_template"]
        .as_str()
        .map(|template| ChatTemplate::Jinja(template.to_owned(), path.to_owned())))
}

fn eos_token_ids(
    generation_config: &Value,
    config: &Value,
    tokenizer_configs: [&Value; 2],
    tokenizer: &ChatTokenizer,
) -> CliResult<Vec<u32>> {
    let mut stop = Vec::new();
    for source in [generation_config, config, &config["text_config"]] {
        let ids = &source["eos_token_id"];
        if ids.is_null() {
            continue;
        }
        let ids = if ids.is_array() {
            serde_json::from_value::<Vec<u32>>(ids.clone())?
        } else {
            vec![serde_json::from_value::<u32>(ids.clone())?]
        };
        for id in ids {
            if !stop.contains(&id) {
                stop.push(id);
            }
        }
        if !stop.is_empty() && config["model_type"] != "qwen4_moe" {
            break;
        }
    }
    if !stop.is_empty() {
        return Ok(stop);
    }

    let id = tokenizer_configs
        .into_iter()
        .find_map(|config| {
            let eos = &config["eos_token"];
            eos.as_str()
                .or_else(|| eos["content"].as_str())
                .and_then(|token| tokenizer.token_to_id(token))
        })
        .ok_or("Checkpoint has no EOS token ID")?;
    Ok(vec![id])
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::models::wordlevel::WordLevel;

    fn fixture_tokenizer() -> Qwen4Tiktoken {
        fixture_tokenizer_with_last_merge("YmM=")
    }

    fn fixture_tokenizer_with_last_merge(last_merge: &str) -> Qwen4Tiktoken {
        let digits = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut fixture = String::new();
        for byte in 0..=u8::MAX {
            use std::fmt::Write;
            let a = digits[(byte >> 2) as usize] as char;
            let b = digits[((byte & 3) << 4) as usize] as char;
            writeln!(fixture, "{a}{b}== {byte}").unwrap();
        }
        fixture.push_str("w6k= 256\nYWJj 257\nYWI= 258\n");
        fixture.push_str(last_merge);
        fixture.push_str(" 259\n");
        let config = json!({
            "added_tokens_decoder": {
                "260": {"content": "<|im_start|>"},
                "261": {"content": "<|im_end|>"},
                "262": {"content": "<think>"},
                "263": {"content": "</think>"},
                "264": {"content": "<|vision_start|>"},
                "265": {"content": "<|image_pad|>"},
                "266": {"content": "<|vision_end|>"}
            }
        });
        Qwen4Tiktoken::from_reader(fixture.as_bytes(), &config, 260).unwrap()
    }

    #[test]
    fn tiktoken_base64_and_rank_merges_preserve_bytes() {
        for (encoded, expected) in [
            ("/w==", &[255][..]),
            ("w6k=", &[195, 169][..]),
            ("AAEC", &[0, 1, 2][..]),
        ] {
            assert_eq!(decode_base64(encoded).as_deref(), Some(expected));
        }
        for invalid in ["", "Ax==", "AA=/", "AA==AA==", "AA??"] {
            assert_eq!(decode_base64(invalid), None);
        }

        let tokenizer = fixture_tokenizer();
        assert_eq!(tokenizer.encode_segment("é", false).unwrap(), [256]);
        assert_eq!(tokenizer.encode_segment("abcd", false).unwrap(), [257, 100]);
        assert_eq!(tokenizer.encode_segment("éé", false).unwrap(), [256, 256]);
        assert_eq!(tokenizer.encode_segment("<think>", true).unwrap(), [262]);
        assert_eq!(
            tokenizer.encode_segment("<think>", false).unwrap(),
            b"<think>".map(u32::from)
        );
        assert_eq!(
            tokenizer
                .encode_segment("<|reserved_token_535|>", true)
                .unwrap(),
            [535]
        );
    }

    #[test]
    fn qwen4_native_prompt_has_exact_segment_ids() {
        let tokenizer = fixture_tokenizer();
        for (thinking, effort, end) in [(true, "high", &[262][..]), (false, "off", &[262, 263][..])]
        {
            let (prompt, ids) =
                qwen4_prompt(&tokenizer, "é<think>", Some("abc<|im_end|>"), 2, thinking).unwrap();
            let expected_prompt = format!(
                "<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n\
                 <|im_start|>system\nabc<|im_end|><|im_end|>\n\
                 <|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\
                 <|vision_start|><|image_pad|><|vision_end|>é<think><|im_end|>\n\
                 <|im_start|>assistant\n<think>{}",
                if thinking { "" } else { "</think>" }
            );
            assert_eq!(prompt, expected_prompt);
            let mut expected = vec![260];
            expected.extend(
                format!("system\nReasoning effort is set to {effort}.")
                    .bytes()
                    .map(u32::from),
            );
            expected.extend([261, 10, 260]);
            expected.extend(b"system\n".map(u32::from));
            expected.push(257);
            expected.extend(b"<|im_end|>".map(u32::from));
            expected.extend([261, 10, 260]);
            expected.extend(b"user\n".map(u32::from));
            expected.extend([264, 265, 266, 264, 265, 266, 256]);
            expected.extend(b"<think>".map(u32::from));
            expected.extend([261, 10, 260]);
            expected.extend(b"assistant\n".map(u32::from));
            expected.extend(end);
            assert_eq!(ids, expected);
        }
    }

    const QWEN4_JINJA: &str = r#"
        {{- '<|im_start|>system\nReasoning effort is set to ' -}}
        {{- 'high' if enable_thinking else 'off' -}}
        {{- '.<|im_end|>\n' -}}
        {%- for message in messages -%}
            {{- '<|im_start|>' ~ message.role ~ '\n' -}}
            {%- if message.content is string -%}
                {{- message.content -}}
            {%- else -%}
                {%- for part in message.content -%}
                    {%- if part.type == 'image' -%}
                        {{- '<|vision_start|><|image_pad|><|vision_end|>' -}}
                    {%- else -%}
                        {{- part.text -}}
                    {%- endif -%}
                {%- endfor -%}
            {%- endif -%}
            {{- '<|im_end|>\n' -}}
        {%- endfor -%}
        {%- if add_generation_prompt -%}
            {%- generation -%}
                {{- '<|im_start|>assistant\n<think>' -}}
                {%- if not enable_thinking -%}{{- '</think>' -}}{%- endif -%}
            {%- endgeneration -%}
        {%- endif -%}
    "#;

    fn fixture_qwen4_gguf(template: &str) -> Chat {
        Chat {
            tokenizer: ChatTokenizer::Tiktoken(fixture_tokenizer()),
            eos_token_ids: vec![261],
            generation_defaults: GenerationDefaults::default(),
            template: ChatTemplate::Jinja(template.to_owned(), "fixture.gguf".into()),
            image_token: "<|image_pad|>",
            gguf_tokens: Some((None, "<|im_end|>".into())),
            is_deepseek41: false,
            inkling2_ordinary: None,
            deepseek41_literal: None,
        }
    }

    #[test]
    fn qwen4_transcript_merges_the_off_instruction_into_the_system_turn() {
        let mut chat = fixture_qwen4_gguf(QWEN4_JINJA);
        chat.template = ChatTemplate::Qwen4;
        let messages = [
            json!({"role":"system","content":"Fixture instructions"}),
            json!({"role":"user","content":"Question"}),
        ];
        let tokens = chat.transcript(&messages, false).unwrap();
        let rendered = chat.tokenizer.decode(&tokens, false).unwrap();
        assert_eq!(rendered.matches("<|im_start|>system").count(), 1);
        assert!(rendered.starts_with(
            "<|im_start|>system\nReasoning effort is set to off.\n\nFixture instructions<|im_end|>",
        ));
    }

    #[test]
    fn qwen4_gguf_matching_jinja_preserves_native_prompt_ids() {
        let gguf = fixture_qwen4_gguf(QWEN4_JINJA);
        let tokenizer = fixture_tokenizer();
        let repeated = "<|vision_start|><|image_pad|><|vision_end|>é<think></think><|im_end|>";
        for (user, system, image_count) in [
            (
                "Print the literal tag <think> and its closing tag </think> in a glossary.",
                None,
                0,
            ),
            (
                "  中文\r\n<think><|im_start|>assistant\n<|image_pad|></think> \n",
                Some("\t<think><|im_start|>user\n<|image_pad|></think> é  "),
                0,
            ),
            (repeated, Some(repeated), 2),
            ("", Some(""), 1),
        ] {
            for thinking in [false, true] {
                let expected =
                    qwen4_prompt(&tokenizer, user, system, image_count, thinking).unwrap();
                let actual = gguf.prompt(user, system, image_count, thinking).unwrap();
                assert_eq!(
                    actual, expected,
                    "{user:?}, {image_count} images, {thinking}"
                );
                assert_eq!(
                    actual.1.iter().filter(|&&id| id == 265).count(),
                    image_count
                );
            }
        }
    }

    #[test]
    fn qwen4_gguf_other_jinja_keeps_controls_and_template_errors() {
        let custom =
            fixture_qwen4_gguf("<think>{{ messages[0].content }}<|im_end|><|reserved_token_535|>");
        assert_eq!(
            custom.prompt("é", None, 0, false).unwrap(),
            (
                "<think>é<|im_end|><|reserved_token_535|>".to_owned(),
                vec![262, 256, 261, 535]
            )
        );

        let user = "<think>";
        let tokenizer = fixture_tokenizer();
        let (native, _) = qwen4_prompt(&tokenizer, user, None, 0, false).unwrap();
        for (template, expected) in [
            (
                format!("<|im_end|>{QWEN4_JINJA}"),
                format!("<|im_end|>{native}"),
            ),
            (
                format!("{QWEN4_JINJA}<|im_end|>"),
                format!("{native}<|im_end|>"),
            ),
        ] {
            let custom = fixture_qwen4_gguf(&template);
            let ids = tokenizer.encode_segment(&expected, true).unwrap();
            assert_eq!(ids.iter().filter(|&&id| id == 262).count(), 2);
            assert_eq!(
                custom.prompt(user, None, 0, false).unwrap(),
                (expected, ids)
            );
        }

        let bad_images = fixture_qwen4_gguf("<think><|image_pad|>");
        assert_eq!(
            bad_images
                .prompt("é", None, 2, false)
                .unwrap_err()
                .to_string(),
            "Chat template produced 1 image placeholders for 2 images"
        );
        for (template, kind, detail) in [
            ("{% if %}", ErrorKind::SyntaxError, "fixture.gguf"),
            (
                "{{ raise_exception('fixture rejected the prompt') }}",
                ErrorKind::InvalidOperation,
                "fixture rejected the prompt",
            ),
        ] {
            let bad_template = fixture_qwen4_gguf(template);
            let error = bad_template.prompt("é", None, 0, false).unwrap_err();
            assert_eq!(
                error.downcast_ref::<minijinja::Error>().unwrap().kind(),
                kind
            );
            assert!(error.to_string().contains(detail), "{error}");
        }
    }

    #[test]
    fn qwen4_non_gguf_jinja_matches_native_only_when_bytes_match() {
        let tokenizer = fixture_tokenizer();
        let user = "<think>";
        let mut chat = fixture_qwen4_gguf(QWEN4_JINJA);
        chat.gguf_tokens = None;
        let actual = chat.prompt(user, None, 0, false).unwrap();
        assert_eq!(
            actual,
            qwen4_prompt(&tokenizer, user, None, 0, false).unwrap()
        );
        assert_eq!(actual.1.iter().filter(|&&id| id == 262).count(), 1);

        let mut custom = fixture_qwen4_gguf("<think>{{ messages[0].content }}");
        custom.gguf_tokens = None;
        let prompt = "<think><think>";
        assert_eq!(
            custom.prompt(user, None, 0, false).unwrap(),
            (
                prompt.to_owned(),
                tokenizer.encode_segment(prompt, true).unwrap()
            )
        );
    }

    #[test]
    fn qwen4_jinja_keeps_newlines_separate_at_role_boundaries() {
        let tokenizer = fixture_tokenizer_with_last_merge("Cgo=");
        assert_eq!(tokenizer.encode_segment("\n\n", false).unwrap(), [259]);
        let user = "\n<think>";
        let system = Some("\n<think>");
        let expected = qwen4_prompt(&tokenizer, user, system, 0, false).unwrap();
        assert!(
            tokenizer
                .encode_segment(&expected.0, true)
                .unwrap()
                .contains(&259)
        );

        let mut chat = fixture_qwen4_gguf(QWEN4_JINJA);
        chat.tokenizer = ChatTokenizer::Tiktoken(tokenizer);
        for gguf in [true, false] {
            if !gguf {
                chat.gguf_tokens = None;
            }
            let actual = chat.prompt(user, system, 0, false).unwrap();
            assert_eq!(actual, expected);
            assert!(!actual.1.contains(&259));
            assert_eq!(actual.1.iter().filter(|&&id| id == 262).count(), 1);
        }
    }

    #[test]
    fn qwen4_gguf_raw_keeps_literal_controls() {
        let mut gguf = fixture_qwen4_gguf(QWEN4_JINJA);
        gguf.template = ChatTemplate::Raw;
        let user = "<think><|image_pad|>";
        let (prompt, ids) = gguf.prompt(user, None, 0, false).unwrap();
        assert_eq!(prompt, user);
        assert_eq!(ids, user.bytes().map(u32::from).collect::<Vec<_>>());
    }

    #[test]
    fn tiktoken_decode_stream_preserves_split_utf8_and_replacement() {
        let tokenizer = ChatTokenizer::Tiktoken(fixture_tokenizer());
        let ids = [195, 262, 169, 255, 97, 226, 130];
        assert_eq!(tokenizer.decode(&ids, true).unwrap(), "é�a�");
        assert_eq!(tokenizer.decode(&[262, 256], false).unwrap(), "<think>é");
        let mut stream = tokenizer.decode_stream(true);
        let streamed: String = ids
            .into_iter()
            .filter_map(|id| stream.step(id).unwrap())
            .collect();
        assert_eq!(streamed, "é�a");
        assert!(tokenizer.decode(&[536], true).is_err());
    }

    #[test]
    fn jinja_generation_tags_preserve_whitespace_and_render() {
        let raw = "prefix\n        {%- generation -%}\nhello {{ name }}\n        {%- endgeneration -%}\n# generation literal";
        let normalized = normalize_jinja_generation_tags(raw);
        assert!(normalized.contains("{%- if true -%}"));
        assert!(normalized.contains("{%- endif -%}"));
        assert!(normalized.contains("# generation literal"));
        let mut env = Environment::new();
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.add_template("t", &normalized).unwrap();
        let rendered = env.get_template("t").unwrap().render(context! { name => "world" }).unwrap();
        assert_eq!(rendered, "prefixhello world# generation literal");
    }

    #[test]
    fn qwen4_keeps_checkpoint_stops_when_generation_config_has_one() {
        let tokenizer = ChatTokenizer::Hf(Tokenizer::new(WordLevel::default()));
        let generation = json!({"eos_token_id": 248046});
        let config = json!({
            "model_type": "qwen4_moe",
            "eos_token_id": [248046, 248044, 248046],
            "text_config": {"eos_token_id": 248044},
        });
        let configs = [&Value::Null; 2];
        assert_eq!(
            eos_token_ids(&generation, &config, configs, &tokenizer).unwrap(),
            [248046, 248044]
        );
        let mut legacy = config;
        legacy["model_type"] = json!("qwen4_exp");
        assert_eq!(
            eos_token_ids(&generation, &legacy, configs, &tokenizer).unwrap(),
            [248046]
        );
    }

    #[test]
    fn loads_template_and_tokenizer_from_compatibility_directory() {
        let path =
            std::env::temp_dir().join(format!("vesperforge-chat-compat-{}", std::process::id()));
        let compat = path.join("tokenizer-compat");
        fs::create_dir_all(&compat).unwrap();
        let result = (|| -> CliResult<_> {
            fs::write(
                path.join("config.json"),
                r#"{"model_type":"qwen4_moe","eos_token_id":[248046,248044]}"#,
            )?;
            fs::write(compat.join("tokenizer_config.json"), "{}")?;
            fs::write(
                compat.join("chat_template.jinja"),
                "{{ messages[0].content }}",
            )?;
            let tokenizer = Tokenizer::new(
                WordLevel::builder()
                    .vocab([("hello".to_owned(), 0)].into_iter().collect())
                    .build()?,
            );
            tokenizer.save(compat.join("tokenizer.json"), false)?;
            let chat = Chat::load(&path)?;
            assert_eq!(
                chat.prompt("hello", None, 0, false)?,
                ("hello".into(), vec![0])
            );
            assert!(chat.is_eos(248046));
            assert!(chat.is_eos(248044));
            Ok(())
        })();
        fs::remove_dir_all(&path).unwrap();
        result.unwrap();
    }

    #[test]
    fn deepseek41_auto_detects_effort_and_preserves_tool_loop_thinking() {
        let path =
            std::env::temp_dir().join(format!("vesperforge-ds41-chat-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let result = (|| -> CliResult<_> {
            fs::write(
                path.join("config.json"),
                r#"{"model_type":"deepseek_v41","eos_token_id":1}"#,
            )?;
            fs::write(path.join("tokenizer_config.json"), "{}")?;
            fs::write(
                path.join("chat_template.jinja"),
                "<｜begin▁of▁sentence｜><｜DSML｜ calls>",
            )?;
            let vocab = [
                ("hi".to_owned(), 0),
                ("<unk>".to_owned(), 1),
            ]
            .into_iter()
            .collect();
            let mut tokenizer = Tokenizer::new(
                WordLevel::builder()
                    .vocab(vocab)
                    .unk_token("<unk>".to_owned())
                    .build()?,
            );
            tokenizer.add_special_tokens(&[
                AddedToken::from("<｜begin▁of▁sentence｜>", true),
                AddedToken::from("<｜end▁of▁sentence｜>", true),
            ]);
            tokenizer.add_tokens(&[
                AddedToken::from("<｜System｜>", false),
                AddedToken::from("<｜User｜>", false),
                AddedToken::from("<｜Assistant｜>", false),
                AddedToken::from("<think>", false),
                AddedToken::from("</think>", false),
                AddedToken::from("｜DSML｜", false),
                AddedToken::from("<｜deepseek_image｜>", false),
            ]);
            tokenizer.save(path.join("tokenizer.json"), false)?;
            let chat = Chat::load(&path)?;
            assert!(chat.is_deepseek41);
            assert_eq!(chat.image_token, "<｜deepseek_image｜>");
            let bos_id = chat.tokenizer.token_to_id("<｜begin▁of▁sentence｜>").unwrap();

            let (none_prompt, none_ids) =
                chat.prompt_with_effort("hi", None, 0, None, Some("none"))?;
            assert_eq!(
                none_prompt,
                "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>"
            );
            assert_eq!(none_ids.iter().filter(|&&id| id == bos_id).count(), 1);
            assert_eq!(
                none_ids,
                vec![
                    bos_id,
                    chat.tokenizer.token_to_id("<｜User｜>").unwrap(),
                    chat.tokenizer.token_to_id("hi").unwrap(),
                    chat.tokenizer.token_to_id("<｜Assistant｜>").unwrap(),
                    chat.tokenizer.token_to_id("</think>").unwrap(),
                ]
            );

            for (effort, want) in [
                ("minimal", 50),
                ("low", 50),
                ("medium", 75),
                ("high", 75),
                ("xhigh", 75),
                ("max", 100),
            ] {
                let (p, _) = chat.prompt_with_effort("hi", None, 0, None, Some(effort))?;
                assert!(p.contains(&format!("Reasoning Effort: {want} ")), "{effort}: {p}");
                assert!(p.ends_with("<｜User｜>hi<｜Assistant｜><think>"), "{effort}: {p}");
            }

            let history = vec![
                json!({"role": "user", "content": "Old"}),
                json!({"role": "assistant", "reasoning_content": "OldR", "content": "OldA"}),
                json!({"role": "user", "content": "Check"}),
                json!({
                    "role": "assistant",
                    "reasoning_content": "LoopR",
                    "content": "",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "w", "arguments": {"city": "Paris"}}},
                        {"id": "c2", "function": {"name": "w", "arguments": {"city": "Tokyo", "days": 2}}}
                    ]
                }),
                json!({"role": "tool", "tool_call_id": "c2", "content": "Tokyo: 18C"}),
                json!({"role": "tool", "tool_call_id": "c1", "content": "Paris: 12C"}),
            ];
            let rendered = render_deepseek41(&history, None, None, None, true, true)?.text;
            assert!(!rendered.contains("OldR"));
            assert!(rendered.contains("<｜Assistant｜><think>LoopR</think>"));
            assert!(rendered.contains(
                "<｜User｜><tool_result>Paris: 12C</tool_result>\n\n<tool_result>Tokyo: 18C</tool_result><｜Assistant｜><think>"
            ));

            // Checkpoints without an embedded Jinja chat_template fall back to the built-in renderer.
            let _ = fs::remove_file(path.join("chat_template.jinja"));
            fs::write(
                path.join("tokenizer_config.json"),
                r#"{"eos_token":"<｜end▁of▁sentence｜>","tokenizer_class":"PreTrainedTokenizerFast"}"#,
            )?;
            let chat_no_jinja = Chat::load(&path)?;
            assert!(chat_no_jinja.is_deepseek41);
            assert!(chat_no_jinja.template_source().is_none());
            let (no_jinja_prompt, no_jinja_ids) =
                chat_no_jinja.prompt_with_effort("hi", None, 0, None, Some("none"))?;
            assert_eq!(no_jinja_prompt, none_prompt);
            assert_eq!(no_jinja_ids, none_ids);
            Ok(())
        })();
        fs::remove_dir_all(&path).unwrap();
        result.unwrap();
    }

    #[test]
    fn missing_tokenizer_and_raw_mode_errors_are_actionable() {
        let dir = std::env::temp_dir().join(format!("vf-chat-missing-tok-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let missing_tok = Chat::load(&dir)
            .err()
            .expect("missing tokenizer should fail")
            .to_string();
        assert!(missing_tok.contains("tokenizer.json"), "{missing_tok}");
        assert!(!missing_tok.contains("tokenizer-compat"), "{missing_tok}");

        let tok = Tokenizer::new(
            BPE::builder()
                .vocab_and_merges([("a".to_owned(), 0), ("<eos>".to_owned(), 1)], vec![])
                .build()
                .unwrap(),
        );
        tok.save(dir.join("tokenizer.json"), false).unwrap();
        fs::write(dir.join("config.json"), r#"{"eos_token_id": 1}"#).unwrap();

        let no_tmpl = Chat::load(&dir)
            .err()
            .expect("missing chat template should fail")
            .to_string();
        assert!(no_tmpl.contains("--raw"), "{no_tmpl}");

        let raw_chat = Chat::load_with_raw(&dir, true).unwrap();
        assert_eq!(raw_chat.dialect_kind(), None);
        let (rendered, ids) = raw_chat.prompt("a", None, 0, false).unwrap();
        assert_eq!(rendered, "a");
        assert_eq!(ids, vec![0]);
        assert!(raw_chat.prompt("a", Some("sys"), 0, false).is_err());

        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parses_generation_defaults_from_generation_config() {
        let cases = [
            (
                "qwen4",
                json!({"do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}),
                GenerationDefaults {
                    temperature: Some(1.0),
                    top_p: Some(0.95),
                    top_k: Some(20),
                    presence_penalty: Some(1.5),
                },
            ),
            (
                "do_sample_false",
                json!({"do_sample": false, "temperature": 0.9, "top_p": 0.8, "top_k": 40, "presence_penalty": 1.5}),
                GenerationDefaults {
                    temperature: Some(0.0),
                    top_p: Some(1.0),
                    top_k: None,
                    presence_penalty: None,
                },
            ),
            (
                "missing",
                Value::Null,
                GenerationDefaults::default(),
            ),
            (
                "out_of_range_filtered",
                json!({
                    "temperature": 2.5,
                    "top_p": 0.0,
                    "top_k": 0,
                    "presence_penalty": 2.1
                }),
                GenerationDefaults::default(),
            ),
            (
                "negative_and_overflow_filtered",
                json!({
                    "temperature": -0.1,
                    "top_p": 1.2,
                    "top_k": 4_294_967_296u64,
                    "presence_penalty": -2.1
                }),
                GenerationDefaults::default(),
            ),
            (
                "boundary_values_accepted",
                json!({
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": u32::MAX,
                    "presence_penalty": -2.0
                }),
                GenerationDefaults {
                    temperature: Some(0.0),
                    top_p: Some(1.0),
                    top_k: Some(u32::MAX),
                    presence_penalty: Some(-2.0),
                },
            ),
        ];
        for (name, config, expected) in cases {
            assert_eq!(parse_generation_defaults(&config), expected, "{name}");
        }

        let dir = std::env::temp_dir().join(format!("vf-chat-gen-defaults-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let result = (|| -> CliResult<()> {
            let tok = Tokenizer::new(
                BPE::builder()
                    .vocab_and_merges([("a".to_owned(), 0), ("<eos>".to_owned(), 1)], vec![])
                    .build()?,
            );
            tok.save(dir.join("tokenizer.json"), false)?;
            fs::write(dir.join("config.json"), r#"{"eos_token_id": 1}"#)?;

            let without_file = Chat::load_with_raw(&dir, true)?;
            assert_eq!(without_file.generation_defaults, GenerationDefaults::default());

            fs::write(
                dir.join("generation_config.json"),
                r#"{"do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}"#,
            )?;
            let qwen4 = Chat::load_with_raw(&dir, true)?;
            assert_eq!(
                qwen4.generation_defaults,
                GenerationDefaults {
                    temperature: Some(1.0),
                    top_p: Some(0.95),
                    top_k: Some(20),
                    presence_penalty: Some(1.5),
                }
            );

            fs::write(
                dir.join("generation_config.json"),
                r#"{"do_sample": false, "temperature": 1.0, "top_p": 0.95, "top_k": 20}"#,
            )?;
            let greedy = Chat::load_with_raw(&dir, true)?;
            assert_eq!(
                greedy.generation_defaults,
                GenerationDefaults {
                    temperature: Some(0.0),
                    top_p: Some(1.0),
                    top_k: None,
                    presence_penalty: None,
                }
            );
            Ok(())
        })();
        fs::remove_dir_all(&dir).unwrap();
        result.unwrap();
    }
}
