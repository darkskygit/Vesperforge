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

use vesperforge::gguf::{self, Checkpoint};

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
                vesperforge::grammar::byte_level_decode(&token).or_else(|| {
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
            let bytes = vesperforge::grammar::byte_level_decode(&code.to_string()).unwrap();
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

fn qwen4_prompt(
    tokenizer: &Qwen4Tiktoken,
    user: &str,
    system: Option<&str>,
    images: usize,
    thinking: bool,
) -> CliResult<(String, Vec<u32>)> {
    let mut prompt = String::new();
    let mut ids = Vec::new();
    let mut segment = |text: &str, special| -> CliResult<()> {
        prompt.push_str(text);
        ids.extend(tokenizer.encode_segment(text, special)?);
        Ok(())
    };

    let effort = if thinking {
        "Reasoning effort is set to high."
    } else {
        "Reasoning effort is set to off."
    };
    for text in std::iter::once(effort).chain(system) {
        segment("<|im_start|>system\n", true)?;
        segment(text, false)?;
        segment("<|im_end|>\n", true)?;
    }
    segment("<|im_start|>user\n", true)?;
    for _ in 0..images {
        segment("<|vision_start|><|image_pad|><|vision_end|>", true)?;
    }
    segment(user, false)?;
    segment("<|im_end|>\n", true)?;
    segment("<|im_start|>assistant\n", true)?;
    segment("<think>", true)?;
    if !thinking {
        segment("</think>", true)?;
    }
    Ok((prompt, ids))
}

enum ChatTemplate {
    Jinja(String, PathBuf),
    Qwen4,
}

pub struct Chat {
    pub tokenizer: ChatTokenizer,
    pub eos_token_ids: Vec<u32>,
    template: ChatTemplate,
    image_token: &'static str,
    gguf_tokens: Option<(Option<String>, String)>,
}

impl Chat {
    pub fn load(model: &Path) -> CliResult<Self> {
        if gguf::is_gguf(model) {
            return Self::from_gguf(model, &Checkpoint::open(model)?);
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
        let root_template = load_template(&tokenizer_config_path, &tokenizer_config)?;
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
            let path = if has_hf {
                root_tokenizer
            } else {
                compat.join("tokenizer.json")
            };
            ChatTokenizer::Hf(
                Tokenizer::from_file(&path)
                    .map_err(|error| format!("Load {}: {error}", path.display()))?,
            )
        };
        let template = match root_template {
            Some(template) => template,
            None if native && qwen4 => ChatTemplate::Qwen4,
            None => load_template(&compat_config_path, &compat_config)?
                .ok_or_else(|| format!("No chat template in {}", model.display()))?,
        };
        let eos_token_ids = eos_token_ids(
            &generation_config,
            &config,
            [&tokenizer_config, &compat_config],
            &tokenizer,
        )?;

        Ok(Self {
            tokenizer,
            eos_token_ids,
            template,
            gguf_tokens: None,
            image_token: if config["model_type"] == "glm5_next" {
                "<|image|>"
            } else {
                "<|image_pad|>"
            },
        })
    }

    pub(crate) fn from_gguf(path: &Path, checkpoint: &Checkpoint) -> CliResult<Self> {
        let tokens = checkpoint.strings("tokenizer.ggml.tokens")?;
        let tokenizer = ChatTokenizer::from_gguf(checkpoint, &tokens)?;
        let template = match checkpoint.get("tokenizer.chat_template").as_str() {
            Some(template) => ChatTemplate::Jinja(template.to_owned(), path.to_owned()),
            None if matches!(tokenizer, ChatTokenizer::Tiktoken(_)) => ChatTemplate::Qwen4,
            None => return Err("GGUF has no embedded chat template".into()),
        };
        let eos_token_ids = checkpoint.eos_ids()?;
        let bos_id = checkpoint.get("tokenizer.ggml.bos_token_id").as_u64();
        let bos = bos_id.and_then(|id| tokens.get(id as usize)).map(|token| token.to_string());
        let eos = tokens[eos_token_ids[0] as usize].to_owned();
        Ok(Self {
            tokenizer,
            eos_token_ids,
            template,
            gguf_tokens: Some((bos, eos)),
            image_token: if checkpoint.is_glm() { "<|image|>" } else { "<|image_pad|>" },
        })
    }

    #[allow(dead_code)]
    pub fn is_eos(&self, token: u32) -> bool {
        self.eos_token_ids.contains(&token)
    }

    pub fn prompt(
        &self,
        user: &str,
        system: Option<&str>,
        image_count: usize,
        thinking: bool,
    ) -> CliResult<(String, Vec<u32>)> {
        let (prompt, tokens) = match &self.template {
            ChatTemplate::Jinja(template, path) => {
                let prompt =
                    self.render_jinja(template, path, user, system, image_count, thinking)?;
                let recognize_special = matches!(self.tokenizer, ChatTokenizer::Tiktoken(_));
                let encoded = self.tokenizer.encode(&prompt, recognize_special)?;
                let tokens = match encoded {
                    EncodedIds::Tiktoken(ids) => ids,
                    hf => hf.get_ids().to_vec(),
                };
                (prompt, tokens)
            }
            ChatTemplate::Qwen4 => {
                let ChatTokenizer::Tiktoken(tokenizer) = &self.tokenizer else {
                    unreachable!("native Qwen4 template requires its tiktoken vocabulary");
                };
                qwen4_prompt(tokenizer, user, system, image_count, thinking)?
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
        let digits = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut fixture = String::new();
        for byte in 0..=u8::MAX {
            use std::fmt::Write;
            let a = digits[(byte >> 2) as usize] as char;
            let b = digits[((byte & 3) << 4) as usize] as char;
            writeln!(fixture, "{a}{b}== {byte}").unwrap();
        }
        fixture.push_str("w6k= 256\nYWJj 257\nYWI= 258\nYmM= 259\n");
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
}
