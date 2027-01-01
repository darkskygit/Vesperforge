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
    Tekken(TekkenTokenizer),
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
            Self::Tekken(tokenizer) => {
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
            Self::Tekken(tokenizer) => tokenizer.token_to_id(token),
        }
    }

    /// Exact raw bytes of an ordinary (non-special) token ID, including incomplete UTF-8 byte
    /// pieces in byte-level BPE / Tiktoken / Tekken vocabularies, or `None` for special or out-of-range IDs.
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
            Self::Tekken(tokenizer) => tokenizer.raw_token_bytes(id),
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
            Self::Tekken(tokenizer) => tokenizer.decode(ids, skip_special_tokens),
        }
    }

    pub fn decode_stream(
        &self,
        skip_special_tokens: bool,
    ) -> ChatDecodeStream<impl FnMut(u32) -> CliResult<Option<String>> + '_> {
        let mut hf = match self {
            Self::Hf(tokenizer) => Some(tokenizer.decode_stream(skip_special_tokens)),
            Self::Tiktoken(_) | Self::Tekken(_) => None,
        };
        let mut pending = Vec::new();
        ChatDecodeStream(move |id| match self {
            Self::Hf(_) => hf.as_mut().unwrap().step(id),
            Self::Tiktoken(_) | Self::Tekken(_) => {
                let piece = match self {
                    Self::Tiktoken(tokenizer) => tokenizer.token_bytes(id, skip_special_tokens)?,
                    Self::Tekken(tokenizer) => tokenizer.token_bytes(id, skip_special_tokens)?,
                    Self::Hf(_) => unreachable!(),
                };
                pending.extend_from_slice(piece);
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

pub struct ChatDecodeStream<F>(F);

impl<F: FnMut(u32) -> CliResult<Option<String>>> ChatDecodeStream<F> {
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
        bpe_encode_piece(&self.ranks, 0, piece, ids);
    }
}

/// Shared BPE merge engine ordered by lowest rank with leftmost tie-breaking.
fn bpe_encode_piece(ranks: &HashMap<Vec<u8>, u32>, id_offset: u32, piece: &[u8], ids: &mut Vec<u32>) {
    if let Some(&rank) = ranks.get(piece) {
        ids.push(id_offset + rank);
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
            if let Some(&rank) = ranks.get(&piece[left..end]) {
                pairs.push(Reverse((rank, left, middle, end)));
            }
        }
    };
    for left in 0..len {
        queue_pair(&mut pairs, &next, left);
    }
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
        ids.push(id_offset + ranks[&piece[start..end]]);
        start = end;
    }
}

/// Numeric run grouping strategy for the zero-backtracking Unicode pre-tokenizer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigitGrouping {
    LeftAlignedTriples,
    RightAlignedTriples,
}

/// Complete Unicode General Category Mark (`Mn`, `Mc`, `Me`) code point ranges.
const COMBINING_MARK_RANGES: [(u32, u32); 310] = [
    (0x0300, 0x036F), (0x0483, 0x0489), (0x0591, 0x05BD), (0x05BF, 0x05BF),
    (0x05C1, 0x05C2), (0x05C4, 0x05C5), (0x05C7, 0x05C7), (0x0610, 0x061A),
    (0x064B, 0x065F), (0x0670, 0x0670), (0x06D6, 0x06DC), (0x06DF, 0x06E4),
    (0x06E7, 0x06E8), (0x06EA, 0x06ED), (0x0711, 0x0711), (0x0730, 0x074A),
    (0x07A6, 0x07B0), (0x07EB, 0x07F3), (0x07FD, 0x07FD), (0x0816, 0x0819),
    (0x081B, 0x0823), (0x0825, 0x0827), (0x0829, 0x082D), (0x0859, 0x085B),
    (0x0898, 0x089F), (0x08CA, 0x08E1), (0x08E3, 0x0903), (0x093A, 0x093C),
    (0x093E, 0x094F), (0x0951, 0x0957), (0x0962, 0x0963), (0x0981, 0x0983),
    (0x09BC, 0x09BC), (0x09BE, 0x09C4), (0x09C7, 0x09C8), (0x09CB, 0x09CD),
    (0x09D7, 0x09D7), (0x09E2, 0x09E3), (0x09FE, 0x09FE), (0x0A01, 0x0A03),
    (0x0A3C, 0x0A3C), (0x0A3E, 0x0A42), (0x0A47, 0x0A48), (0x0A4B, 0x0A4D),
    (0x0A51, 0x0A51), (0x0A70, 0x0A71), (0x0A75, 0x0A75), (0x0A81, 0x0A83),
    (0x0ABC, 0x0ABC), (0x0ABE, 0x0AC5), (0x0AC7, 0x0AC9), (0x0ACB, 0x0ACD),
    (0x0AE2, 0x0AE3), (0x0AFA, 0x0AFF), (0x0B01, 0x0B03), (0x0B3C, 0x0B3C),
    (0x0B3E, 0x0B44), (0x0B47, 0x0B48), (0x0B4B, 0x0B4D), (0x0B55, 0x0B57),
    (0x0B62, 0x0B63), (0x0B82, 0x0B82), (0x0BBE, 0x0BC2), (0x0BC6, 0x0BC8),
    (0x0BCA, 0x0BCD), (0x0BD7, 0x0BD7), (0x0C00, 0x0C04), (0x0C3C, 0x0C3C),
    (0x0C3E, 0x0C44), (0x0C46, 0x0C48), (0x0C4A, 0x0C4D), (0x0C55, 0x0C56),
    (0x0C62, 0x0C63), (0x0C81, 0x0C83), (0x0CBC, 0x0CBC), (0x0CBE, 0x0CC4),
    (0x0CC6, 0x0CC8), (0x0CCA, 0x0CCD), (0x0CD5, 0x0CD6), (0x0CE2, 0x0CE3),
    (0x0CF3, 0x0CF3), (0x0D00, 0x0D03), (0x0D3B, 0x0D3C), (0x0D3E, 0x0D44),
    (0x0D46, 0x0D48), (0x0D4A, 0x0D4D), (0x0D57, 0x0D57), (0x0D62, 0x0D63),
    (0x0D81, 0x0D83), (0x0DCA, 0x0DCA), (0x0DCF, 0x0DD4), (0x0DD6, 0x0DD6),
    (0x0DD8, 0x0DDF), (0x0DF2, 0x0DF3), (0x0E31, 0x0E31), (0x0E34, 0x0E3A),
    (0x0E47, 0x0E4E), (0x0EB1, 0x0EB1), (0x0EB4, 0x0EBC), (0x0EC8, 0x0ECE),
    (0x0F18, 0x0F19), (0x0F35, 0x0F35), (0x0F37, 0x0F37), (0x0F39, 0x0F39),
    (0x0F3E, 0x0F3F), (0x0F71, 0x0F84), (0x0F86, 0x0F87), (0x0F8D, 0x0F97),
    (0x0F99, 0x0FBC), (0x0FC6, 0x0FC6), (0x102B, 0x103E), (0x1056, 0x1059),
    (0x105E, 0x1060), (0x1062, 0x1064), (0x1067, 0x106D), (0x1071, 0x1074),
    (0x1082, 0x108D), (0x108F, 0x108F), (0x109A, 0x109D), (0x135D, 0x135F),
    (0x1712, 0x1715), (0x1732, 0x1734), (0x1752, 0x1753), (0x1772, 0x1773),
    (0x17B4, 0x17D3), (0x17DD, 0x17DD), (0x180B, 0x180D), (0x180F, 0x180F),
    (0x1885, 0x1886), (0x18A9, 0x18A9), (0x1920, 0x192B), (0x1930, 0x193B),
    (0x1A17, 0x1A1B), (0x1A55, 0x1A5E), (0x1A60, 0x1A7C), (0x1A7F, 0x1A7F),
    (0x1AB0, 0x1ACE), (0x1B00, 0x1B04), (0x1B34, 0x1B44), (0x1B6B, 0x1B73),
    (0x1B80, 0x1B82), (0x1BA1, 0x1BAD), (0x1BE6, 0x1BF3), (0x1C24, 0x1C37),
    (0x1CD0, 0x1CD2), (0x1CD4, 0x1CE8), (0x1CED, 0x1CED), (0x1CF4, 0x1CF4),
    (0x1CF7, 0x1CF9), (0x1DC0, 0x1DFF), (0x20D0, 0x20F0), (0x2CEF, 0x2CF1),
    (0x2D7F, 0x2D7F), (0x2DE0, 0x2DFF), (0x302A, 0x302F), (0x3099, 0x309A),
    (0xA66F, 0xA672), (0xA674, 0xA67D), (0xA69E, 0xA69F), (0xA6F0, 0xA6F1),
    (0xA802, 0xA802), (0xA806, 0xA806), (0xA80B, 0xA80B), (0xA823, 0xA827),
    (0xA82C, 0xA82C), (0xA880, 0xA881), (0xA8B4, 0xA8C5), (0xA8E0, 0xA8F1),
    (0xA8FF, 0xA8FF), (0xA926, 0xA92D), (0xA947, 0xA953), (0xA980, 0xA983),
    (0xA9B3, 0xA9C0), (0xA9E5, 0xA9E5), (0xAA29, 0xAA36), (0xAA43, 0xAA43),
    (0xAA4C, 0xAA4D), (0xAA7B, 0xAA7D), (0xAAB0, 0xAAB0), (0xAAB2, 0xAAB4),
    (0xAAB7, 0xAAB8), (0xAABE, 0xAABF), (0xAAC1, 0xAAC1), (0xAAEB, 0xAAEF),
    (0xAAF5, 0xAAF6), (0xABE3, 0xABEA), (0xABEC, 0xABED), (0xFB1E, 0xFB1E),
    (0xFE00, 0xFE0F), (0xFE20, 0xFE2F), (0x101FD, 0x101FD), (0x102E0, 0x102E0),
    (0x10376, 0x1037A), (0x10A01, 0x10A03), (0x10A05, 0x10A06), (0x10A0C, 0x10A0F),
    (0x10A38, 0x10A3A), (0x10A3F, 0x10A3F), (0x10AE5, 0x10AE6), (0x10D24, 0x10D27),
    (0x10EAB, 0x10EAC), (0x10EFD, 0x10EFF), (0x10F46, 0x10F50), (0x10F82, 0x10F85),
    (0x11000, 0x11002), (0x11038, 0x11046), (0x11070, 0x11070), (0x11073, 0x11074),
    (0x1107F, 0x11082), (0x110B0, 0x110BA), (0x110C2, 0x110C2), (0x11100, 0x11102),
    (0x11127, 0x11134), (0x11145, 0x11146), (0x11173, 0x11173), (0x11180, 0x11182),
    (0x111B3, 0x111C0), (0x111C9, 0x111CC), (0x111CE, 0x111CF), (0x1122C, 0x11237),
    (0x1123E, 0x1123E), (0x11241, 0x11241), (0x112DF, 0x112EA), (0x11300, 0x11303),
    (0x1133B, 0x1133C), (0x1133E, 0x11344), (0x11347, 0x11348), (0x1134B, 0x1134D),
    (0x11357, 0x11357), (0x11362, 0x11363), (0x11366, 0x1136C), (0x11370, 0x11374),
    (0x11435, 0x11446), (0x1145E, 0x1145E), (0x114B0, 0x114C3), (0x115AF, 0x115B5),
    (0x115B8, 0x115C0), (0x115DC, 0x115DD), (0x11630, 0x11640), (0x116AB, 0x116B7),
    (0x1171D, 0x1172B), (0x1182C, 0x1183A), (0x11930, 0x11935), (0x11937, 0x11938),
    (0x1193B, 0x1193E), (0x11940, 0x11940), (0x11942, 0x11943), (0x119D1, 0x119D7),
    (0x119DA, 0x119E0), (0x119E4, 0x119E4), (0x11A01, 0x11A0A), (0x11A33, 0x11A39),
    (0x11A3B, 0x11A3E), (0x11A47, 0x11A47), (0x11A51, 0x11A5B), (0x11A8A, 0x11A99),
    (0x11C2F, 0x11C36), (0x11C38, 0x11C3F), (0x11C92, 0x11CA7), (0x11CA9, 0x11CB6),
    (0x11D31, 0x11D36), (0x11D3A, 0x11D3A), (0x11D3C, 0x11D3D), (0x11D3F, 0x11D45),
    (0x11D47, 0x11D47), (0x11D8A, 0x11D8E), (0x11D90, 0x11D91), (0x11D93, 0x11D97),
    (0x11EF3, 0x11EF6), (0x11F00, 0x11F01), (0x11F03, 0x11F03), (0x11F34, 0x11F3A),
    (0x11F3E, 0x11F42), (0x13440, 0x13440), (0x13447, 0x13455), (0x16AF0, 0x16AF4),
    (0x16B30, 0x16B36), (0x16F4F, 0x16F4F), (0x16F51, 0x16F87), (0x16F8F, 0x16F92),
    (0x16FE4, 0x16FE4), (0x16FF0, 0x16FF1), (0x1BC9D, 0x1BC9E), (0x1CF00, 0x1CF2D),
    (0x1CF30, 0x1CF46), (0x1D165, 0x1D169), (0x1D16D, 0x1D172), (0x1D17B, 0x1D182),
    (0x1D185, 0x1D18B), (0x1D1AA, 0x1D1AD), (0x1D242, 0x1D244), (0x1DA00, 0x1DA36),
    (0x1DA3B, 0x1DA6C), (0x1DA75, 0x1DA75), (0x1DA84, 0x1DA84), (0x1DA9B, 0x1DA9F),
    (0x1DAA1, 0x1DAAF), (0x1E000, 0x1E006), (0x1E008, 0x1E018), (0x1E01B, 0x1E021),
    (0x1E023, 0x1E024), (0x1E026, 0x1E02A), (0x1E08F, 0x1E08F), (0x1E130, 0x1E136),
    (0x1E2AE, 0x1E2AE), (0x1E2EC, 0x1E2EF), (0x1E4EC, 0x1E4EF), (0x1E8D0, 0x1E8D6),
    (0x1E944, 0x1E94A), (0xE0100, 0xE01EF),
];

fn is_combining_mark(c: char) -> bool {
    let cp = c as u32;
    if cp < 0x0300 {
        return false;
    }
    COMBINING_MARK_RANGES
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

#[inline]
fn is_unicode_number(c: char) -> bool {
    c.is_numeric()
}

#[inline]
fn is_unicode_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

#[inline]
fn is_upper_or_title(c: char) -> bool {
    is_unicode_letter(c) && (c.is_uppercase() || (!c.is_lowercase() && c.to_lowercase().next() != Some(c)))
}

#[inline]
fn is_lower_only(c: char) -> bool {
    is_unicode_letter(c) && c.is_lowercase()
}

#[inline]
fn is_shared_letter_or_mark(c: char) -> bool {
    (is_unicode_letter(c) && !is_upper_or_title(c) && !is_lower_only(c)) || is_combining_mark(c)
}

#[inline]
fn in_upper_class(c: char) -> bool {
    is_upper_or_title(c) || is_shared_letter_or_mark(c)
}

#[inline]
fn in_lower_class(c: char) -> bool {
    is_lower_only(c) || is_shared_letter_or_mark(c)
}

/// Zero-backtracking Unicode pre-tokenizer matching the Tekken v15 split pattern in linear time.
pub fn pretokenize_tekken_v15(text: &str, digits: DigitGrouping) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut i = 0;
    let len = text.len();

    while i < len {
        let rest = &text[i..];
        let c0 = rest.chars().next().expect("non-empty tail");
        let c0_end = i + c0.len_utf8();

        // Branches 1 and 2: optional non-newline non-letter non-number prefix plus word run.
        let word_start = if in_upper_class(c0) || in_lower_class(c0) {
            Some(i)
        } else if !matches!(c0, '\r' | '\n') && !is_unicode_number(c0) {
            text[c0_end..]
                .chars()
                .next()
                .filter(|&next| in_upper_class(next) || in_lower_class(next))
                .map(|_| c0_end)
        } else {
            None
        };

        if let Some(start) = word_start {
            let mut u_end = start;
            let mut last_shared_end = None;
            for (rel, ch) in text[start..].char_indices() {
                if !in_upper_class(ch) {
                    break;
                }
                let end = start + rel + ch.len_utf8();
                if is_shared_letter_or_mark(ch) {
                    last_shared_end = Some(end);
                }
                u_end = end;
            }
            let mut l_end = u_end;
            for (rel, ch) in text[u_end..].char_indices() {
                if !in_lower_class(ch) {
                    break;
                }
                l_end = u_end + rel + ch.len_utf8();
            }
            let piece_end = if l_end > u_end {
                l_end
            } else if let Some(shared_end) = last_shared_end {
                shared_end
            } else {
                u_end
            };
            pieces.push(&text[i..piece_end]);
            i = piece_end;
            continue;
        }

        // Branch 3: contiguous numeric run grouped in triples.
        if is_unicode_number(c0) {
            let mut offsets = Vec::new();
            let mut end = i;
            for (rel, ch) in rest.char_indices() {
                if !is_unicode_number(ch) {
                    break;
                }
                offsets.push(i + rel);
                end = i + rel + ch.len_utf8();
            }
            offsets.push(end);
            let count = offsets.len() - 1;
            match digits {
                DigitGrouping::RightAlignedTriples => {
                    let rem = count % 3;
                    if rem > 0 {
                        pieces.push(&text[offsets[0]..offsets[rem]]);
                    }
                    let mut pos = rem;
                    while pos < count {
                        pieces.push(&text[offsets[pos]..offsets[pos + 3]]);
                        pos += 3;
                    }
                }
                DigitGrouping::LeftAlignedTriples => {
                    let mut pos = 0;
                    while pos < count {
                        let next_pos = (pos + 3).min(count);
                        pieces.push(&text[offsets[pos]..offsets[next_pos]]);
                        pos = next_pos;
                    }
                }
            }
            i = end;
            continue;
        }

        // Branch 4: optional single ASCII space plus punctuation/symbol run plus trailing [\r\n/]*.
        let punct_start = if c0 == ' ' {
            text[c0_end..]
                .chars()
                .next()
                .filter(|&c| !c.is_whitespace() && !is_unicode_letter(c) && !is_unicode_number(c))
                .map(|_| c0_end)
        } else if !c0.is_whitespace() && !is_unicode_letter(c0) && !is_unicode_number(c0) {
            Some(i)
        } else {
            None
        };

        if let Some(start) = punct_start {
            let mut end = start;
            for (rel, ch) in text[start..].char_indices() {
                if ch.is_whitespace() || is_unicode_letter(ch) || is_unicode_number(ch) {
                    break;
                }
                end = start + rel + ch.len_utf8();
            }
            let trail_base = end;
            for (rel, ch) in text[trail_base..].char_indices() {
                if !matches!(ch, '\r' | '\n' | '/') {
                    break;
                }
                end = trail_base + rel + ch.len_utf8();
            }
            pieces.push(&text[i..end]);
            i = end;
            continue;
        }

        // Branches 5, 6 and 7: whitespace runs (\s*[\r\n]+ | \s+(?!\S) | \s+).
        let mut ws_end = i;
        let mut last_nl_end = None;
        let mut prev_ws_start = None;
        let mut ws_chars = 0usize;
        for (rel, ch) in rest.char_indices() {
            if !ch.is_whitespace() {
                break;
            }
            if ws_chars >= 1 {
                prev_ws_start = Some(i + rel);
            }
            ws_chars += 1;
            ws_end = i + rel + ch.len_utf8();
            if matches!(ch, '\r' | '\n') {
                last_nl_end = Some(ws_end);
            }
        }
        let end = if let Some(nl_end) = last_nl_end {
            nl_end
        } else if ws_end < len && let Some(penult) = prev_ws_start {
            penult
        } else {
            ws_end
        };
        pieces.push(&text[i..end]);
        i = end;
    }

    pieces
}

pub const TEKKEN_DEFAULT_VOCAB_SIZE: usize = 262_144;
pub const TEKKEN_DEFAULT_NUM_SPECIAL_TOKENS: usize = 1_000;

/// Tekken v15 BPE tokenizer loaded from `tekken.json`.
pub struct TekkenTokenizer {
    vocab_size: usize,
    num_special_tokens: usize,
    ranks: HashMap<Vec<u8>, u32>,
    tokens: Vec<Vec<u8>>,
    special: HashMap<String, u32>,
    special_is_control: Vec<bool>,
    version: String,
}

impl TekkenTokenizer {
    pub fn from_file(path: &Path) -> CliResult<Self> {
        let file = fs::File::open(path)?;
        Self::from_reader(BufReader::new(file))
    }

    pub fn from_reader(reader: impl io::Read) -> CliResult<Self> {
        let raw: Value = serde_json::from_reader(reader)?;
        Self::from_json(&raw)
    }

    pub fn from_json(raw: &Value) -> CliResult<Self> {
        let config = raw
            .get("config")
            .and_then(Value::as_object)
            .ok_or("tekken.json missing config object")?;
        let vocab_size = config
            .get("default_vocab_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(TEKKEN_DEFAULT_VOCAB_SIZE);
        let num_special_tokens = config
            .get("default_num_special_tokens")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(TEKKEN_DEFAULT_NUM_SPECIAL_TOKENS);
        if vocab_size <= num_special_tokens {
            return Err("tekken.json default_vocab_size must exceed default_num_special_tokens".into());
        }
        let max_vocab = vocab_size - num_special_tokens;
        let version = config
            .get("version")
            .and_then(Value::as_str)
            .unwrap_or("v15")
            .to_owned();

        let mut tokens = vec![Vec::new(); vocab_size];
        let mut special = HashMap::with_capacity(num_special_tokens);
        let mut special_is_control = vec![true; num_special_tokens];

        for rank in 0..num_special_tokens {
            let placeholder = format!("<SPECIAL_{rank}>");
            tokens[rank] = placeholder.as_bytes().to_vec();
        }

        if let Some(entries) = raw.get("special_tokens").and_then(Value::as_array) {
            for entry in entries {
                let rank = entry
                    .get("rank")
                    .and_then(Value::as_u64)
                    .ok_or("tekken.json special_tokens entry missing rank")?
                    as usize;
                if rank >= num_special_tokens {
                    continue;
                }
                let token_str = entry
                    .get("token_str")
                    .and_then(Value::as_str)
                    .ok_or("tekken.json special_tokens entry missing token_str")?;
                let is_control = entry
                    .get("is_control")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                tokens[rank] = token_str.as_bytes().to_vec();
                special_is_control[rank] = is_control;
            }
        }

        for (rank, bytes) in tokens.iter().enumerate().take(num_special_tokens) {
            let text = String::from_utf8(bytes.clone())
                .map_err(|_| format!("invalid UTF-8 special token at rank {rank}"))?;
            special.insert(text, rank as u32);
        }

        let vocab_entries = raw
            .get("vocab")
            .and_then(Value::as_array)
            .ok_or("tekken.json missing vocab array")?;
        let mut ranks = HashMap::with_capacity(max_vocab.min(vocab_entries.len()));

        for entry in vocab_entries {
            let rank = entry
                .get("rank")
                .and_then(Value::as_u64)
                .ok_or("tekken.json vocab entry missing rank")? as usize;
            // Truncate BPE vocabulary to default_vocab_size - default_num_special_tokens
            // so shifted token IDs never overflow vocab_size.
            if rank >= max_vocab {
                continue;
            }
            let encoded = entry
                .get("token_bytes")
                .and_then(Value::as_str)
                .ok_or("tekken.json vocab entry missing token_bytes")?;
            let bytes = decode_base64(encoded)
                .ok_or_else(|| format!("invalid base64 token_bytes at tekken rank {rank}"))?;
            let token_id = num_special_tokens + rank;
            tokens[token_id] = bytes.clone();
            ranks.entry(bytes).or_insert(rank as u32);
        }

        if (0..=u8::MAX).any(|byte| !ranks.contains_key(&[byte][..])) {
            return Err("tekken.json vocabulary is missing one or more single-byte tokens".into());
        }

        Ok(Self {
            vocab_size,
            num_special_tokens,
            ranks,
            tokens,
            special,
            special_is_control,
            version,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_special_tokens(&self) -> usize {
        self.num_special_tokens
    }

    pub fn max_bpe_vocab(&self) -> usize {
        self.vocab_size - self.num_special_tokens
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn is_control_token(&self, id: u32) -> bool {
        self.special_is_control.get(id as usize).copied().unwrap_or(false)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.special.get(token).copied().or_else(|| {
            self.ranks
                .get(token.as_bytes())
                .map(|&rank| self.num_special_tokens as u32 + rank)
        })
    }

    pub fn raw_token_bytes(&self, id: u32) -> Option<Vec<u8>> {
        let idx = id as usize;
        if idx < self.num_special_tokens || idx >= self.vocab_size {
            return None;
        }
        let bytes = &self.tokens[idx];
        (!bytes.is_empty()).then(|| bytes.clone())
    }

    pub fn token_bytes(&self, id: u32, skip_control: bool) -> CliResult<&[u8]> {
        let idx = id as usize;
        let bytes = self
            .tokens
            .get(idx)
            .ok_or_else(|| format!("Unknown tekken token ID {id}"))?;
        if idx < self.num_special_tokens && skip_control && self.special_is_control[idx] {
            Ok(&[])
        } else {
            Ok(bytes)
        }
    }

    pub fn decode(&self, ids: &[u32], skip_control: bool) -> CliResult<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id, skip_control)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    pub fn encode_segment(&self, mut text: &str, allow_special: bool) -> CliResult<Vec<u32>> {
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
                self.encode_ordinary(&text[..offset], &mut ids);
                ids.push(id);
                text = &text[offset + length..];
            }
        }
        self.encode_ordinary(text, &mut ids);
        Ok(ids)
    }

    pub fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) {
        if text.is_empty() {
            return;
        }
        let offset = self.num_special_tokens as u32;
        for piece in pretokenize_tekken_v15(text, DigitGrouping::RightAlignedTriples) {
            bpe_encode_piece(&self.ranks, offset, piece.as_bytes(), ids);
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
    Mistral5,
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

fn is_deepseek41_model_type(model_type: Option<&str>) -> bool {
    matches!(
        model_type,
        Some("deepseek_v41" | "deepseek_v41_text" | "deepseek_v41_flash" | "deepseek41")
    )
}

fn is_deepseek41_template(template: &str) -> bool {
    template.contains("<｜DSML｜ calls>")
        || template.contains("｜DSML｜")
        || template.contains("<!effort=")
}

/// Copy of a Hugging Face tokenizer with no added tokens, padding or truncation, or `None`
/// when it has no added tokens. The original tokenizer keeps its table for decoding.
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
        if let ChatTemplate::Mistral5 = self.template {
            let kind = DialectKind::Mistral5;
            let ids = ControlIds::resolve(
                kind,
                |token| self.tokenizer.token_to_id(token),
                &self.eos_token_ids,
            )?;
            let dialect = Dialect::new(kind, ids)?;
            let mut history = Vec::with_capacity(messages.len());
            for msg in messages {
                let role = msg["role"]
                    .as_str()
                    .ok_or("Chat message needs a string role")?;
                let content = msg["content"]
                    .as_str()
                    .ok_or("Chat message needs string content")?;
                match role {
                    "system" => history.push(HistoryItem::System(content.to_owned())),
                    "user" => history.push(HistoryItem::User(content.to_owned())),
                    "assistant" => history.push(HistoryItem::Assistant(
                        crate::dialect::AssistantTurn {
                            reasoning: msg["reasoning_content"].as_str().map(str::to_owned),
                            content: content.to_owned(),
                            tool_calls: Vec::new(),
                            replay: Vec::new(),
                        },
                    )),
                    "tool" => history.push(HistoryItem::ToolResult {
                        call_id: msg["tool_call_id"].as_str().unwrap_or("").to_owned(),
                        output: content.to_owned(),
                    }),
                    other => return Err(format!("Unsupported Mistral 5 role {other:?}").into()),
                }
            }
            let options = RenderOptions {
                thinking,
                ..RenderOptions::default()
            };
            let plan = dialect.assemble(&history, &options, &PromptCodec(self))?;
            return Ok(plan.ids);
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

    pub fn template_source(&self) -> Option<&str> {
        match &self.template {
            ChatTemplate::Jinja(source, _) => Some(source),
            ChatTemplate::Qwen4
            | ChatTemplate::DeepSeek41
            | ChatTemplate::Inkling2
            | ChatTemplate::Ernie55(_)
            | ChatTemplate::Mistral5
            | ChatTemplate::Raw => None,
        }
    }

    pub fn dialect_kind(&self) -> Option<DialectKind> {
        match &self.template {
            ChatTemplate::Ernie55(_) => Some(DialectKind::Ernie55),
            ChatTemplate::Inkling2 => Some(DialectKind::Inkling2),
            ChatTemplate::Qwen4 => Some(DialectKind::Qwen4),
            ChatTemplate::DeepSeek41 => Some(DialectKind::DeepSeek41),
            ChatTemplate::Mistral5 => Some(DialectKind::Mistral5),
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
        let tekken_path = model.join("tekken.json");
        let ranks_path = model.join("tiktoken.model");
        let params_config = if config.is_null() {
            read_optional_json(&model.join("params.json"))?
        } else {
            Value::Null
        };
        let has_hf = root_tokenizer.try_exists()?;
        let has_tekken = tekken_path.is_file();

        if has_tekken && !has_hf {
            let tekken = TekkenTokenizer::from_file(&tekken_path)
                .map_err(|error| format!("Load {}: {error}", tekken_path.display()))?;
            let tokenizer = ChatTokenizer::Tekken(tekken);
            let eos = if !generation_config["eos_token_id"].is_null() {
                eos_token_ids(
                    &generation_config,
                    &config,
                    [&tokenizer_config, &compat_config],
                    &tokenizer,
                )?
            } else {
                vec![2]
            };
            let template = if raw {
                ChatTemplate::Raw
            } else {
                ChatTemplate::Mistral5
            };
            if !raw {
                ControlIds::resolve(
                    DialectKind::Mistral5,
                    |token| tokenizer.token_to_id(token),
                    &eos,
                )?;
            }
            let _ = &params_config;
            let generation_defaults = parse_generation_defaults(&generation_config);
            return Ok(Self {
                tokenizer,
                eos_token_ids: eos,
                generation_defaults,
                template,
                gguf_tokens: None,
                image_token: "[IMG]",
                is_deepseek41: false,
                inkling2_ordinary: None,
                deepseek41_literal: None,
            });
        }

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

    pub fn from_gguf(path: &Path, checkpoint: &Checkpoint) -> CliResult<Self> {
        Self::from_gguf_with_raw(path, checkpoint, false)
    }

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

    pub fn is_eos(&self, token: u32) -> bool {
        self.eos_token_ids.contains(&token)
    }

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
            ChatTemplate::Mistral5 => {
                if image_count != 0 {
                    return Err("Mistral 5 accepts text prompts only".into());
                }
                let kind = DialectKind::Mistral5;
                let ids = ControlIds::resolve(
                    kind,
                    |token| self.tokenizer.token_to_id(token),
                    &self.eos_token_ids,
                )?;
                let dialect = Dialect::new(kind, ids)?;
                let mut history = Vec::new();
                if let Some(text) = system {
                    history.push(HistoryItem::System(text.into()));
                }
                history.push(HistoryItem::User(user.into()));
                let options = RenderOptions {
                    thinking: thinking != Some(false),
                    ..RenderOptions::default()
                };
                let plan = dialect.assemble_with_effort(
                    &history,
                    &options,
                    reasoning_effort,
                    &PromptCodec(self),
                )?;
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
            ChatTokenizer::Tekken(tokenizer) => tokenizer.encode_segment(prompt, true),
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

const DS41_IMG: &str = "<｜deepseek_image｜>";

/// A rendered DeepSeek-V4.1 prompt and the byte spans of its control tokens. Text outside the
/// spans encodes as ordinary text, so control spellings that callers supply never become IDs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ds41Prompt {
    pub text: String,
    pub special_spans: Vec<(usize, usize)>,
}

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

fn ds41_image_text_error() -> Box<dyn Error + Send + Sync> {
    format!("Text block contains image placeholder {DS41_IMG}. Images should be separate content blocks.").into()
}

/// Text of the text and image blocks, joined by blank lines. Other block types are dropped.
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
    fn tekken_split_handles_multi_newline_before_multibyte_utf8() {
        let sample = "hello.\n\n机器//中文\r\n\r\n测试";
        let pieces = pretokenize_tekken_v15(sample, DigitGrouping::RightAlignedTriples);
        assert_eq!(pieces.concat(), sample);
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
