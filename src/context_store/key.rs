use super::crypto::sha256;
use std::io;

pub const ATTENTION_TOKENS: u64 = 256;

/// A cache identity is stable across prefill and decode scheduling choices.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BlockKey(pub [u8; 32]);

/// The caller serializes the effective precision plan and normalized dialect
/// configuration canonically. No batch shape belongs in either field.
pub struct KeyDomain<'a> {
    pub weights: [u8; 32],
    pub precision_plan: &'a [u8],
    pub dialect: &'a [u8],
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum PayloadKind {
    /// Aligned attention, including KV, QSA metadata and MLA latent/pool rows.
    Attention = 1,
    /// Complete recurrent checkpoint including FP32 state and convolution
    /// tails, plus model-specific PLE and MTP state.
    Anchor = 2,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RecordId {
    pub key: BlockKey,
    pub kind: PayloadKind,
    /// Exclusive absolute token position of the block or anchor.
    pub end: u64,
}

impl KeyDomain<'_> {
    pub fn attention(
        &self,
        parent: Option<BlockKey>,
        end: u64,
        tokens: &[u32; ATTENTION_TOKENS as usize],
        features: &[[u8; 32]],
    ) -> io::Result<RecordId> {
        if end == 0
            || !end.is_multiple_of(ATTENTION_TOKENS)
            || (end > ATTENTION_TOKENS) != parent.is_some()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid aligned attention prefix",
            ));
        }
        Ok(self.derive(PayloadKind::Attention, parent, end, tokens, features))
    }

    /// The parent commits the aligned prefix. Include the exact tokens and
    /// feature digests since that parent when capturing an unaligned anchor.
    pub fn anchor(
        &self,
        parent: Option<BlockKey>,
        end: u64,
        tail: &[u32],
        features: &[[u8; 32]],
    ) -> io::Result<RecordId> {
        let expected_tail = (end % ATTENTION_TOKENS) as usize;
        if tail.len() != expected_tail || ((end >= ATTENTION_TOKENS) != parent.is_some()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "incomplete anchor prefix",
            ));
        }
        Ok(self.derive(PayloadKind::Anchor, parent, end, tail, features))
    }

    fn derive(
        &self,
        kind: PayloadKind,
        parent: Option<BlockKey>,
        end: u64,
        tokens: &[u32],
        features: &[[u8; 32]],
    ) -> RecordId {
        let cap = 26
            + self.weights.len()
            + 8 + self.precision_plan.len()
            + 8 + self.dialect.len()
            + 1 + 8 + 1
            + usize::from(parent.is_some()) * 32
            + 8 + tokens.len() * 4
            + 8 + features.len() * 32;
        let mut bytes = Vec::with_capacity(cap);
        bytes.extend_from_slice(b"vesperforge/context-key/v1");
        bytes.extend_from_slice(&self.weights);
        for field in [self.precision_plan, self.dialect] {
            bytes.extend_from_slice(&(field.len() as u64).to_le_bytes());
            bytes.extend_from_slice(field);
        }
        bytes.push(kind as u8);
        bytes.extend_from_slice(&end.to_le_bytes());
        bytes.push(u8::from(parent.is_some()));
        if let Some(parent) = parent {
            bytes.extend_from_slice(&parent.0);
        }
        bytes.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for token in tokens {
            bytes.extend_from_slice(&token.to_le_bytes());
        }
        bytes.extend_from_slice(&(features.len() as u64).to_le_bytes());
        for feature in features {
            bytes.extend_from_slice(feature);
        }
        RecordId {
            key: BlockKey(sha256(&bytes)),
            kind,
            end,
        }
    }
}
