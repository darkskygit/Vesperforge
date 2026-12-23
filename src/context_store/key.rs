use std::ffi::c_void;
use std::io;

pub const ATTENTION_TOKENS: u64 = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct CcSha256Ctx([u32; 26]);

unsafe extern "C" {
    fn CC_SHA256_Init(c: *mut u32) -> i32;
    fn CC_SHA256_Update(c: *mut u32, data: *const c_void, len: u32) -> i32;
    fn CC_SHA256_Final(md: *mut u8, c: *mut u32) -> i32;
}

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

/// Pre-hashed domain prefix state for deriving multiple block and anchor keys
/// without reallocating or rehashing the invariant header.
#[derive(Clone, Copy)]
pub struct PreparedKeyDomain {
    prefix_ctx: CcSha256Ctx,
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
    pub fn prepare(&self) -> PreparedKeyDomain {
        let mut ctx = CcSha256Ctx([0; 26]);
        let tag = b"vesperforge/context-key/v1";
        // SAFETY: ctx, tag, weights and domain slices are valid for the duration of each call.
        unsafe {
            CC_SHA256_Init(ctx.0.as_mut_ptr());
            CC_SHA256_Update(ctx.0.as_mut_ptr(), tag.as_ptr().cast(), tag.len() as u32);
            CC_SHA256_Update(ctx.0.as_mut_ptr(), self.weights.as_ptr().cast(), self.weights.len() as u32);
            for field in [self.precision_plan, self.dialect] {
                let len = (field.len() as u64).to_le_bytes();
                CC_SHA256_Update(ctx.0.as_mut_ptr(), len.as_ptr().cast(), len.len() as u32);
                let field_len = u32::try_from(field.len()).expect("key domain field fits in u32");
                CC_SHA256_Update(ctx.0.as_mut_ptr(), field.as_ptr().cast(), field_len);
            }
        }
        PreparedKeyDomain { prefix_ctx: ctx }
    }

    pub fn attention(
        &self,
        parent: Option<BlockKey>,
        end: u64,
        tokens: &[u32; ATTENTION_TOKENS as usize],
        features: &[[u8; 32]],
    ) -> io::Result<RecordId> {
        self.prepare().attention(parent, end, tokens, features)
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
        self.prepare().anchor(parent, end, tail, features)
    }
}

impl PreparedKeyDomain {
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
        let mut ctx = self.prefix_ctx;
        let mut header = [0u8; 50];
        header[0] = kind as u8;
        header[1..9].copy_from_slice(&end.to_le_bytes());
        let offset = if let Some(parent) = parent {
            header[9] = 1;
            header[10..42].copy_from_slice(&parent.0);
            42
        } else {
            header[9] = 0;
            10
        };
        header[offset..offset + 8].copy_from_slice(&(tokens.len() as u64).to_le_bytes());
        let header_len = offset + 8;

        let mut digest = [0u8; 32];
        // SAFETY: ctx, header, tokens, features and digest live for the duration of each call.
        unsafe {
            CC_SHA256_Update(ctx.0.as_mut_ptr(), header.as_ptr().cast(), header_len as u32);
            if !tokens.is_empty() {
                #[cfg(target_endian = "little")]
                {
                    let byte_len = u32::try_from(tokens.len() * std::mem::size_of::<u32>())
                        .expect("token slice fits in SHA-256 update");
                    CC_SHA256_Update(ctx.0.as_mut_ptr(), tokens.as_ptr().cast(), byte_len);
                }
                #[cfg(not(target_endian = "little"))]
                {
                    let mut buf = [0u8; 1024];
                    for chunk in tokens.chunks(256) {
                        for (i, token) in chunk.iter().enumerate() {
                            buf[i * 4..(i + 1) * 4].copy_from_slice(&token.to_le_bytes());
                        }
                        CC_SHA256_Update(ctx.0.as_mut_ptr(), buf.as_ptr().cast(), (chunk.len() * 4) as u32);
                    }
                }
            }
            let flen = (features.len() as u64).to_le_bytes();
            CC_SHA256_Update(ctx.0.as_mut_ptr(), flen.as_ptr().cast(), flen.len() as u32);
            if !features.is_empty() {
                let byte_len = u32::try_from(features.len() * 32)
                    .expect("feature slice fits in SHA-256 update");
                CC_SHA256_Update(ctx.0.as_mut_ptr(), features.as_ptr().cast(), byte_len);
            }
            CC_SHA256_Final(digest.as_mut_ptr(), ctx.0.as_mut_ptr());
        }
        RecordId {
            key: BlockKey(digest),
            kind,
            end,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context_store::crypto::sha256;

    fn reference_derive(
        domain: &KeyDomain<'_>,
        kind: PayloadKind,
        parent: Option<BlockKey>,
        end: u64,
        tokens: &[u32],
        features: &[[u8; 32]],
    ) -> RecordId {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"vesperforge/context-key/v1");
        bytes.extend_from_slice(&domain.weights);
        for field in [domain.precision_plan, domain.dialect] {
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

    #[test]
    fn prepared_domain_matches_reference_sha256_for_attention_and_anchor_chains() {
        let domain = KeyDomain {
            weights: [0x5a; 32],
            precision_plan: b"qwen38-27b/exact/v1/kv=bf16",
            dialect: b"vesperforge/session-snapshot/v3-nax",
        };
        let prepared = domain.prepare();
        let mut parent = None;
        for block_idx in 0..16u64 {
            let mut tokens = [0u32; ATTENTION_TOKENS as usize];
            for (i, slot) in tokens.iter_mut().enumerate() {
                *slot = ((block_idx as u32) * 257 + (i as u32) * 13) % 248_000;
            }
            let end = (block_idx + 1) * ATTENTION_TOKENS;
            let got = prepared.attention(parent, end, &tokens, &[]).unwrap();
            let want = reference_derive(&domain, PayloadKind::Attention, parent, end, &tokens, &[]);
            assert_eq!(got, want);
            assert_eq!(domain.attention(parent, end, &tokens, &[]).unwrap(), want);
            parent = Some(got.key);

            let feat = [[block_idx as u8; 32], [0xff; 32]];
            let got_anchor = prepared.anchor(parent, end, &[], &feat).unwrap();
            let want_anchor = reference_derive(&domain, PayloadKind::Anchor, parent, end, &[], &feat);
            assert_eq!(got_anchor, want_anchor);
            assert_eq!(domain.anchor(parent, end, &[], &feat).unwrap(), want_anchor);
        }

        let tail = [11u32, 22, 33, 44, 55];
        let unaligned_end = 16 * ATTENTION_TOKENS + tail.len() as u64;
        let got_tail = prepared.anchor(parent, unaligned_end, &tail, &[]).unwrap();
        let want_tail = reference_derive(&domain, PayloadKind::Anchor, parent, unaligned_end, &tail, &[]);
        assert_eq!(got_tail, want_tail);

        let root_tail = [7u32, 8, 9];
        let got_root_tail = prepared.anchor(None, root_tail.len() as u64, &root_tail, &[]).unwrap();
        let want_root_tail = reference_derive(&domain, PayloadKind::Anchor, None, root_tail.len() as u64, &root_tail, &[]);
        assert_eq!(got_root_tail, want_root_tail);
    }
}
