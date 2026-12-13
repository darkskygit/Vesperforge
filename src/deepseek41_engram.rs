//! Token compression and row addressing for the DeepSeek V4.1 Engram tables.

use std::{
    collections::HashMap,
    io,
    path::Path,
    sync::atomic::AtomicBool,
};

use tokenizers::{
    NormalizedString, Normalizer,
    normalizers::{
        Lowercase, NFD, NFKC, Replace, Sequence, Strip, StripAccents, replace::ReplacePattern,
    },
};

pub const LAYER_IDS: [usize; 2] = [1, 14];
pub const TABLE_ROWS: [u64; 2] = [384_006_168, 384_016_682];
pub const VOCAB_SIZE: usize = 129_280;
pub const COMPRESSED_VOCAB_SIZE: u32 = 99_092;
pub const PAD_ID: u32 = 2;
pub const BOS_ID: u32 = 0;
pub const IMAGE_ID: u32 = 129_264;

pub const MULTIPLIERS: [[i64; 4]; 2] = [
    [
        76_632_096_046_245,
        4_839_876_093_313,
        35_959_672_319_349,
        73_987_337_458_391,
    ],
    [
        67_716_810_739_261,
        51_510_806_800_915,
        30_921_347_202_721,
        82_619_226_485_591,
    ],
];

pub const PRIMES: [[u64; 24]; 2] = [
    [
        16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
        16_000_183, 16_000_189, 16_000_207, 16_000_211, 16_000_253, 16_000_277, 16_000_289,
        16_000_307, 16_000_321, 16_000_339, 16_000_381, 16_000_393, 16_000_399, 16_000_403,
        16_000_409, 16_000_447, 16_000_463,
    ],
    [
        16_000_477, 16_000_487, 16_000_499, 16_000_507, 16_000_511, 16_000_573, 16_000_609,
        16_000_627, 16_000_667, 16_000_669, 16_000_693, 16_000_697, 16_000_711, 16_000_729,
        16_000_759, 16_000_769, 16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841,
        16_000_877, 16_000_879, 16_000_889,
    ],
];

const fn offsets() -> [[u64; 24]; 2] {
    let mut offsets = [[0; 24]; 2];
    let mut previous_prime = 16_000_000;
    let mut layer = 0;
    while layer < PRIMES.len() {
        let mut head = 0;
        let mut sum = 0;
        while head < PRIMES[layer].len() {
            let prime = PRIMES[layer][head];
            assert!(prime > previous_prime);
            let mut divisor = 2;
            while divisor * divisor <= prime {
                assert!(prime % divisor != 0);
                divisor += 1;
            }
            offsets[layer][head] = sum;
            sum += prime;
            previous_prime = prime;
            head += 1;
        }
        assert!(sum == TABLE_ROWS[layer]);
        let mut shift = 0;
        while shift < MULTIPLIERS[layer].len() {
            let multiplier = MULTIPLIERS[layer][shift];
            assert!(multiplier > 0 && multiplier % 2 == 1);
            assert!(multiplier <= i64::MAX / (COMPRESSED_VOCAB_SIZE as i64 - 1));
            shift += 1;
        }
        layer += 1;
    }
    offsets
}

pub const OFFSETS: [[u64; 24]; 2] = offsets();

pub struct DeepSeek41EngramHasher {
    token_map: Vec<u32>,
    image_token_id: u32,
}

impl DeepSeek41EngramHasher {
    /// Each entry is (raw ID, raw vocabulary piece, single-token decoded text).
    pub fn from_tokenizer_pieces(pieces: &[(u32, String, String)]) -> Result<Self, String> {
        Self::from_geometry(pieces, VOCAB_SIZE, COMPRESSED_VOCAB_SIZE)
    }

    pub(crate) fn from_tokenizer(
        path: &Path, vocabulary: usize, compressed: u32,
    ) -> Result<Self, String> {
        Self::from_tokenizer_cancellable(path, vocabulary, compressed, None)
            .map_err(|err| err.to_string())
    }

    pub(crate) fn from_tokenizer_cancellable(
        path: &Path,
        vocabulary: usize,
        compressed: u32,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Self> {
        crate::weight_digest::check_cancelled(cancel)?;
        let tokenizer = tokenizers::Tokenizer::from_file(path)
            .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
        let mut pieces = Vec::with_capacity(vocabulary);
        for id in 0..vocabulary as u32 {
            if id.is_multiple_of(1024) {
                crate::weight_digest::check_cancelled(cancel)?;
            }
            let raw = tokenizer.id_to_token(id).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, format!("missing Engram token {id}"))
            })?;
            let text = tokenizer
                .decode(&[id], false)
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err.to_string()))?;
            pieces.push((id, raw, text));
        }
        Self::from_geometry_cancellable(&pieces, vocabulary, compressed, cancel)
    }

    /// Identity of the token compression map and row address calculation.
    pub fn table_digest(&self) -> [u8; 32] {
        let mut hash = crate::moss_lora::Sha256::new();
        hash.update(b"vesperforge/deepseek41/engram-hash/v1");
        for multiplier in MULTIPLIERS.into_iter().flatten() {
            hash.update(&multiplier.to_le_bytes());
        }
        for prime in PRIMES.into_iter().flatten() {
            hash.update(&prime.to_le_bytes());
        }
        hash.update(&PAD_ID.to_le_bytes());
        hash.update(&self.image_token_id.to_le_bytes());
        for &token in &self.token_map {
            hash.update(&token.to_le_bytes());
        }
        hash.finalize()
    }

    pub(crate) fn from_geometry(
        pieces: &[(u32, String, String)], vocabulary: usize, compressed: u32,
    ) -> Result<Self, String> {
        Self::from_geometry_cancellable(pieces, vocabulary, compressed, None)
            .map_err(|err| err.to_string())
    }

    pub(crate) fn from_geometry_cancellable(
        pieces: &[(u32, String, String)],
        vocabulary: usize,
        compressed: u32,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<Self> {
        crate::weight_digest::check_cancelled(cancel)?;
        let invalid = |msg: String| io::Error::new(io::ErrorKind::InvalidData, msg);
        if pieces.len() != vocabulary {
            return Err(invalid(format!("expected {vocabulary} Engram tokenizer pieces")));
        }
        let mut ordered: Vec<_> = pieces.iter().collect();
        ordered.sort_unstable_by_key(|piece| piece.0);
        if ordered
            .iter()
            .enumerate()
            .any(|(i, piece)| piece.0 as usize != i)
        {
            return Err(invalid("Engram tokenizer IDs must be dense and unique".into()));
        }
        let normalizer = Sequence::new(vec![
            NFKC.into(),
            NFD.into(),
            StripAccents.into(),
            Lowercase.into(),
            Replace::new(ReplacePattern::Regex(r"[ \t\r\n]+".into()), " ")
                .expect("valid whitespace replacement")
                .into(),
            Replace::new(ReplacePattern::Regex(r"^ $".into()), "\u{e000}")
                .expect("valid space protection")
                .into(),
            Strip::new(true, true).into(),
            Replace::new("\u{e000}", " ")
                .expect("valid literal replacement")
                .into(),
        ]);
        let mut keys = HashMap::new();
        let mut token_map = Vec::with_capacity(vocabulary);
        for (idx, (_, raw, text)) in ordered.into_iter().enumerate() {
            if idx.is_multiple_of(1024) {
                crate::weight_digest::check_cancelled(cancel)?;
            }
            let key = if text.contains('\u{fffd}') {
                raw.clone()
            } else {
                let mut normalized = NormalizedString::from(text.as_str());
                normalizer
                    .normalize(&mut normalized)
                    .map_err(|err| invalid(err.to_string()))?;
                if normalized.get().is_empty() {
                    text.clone()
                } else {
                    normalized.get().to_owned()
                }
            };
            let next = keys.len() as u32;
            token_map.push(*keys.entry(key).or_insert(next));
        }
        if keys.len() as u32 != compressed || token_map[PAD_ID as usize] != PAD_ID {
            return Err(invalid(format!(
                "unexpected Engram compression size {} or pad mapping {}",
                keys.len(),
                token_map[PAD_ID as usize]
            )));
        }
        Ok(Self { token_map, image_token_id: IMAGE_ID })
    }

    pub fn with_image_token_id(mut self, image_token_id: u32) -> Self {
        self.image_token_id = image_token_id;
        self
    }

    pub fn image_token_id(&self) -> u32 {
        self.image_token_id
    }

    pub fn token_map(&self) -> &[u32] {
        &self.token_map
    }

    /// Carry contains raw token IDs from oldest to newest. Use None for image positions.
    /// A BOS token contributes to the hash and blocks any older positions.
    pub fn hash_rows(
        &self,
        layer_idx: usize,
        tokens: &[u32],
        mut history3: [Option<u32>; 3],
        is_image: &[bool],
    ) -> Vec<[u64; 24]> {
        let layer = LAYER_IDS
            .iter()
            .position(|&id| id == layer_idx)
            .expect("Engram hashes require layer 1 or 14");
        assert!(
            is_image.is_empty() || tokens.len() == is_image.len(),
            "invalid Engram image mask"
        );
        tokens
            .iter()
            .enumerate()
            .map(|(index, &raw_id)| {
                let current = (raw_id != self.image_token_id
                    && !is_image.get(index).copied().unwrap_or(false))
                .then_some(raw_id);
                let previous = [current, history3[2], history3[1], history3[0]];
                history3 = [history3[1], history3[2], current];

                let mut blocked = false;
                let mut rolling = 0;
                let mut rows = [0; 24];
                for (shift, id) in previous.into_iter().enumerate() {
                    blocked |= id.is_none() || id == Some(self.image_token_id);
                    let token = if blocked {
                        PAD_ID
                    } else {
                        self.token_map[id.unwrap() as usize]
                    };
                    rolling ^= u64::from(token) * MULTIPLIERS[layer][shift] as u64;
                    if shift != 0 {
                        for (head, row) in rows.iter_mut().enumerate().skip((shift - 1) * 8).take(8)
                        {
                            *row = OFFSETS[layer][head] + rolling % PRIMES[layer][head];
                        }
                    }
                    blocked |= id == Some(BOS_ID);
                }
                rows
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_image_marker_in_carry_blocks_older_tokens() {
        let hasher = DeepSeek41EngramHasher {
            token_map: (0..8).collect(),
            image_token_id: IMAGE_ID,
        };
        let blocked = hasher.hash_rows(1, &[5], [None; 3], &[]);
        let after_image = hasher.hash_rows(1, &[5], [Some(6), Some(7), Some(IMAGE_ID)], &[]);
        assert_eq!(blocked, after_image);
        let custom = hasher.with_image_token_id(4);
        let after_custom = custom.hash_rows(1, &[5], [Some(6), Some(7), Some(4)], &[]);
        assert_eq!(blocked, after_custom);
    }

    #[test]
    fn tokenizer_and_geometry_decode_observe_cancellation() {
        let cancel = AtomicBool::new(true);
        let pieces: Vec<(u32, String, String)> = (0..8)
            .map(|id| (id, format!("t{id}"), format!("t{id}")))
            .collect();
        let err = DeepSeek41EngramHasher::from_geometry_cancellable(&pieces, 8, 8, Some(&cancel))
            .err()
            .expect("cancelled geometry build must abort");
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);

        let err = DeepSeek41EngramHasher::from_tokenizer_cancellable(
            Path::new("/nonexistent/tokenizer.json"),
            VOCAB_SIZE,
            COMPRESSED_VOCAB_SIZE,
            Some(&cancel),
        )
        .err()
        .expect("cancelled tokenizer decode must abort before reading file");
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    }
}
