//! Streaming quantization for NemoChonk checkpoints.
//!
//! Supports three recipes on NemoChonk checkpoints:
//! * `oq3h`: 3-bit FITQ T3 trellis routed experts with bidirectional Hadamard rotations
//!   and lossless MXFP8 repacking of block-FP8 projections.
//! * `oq3e`: unrotated 3-bit MLX affine routed experts (`group_size` 128 or 64) with
//!   lossless MXFP8 repacking of block-FP8 projections.
//! * `lossless`: preserves native MXFP4 routed experts and repacks block-FP8 projections
//!   into MXFP8.
//!
//! Layers stream one folded block at a time through `SafeTensorsWriter` and commit to
//! `journal.json` so interrupted runs resume cleanly with identical output bytes.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Write,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
};

use rayon::prelude::*;
use serde_json::{Map, Value, json};

use super::{
    Options, Point, Recipe, Report, Target,
    journal::{self, Journal, JournalState, OutputFile, Phase, TargetMode},
    source::{self, ShardSource, SourceTensor},
    writer::{self, SafeTensorsWriter, TensorSpec},
};
use crate::{
    moss_lora::{hex_sha256, sha256_bytes},
    nemochonk_loader::{
        FoldedBlock, NemoChonkParams, RoutedExpertStorage, bf16_to_f32, dequant_fp8_e4m3,
        f32_to_bf16_rne, is_skipped_non_trunk_key, pack_block_fp8_to_mxfp8, ue8m0_to_f32,
        validate_weight_map,
    },
    quant_config::{OqhConfig, Quantization, TrellisCode},
};

/// OCP FP4 E2M1 magnitude lookup table matching `dsv41_decode_fp4_e2m1`.
pub const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

/// FITQ T3 codebook centre (`32347 / 256`).
pub const T3_CENTRE: f32 = 32347.0 / 256.0;
const T3_CENTRE_F64: f64 = 32347.0 / 256.0;
const T3_SIGMA: f32 = 55.4391;
const T3_ROT_IN: usize = 256;
const T3_ROT_OUT: usize = 128;
const T3_WORDS_PER_TILE: usize = 24;
const T3_SEAM_TOP_K: usize = 32;

/// FITQ T3 phase multipliers matching `trellis_reference::value_word`.
pub const T3_SYAV: [u32; 4] = [0x229c_08b7, 0x1721_c301, 0x1cbe_79b1, 0xef93_fded];

/// Word permutation for T3 32-tile column-block repacking.
const T3_LEAD: [usize; T3_WORDS_PER_TILE] = [
    0, 1, 2, 3, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20, 21, 4, 5, 10, 11, 16, 17, 22, 23,
];

const CHUNK_BYTES: usize = 8 * 1024 * 1024;
const MAX_PARALLEL_EXPERTS: usize = 16;

/// Upper bound on FITQ T3 trellis beam width accepted by CLI and encoder.
pub const MAX_TRELLIS_BEAM: usize = 64;

/// Output key suffix used for MXFP8 scales repacked from `.qscale_weight` projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QscaleSuffix {
    /// Keep `.qscale_weight` so output passes the current loader key validation unchanged.
    #[default]
    QscaleWeight,
    /// Emit `.scales` for standard MLX naming.
    Scales,
}

impl QscaleSuffix {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::QscaleWeight => "qscale_weight",
            Self::Scales => "scales",
        }
    }
}

/// Settings specific to NemoChonk quantization recipes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkOptions {
    /// Group size for `oq3e` affine quantization (128 or 64).
    pub group_size: usize,
    /// Beam width for `oq3h` FITQ T3 trellis search.
    pub trellis_beam: usize,
    /// Copy non-trunk vision and MTP tensors instead of dropping them.
    pub keep_non_trunk: bool,
    /// Suffix emitted for MXFP8 block scales.
    pub qscale_suffix: QscaleSuffix,
}

impl Default for NemoChonkOptions {
    fn default() -> Self {
        Self {
            group_size: 128,
            trellis_beam: 1,
            keep_non_trunk: false,
            qscale_suffix: QscaleSuffix::QscaleWeight,
        }
    }
}

/// Returns true when the source checkpoint metadata identifies NemoChonk.
pub(crate) fn is_nemochonk_source(source: &ShardSource) -> bool {
    let raw = source.params().unwrap_or_else(|| source.config());
    serde_json::from_slice::<Value>(raw)
        .map(|val| NemoChonkParams::recognizes(&val))
        .unwrap_or(false)
}

/// Decode one 4-bit OCP FP4 E2M1 code to F32.
#[inline]
pub fn decode_fp4_e2m1(bits: u8) -> f32 {
    E2M1_LUT[(bits & 0x0f) as usize]
}

/// Decode one OCP MX UE8M0 scale byte to F32 matching `dsv41_decode_e8m0`.
#[inline]
pub fn decode_e8m0(bits: u8) -> f32 {
    let u = match bits {
        0x00 => 0x0040_0000u32,
        0xff => 0x7fc0_0000u32,
        b => (b as u32) << 23,
    };
    f32::from_bits(u)
}

/// Dequantize a row-major MXFP4 matrix (`[rows, cols / 2]` nibbles, `[rows, cols / 32]` UE8M0) to F32.
pub fn dequant_mxfp4_matrix(
    weights: &[u8],
    scales: &[u8],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
        return Err(format!("invalid MXFP4 matrix shape [{rows}, {cols}]"));
    }
    let expected_w = rows
        .checked_mul(cols / 2)
        .ok_or_else(|| "MXFP4 weight length overflow".to_owned())?;
    let expected_s = rows
        .checked_mul(cols / 32)
        .ok_or_else(|| "MXFP4 scale length overflow".to_owned())?;
    if weights.len() != expected_w {
        return Err(format!(
            "MXFP4 weight byte length {} does not match {expected_w}",
            weights.len()
        ));
    }
    if scales.len() != expected_s {
        return Err(format!(
            "MXFP4 scale byte length {} does not match {expected_s}",
            scales.len()
        ));
    }
    let blocks = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let w_row = &weights[r * (cols / 2)..(r + 1) * (cols / 2)];
        let s_row = &scales[r * blocks..(r + 1) * blocks];
        let o_row = &mut out[r * cols..(r + 1) * cols];
        for (b, &sb) in s_row.iter().enumerate() {
            if sb == 0xff {
                return Err(format!("MXFP4 scale at ({r}, {b}) is 0xff (NaN)"));
            }
            let scale = decode_e8m0(sb);
            let w_blk = &w_row[b * 16..(b + 1) * 16];
            let o_blk = &mut o_row[b * 32..(b + 1) * 32];
            for (j, &byte) in w_blk.iter().enumerate() {
                o_blk[2 * j] = decode_fp4_e2m1(byte & 0x0f) * scale;
                o_blk[2 * j + 1] = decode_fp4_e2m1(byte >> 4) * scale;
            }
        }
    }
    Ok(out)
}

/// Pack 3-bit unsigned codes (`0..=7`) into little-endian U32 words matching `dsv41_qdot_b3_reg`.
pub fn pack_affine_3bit_codes(codes: &[u8]) -> Result<Vec<u32>, String> {
    if !codes.len().is_multiple_of(32) {
        return Err(format!(
            "3-bit affine code length {} must be a multiple of 32",
            codes.len()
        ));
    }
    let mut out = Vec::with_capacity(codes.len() / 32 * 3);
    for chunk in codes.chunks_exact(32) {
        let mut bytes = [0u8; 12];
        for g in 0..4 {
            let q = &chunk[g * 8..(g + 1) * 8];
            let b = &mut bytes[g * 3..(g + 1) * 3];
            b[0] = (q[0] & 7) | ((q[1] & 7) << 3) | ((q[2] & 3) << 6);
            b[1] = ((q[2] >> 2) & 1) | ((q[3] & 7) << 1) | ((q[4] & 7) << 4) | ((q[5] & 1) << 7);
            b[2] = ((q[5] >> 1) & 3) | ((q[6] & 7) << 2) | ((q[7] & 7) << 5);
        }
        for w in bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
    }
    Ok(out)
}

/// Unpack little-endian U32 3-bit affine words back to 3-bit codes (`0..=7`).
pub fn unpack_affine_3bit_codes(words: &[u32], count: usize) -> Result<Vec<u8>, String> {
    if !count.is_multiple_of(32) || words.len() != count / 32 * 3 {
        return Err(format!(
            "invalid 3-bit affine word length {} for {count} codes",
            words.len()
        ));
    }
    let mut out = Vec::with_capacity(count);
    for wchunk in words.chunks_exact(3) {
        let mut bytes = [0u8; 12];
        for (i, &w) in wchunk.iter().enumerate() {
            bytes[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
        }
        for b in bytes.chunks_exact(3) {
            out.push(b[0] & 7);
            out.push((b[0] >> 3) & 7);
            out.push(((b[0] >> 6) & 3) | ((b[1] & 1) << 2));
            out.push((b[1] >> 1) & 7);
            out.push((b[1] >> 4) & 7);
            out.push(((b[1] >> 7) & 1) | ((b[2] & 3) << 1));
            out.push((b[2] >> 2) & 7);
            out.push((b[2] >> 5) & 7);
        }
    }
    Ok(out)
}

/// Quantize a row-major F32 matrix into unrotated 3-bit MLX affine weights, BF16 scales and biases.
pub fn quantize_affine_3bit_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<(Vec<u32>, Vec<u16>, Vec<u16>), String> {
    if !matches!(group_size, 64 | 128) {
        return Err(format!("affine group_size must be 64 or 128, got {group_size}"));
    }
    if rows == 0 || cols == 0 || !cols.is_multiple_of(group_size) || !cols.is_multiple_of(32) {
        return Err(format!(
            "invalid affine matrix shape [{rows}, {cols}] for group_size {group_size}"
        ));
    }
    if weights.len() != rows * cols {
        return Err(format!(
            "weight slice length {} does not match [{rows}, {cols}]",
            weights.len()
        ));
    }
    if let Some(idx) = weights.iter().position(|v| !v.is_finite()) {
        return Err(format!("non-finite weight at index {idx}"));
    }
    const ALPHAS: [f64; 4] = [1.0, 0.96, 0.92, 0.88];
    let groups_per_row = cols / group_size;
    let words_per_row = (cols / 32) * 3;
    let mut packed = Vec::with_capacity(rows * words_per_row);
    let mut scales = Vec::with_capacity(rows * groups_per_row);
    let mut biases = Vec::with_capacity(rows * groups_per_row);
    let mut row_codes = vec![0u8; cols];
    let mut best_group_codes = vec![0u8; group_size];
    let mut trial_codes = vec![0u8; group_size];

    for r in 0..rows {
        let row = &weights[r * cols..(r + 1) * cols];
        for g in 0..groups_per_row {
            let group = &row[g * group_size..(g + 1) * group_size];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            for &v in group {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }
            if !min_v.is_finite() || !max_v.is_finite() || max_v <= min_v {
                let b_u16 = f32_to_bf16_rne(if min_v.is_finite() { min_v } else { 0.0 });
                scales.push(0u16);
                biases.push(b_u16);
                row_codes[g * group_size..(g + 1) * group_size].fill(0);
                continue;
            }
            let mid = 0.5 * (min_v as f64 + max_v as f64);
            let half = 0.5 * (max_v as f64 - min_v as f64);
            let mut best_err = f64::INFINITY;
            let mut best_s_u16 = 0u16;
            let mut best_b_u16 = 0u16;
            best_group_codes.fill(0);
            for &alpha in &ALPHAS {
                let lo = mid - alpha * half;
                let hi = mid + alpha * half;
                let s_u16 = f32_to_bf16_rne(((hi - lo) / 7.0) as f32);
                let b_u16 = f32_to_bf16_rne(lo as f32);
                let s = bf16_to_f32(s_u16) as f64;
                let b = bf16_to_f32(b_u16) as f64;
                let inv_s = if s > 0.0 && s.is_finite() { 1.0 / s } else { 0.0 };
                let mut err = 0.0f64;
                for (i, &v) in group.iter().enumerate() {
                    let vf = v as f64;
                    let q = if inv_s > 0.0 {
                        ((vf - b) * inv_s).round().clamp(0.0, 7.0) as u8
                    } else {
                        0
                    };
                    trial_codes[i] = q;
                    let recon = s * (q as f64) + b;
                    let diff = vf - recon;
                    err += diff * diff;
                }
                if err < best_err {
                    best_err = err;
                    best_s_u16 = s_u16;
                    best_b_u16 = b_u16;
                    best_group_codes.copy_from_slice(&trial_codes);
                }
            }
            scales.push(best_s_u16);
            biases.push(best_b_u16);
            row_codes[g * group_size..(g + 1) * group_size].copy_from_slice(&best_group_codes);
        }
        let row_words = pack_affine_3bit_codes(&row_codes)?;
        packed.extend_from_slice(&row_words);
    }
    Ok((packed, scales, biases))
}

/// Dequantize a 3-bit MLX affine matrix back to F32 for verification and tests.
pub fn dequant_affine_3bit_matrix(
    words: &[u32],
    scales_bf16: &[u16],
    biases_bf16: &[u16],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> Result<Vec<f32>, String> {
    if !matches!(group_size, 64 | 128) || !cols.is_multiple_of(group_size) || !cols.is_multiple_of(32) {
        return Err(format!(
            "invalid affine dequant shape [{rows}, {cols}] with group_size {group_size}"
        ));
    }
    let groups_per_row = cols / group_size;
    let words_per_row = (cols / 32) * 3;
    if words.len() != rows * words_per_row
        || scales_bf16.len() != rows * groups_per_row
        || biases_bf16.len() != rows * groups_per_row
    {
        return Err("affine dequant buffer length mismatch".into());
    }
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let codes = unpack_affine_3bit_codes(
            &words[r * words_per_row..(r + 1) * words_per_row],
            cols,
        )?;
        for g in 0..groups_per_row {
            let s = bf16_to_f32(scales_bf16[r * groups_per_row + g]);
            let b = bf16_to_f32(biases_bf16[r * groups_per_row + g]);
            for i in 0..group_size {
                let col = g * group_size + i;
                out[r * cols + col] = ((s as f64) * (codes[col] as f64) + (b as f64)) as f32;
            }
        }
    }
    Ok(out)
}

/// Decode one 4-byte FITQ T3 value word at `quad` (`0..64`) from a canonical 24-word tile.
#[inline]
pub fn t3_value_word(tile: &[u32; T3_WORDS_PER_TILE], quad: usize) -> u32 {
    let end = (quad + 1) * 12;
    let high = (end / 32 + T3_WORDS_PER_TILE - 1) % T3_WORDS_PER_TILE;
    let shift = end % 32;
    let mut state = tile[high];
    if shift != 0 {
        state = (state << shift) | (tile[(high + 1) % T3_WORDS_PER_TILE] >> (32 - shift));
    }
    let r = state.wrapping_mul(T3_SYAV[quad & 3]);
    r.wrapping_add((r & 0x8787_8787).wrapping_mul(17))
}

/// Repack canonical 24-word T3 tiles into disk 32-tile column-block order.
pub fn repack_t3(n: usize, k: usize, source: &[u32]) -> Result<Vec<u32>, String> {
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return Err(format!("invalid T3 matrix shape [{n}, {k}]"));
    }
    let row_tiles = n / 16;
    let col_tiles = k / 16;
    let expected = row_tiles * col_tiles * T3_WORDS_PER_TILE;
    if source.len() != expected {
        return Err(format!(
            "T3 source word count {} does not match {expected}",
            source.len()
        ));
    }
    let mut packed = Vec::with_capacity(expected);
    for row in 0..row_tiles {
        for first in (0..col_tiles).step_by(32) {
            let limit = (first + 32).min(col_tiles);
            for w in (0..T3_WORDS_PER_TILE).step_by(4) {
                for col in first..limit {
                    let base = (row * col_tiles + col) * T3_WORDS_PER_TILE;
                    for i in 0..4 {
                        packed.push(source[base + T3_LEAD[w + i]]);
                    }
                }
            }
        }
    }
    Ok(packed)
}

/// Read one canonical 24-word T3 tile from disk-packed 32-tile column-block layout.
pub fn read_t3_tile(
    packed: &[u32],
    k: usize,
    row_tile: usize,
    col_tile: usize,
) -> [u32; T3_WORDS_PER_TILE] {
    let tiles = k / 16;
    let start = (col_tile / 32) * 32;
    let stride = 32usize.min(tiles - start);
    let lane = col_tile - start;
    let base = (row_tile * tiles + start) * T3_WORDS_PER_TILE;
    let mut tile = [0u32; T3_WORDS_PER_TILE];
    for group in 0..4 {
        for w in 0..6 {
            let in_tile = group * 6 + w;
            let ordered = if w < 4 {
                4 * group + w
            } else {
                16 + group * 2 + (w - 4)
            };
            tile[in_tile] = packed[base + ((ordered / 4) * stride + lane) * 4 + (ordered % 4)];
        }
    }
    tile
}

/// Unpack a disk-ordered T3 matrix into row-major U8 codebook bytes (`[n, k]`).
pub fn unpack_t3(n: usize, k: usize, packed: &[u32]) -> Result<Vec<u8>, String> {
    if n == 0 || k == 0 || !n.is_multiple_of(16) || !k.is_multiple_of(16) {
        return Err(format!("invalid T3 matrix shape [{n}, {k}]"));
    }
    let expected = (n / 16) * (k / 16) * T3_WORDS_PER_TILE;
    if packed.len() != expected {
        return Err(format!(
            "T3 packed word count {} does not match {expected}",
            packed.len()
        ));
    }
    let mut q = vec![0u8; n * k];
    for row in 0..(n / 16) {
        for col in 0..(k / 16) {
            let tile = read_t3_tile(packed, k, row, col);
            for quad in 0..64 {
                let value = t3_value_word(&tile, quad);
                let offset = (16 * row + quad / 4) * k + 16 * col + 4 * (quad % 4);
                q[offset] = (value & 0xff) as u8;
                q[offset + 1] = ((value >> 8) & 0xff) as u8;
                q[offset + 2] = ((value >> 16) & 0xff) as u8;
                q[offset + 3] = ((value >> 24) & 0xff) as u8;
            }
        }
    }
    Ok(q)
}

/// In-place unnormalized Fast Walsh-Hadamard Transform across blocks of `block`.
pub fn fwht_in_place(values: &mut [f32], block: usize) {
    debug_assert!(block.is_power_of_two() && values.len().is_multiple_of(block));
    for chunk in values.chunks_exact_mut(block) {
        let mut half = 1usize;
        while half < block {
            let step = half * 2;
            let mut i = 0usize;
            while i < block {
                for j in i..(i + half) {
                    let a = chunk[j];
                    let b = chunk[j + half];
                    chunk[j] = a + b;
                    chunk[j + half] = a - b;
                }
                i += step;
            }
            half = step;
        }
    }
}

/// Apply bit-packed diagonal signs (`1` means negate, `0` keeps sign) in place.
pub fn apply_signs_in_place(values: &mut [f32], signs: &[u32]) {
    debug_assert_eq!(signs.len(), values.len() / 32);
    for (i, v) in values.iter_mut().enumerate() {
        let bit = ((signs[i / 32] >> (i % 32)) & 1u32) << 31;
        *v = f32::from_bits(v.to_bits() ^ bit);
    }
}

/// Apply column-wise unnormalized FWHT of height `block` to a row-major `[rows, cols]` matrix.
fn fwht_columns_in_place(matrix: &mut [f32], rows: usize, cols: usize, block: usize) {
    debug_assert!(block.is_power_of_two() && rows.is_multiple_of(block));
    for r0 in (0..rows).step_by(block) {
        let mut half = 1usize;
        while half < block {
            let step = half * 2;
            let mut i = 0usize;
            while i < block {
                for j in i..(i + half) {
                    let ra = r0 + j;
                    let rb = ra + half;
                    let (lo, hi) = matrix.split_at_mut(rb * cols);
                    let row_a = &mut lo[ra * cols..(ra + 1) * cols];
                    let row_b = &mut hi[..cols];
                    for k in 0..cols {
                        let a = row_a[k];
                        let b = row_b[k];
                        row_a[k] = a + b;
                        row_b[k] = a - b;
                    }
                }
                i += step;
            }
            half = step;
        }
    }
}

/// Deterministic SHA-256 bit-packed input signs for one T3 projection (`[cols / 256, 8]` flattened).
pub fn deterministic_isign(layer: usize, role: &str, expert_tag: &str, cols: usize) -> Vec<u32> {
    assert!(cols.is_multiple_of(T3_ROT_IN));
    let blocks = cols / T3_ROT_IN;
    let mut out = Vec::with_capacity(blocks * 8);
    for blk in 0..blocks {
        let msg = format!("vesperforge:nemochonk:t3:{layer}:{role}:isign:{expert_tag}:{blk}");
        let digest = sha256_bytes(msg.as_bytes());
        for w in digest.chunks_exact(4) {
            out.push(u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
    }
    out
}

/// Deterministic SHA-256 bit-packed output signs for one T3 projection (`[rows / 128, 4]` flattened).
pub fn deterministic_osign(layer: usize, role: &str, expert_tag: &str, rows: usize) -> Vec<u32> {
    assert!(rows.is_multiple_of(T3_ROT_OUT));
    let blocks = rows / T3_ROT_OUT;
    let mut out = Vec::with_capacity(blocks * 4);
    for blk in 0..blocks {
        let msg = format!("vesperforge:nemochonk:t3:{layer}:{role}:osign:{expert_tag}:{blk}");
        let digest = sha256_bytes(msg.as_bytes());
        for w in digest[..16].chunks_exact(4) {
            out.push(u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
        }
    }
    out
}

#[inline]
fn fill_quad_luts(targets: [f32; 4]) -> [[f32; 256]; 4] {
    let mut luts = [[0.0f32; 256]; 4];
    for c in 0..4 {
        let t = targets[c];
        let lut = &mut luts[c];
        for (q, slot) in lut.iter_mut().enumerate() {
            let d = (q as f32) - t;
            *slot = d * d;
        }
    }
    luts
}

#[inline]
fn quad_err(v: u32, luts: &[[f32; 256]; 4]) -> f32 {
    luts[0][(v & 0xff) as usize]
        + luts[1][((v >> 8) & 0xff) as usize]
        + luts[2][((v >> 16) & 0xff) as usize]
        + luts[3][(v >> 24) as usize]
}

#[inline]
fn quad_target(tile: &[[f32; 16]; 16], quad: usize) -> [f32; 4] {
    let r = quad / 4;
    let c = (quad % 4) * 4;
    [tile[r][c], tile[r][c + 1], tile[r][c + 2], tile[r][c + 3]]
}

fn pack_exts_to_tile(exts: &[u16; 64]) -> [u32; T3_WORDS_PER_TILE] {
    let mut tile = [0u32; T3_WORDS_PER_TILE];
    for g in 0..8 {
        let e = &exts[g * 8..(g + 1) * 8];
        let e0 = e[0] as u32;
        let e1 = e[1] as u32;
        let e2 = e[2] as u32;
        let e3 = e[3] as u32;
        let e4 = e[4] as u32;
        let e5 = e[5] as u32;
        let e6 = e[6] as u32;
        let e7 = e[7] as u32;
        tile[g * 3] = (e0 << 20) | (e1 << 8) | (e2 >> 4);
        tile[g * 3 + 1] = ((e2 & 0x0f) << 28) | (e3 << 16) | (e4 << 4) | (e5 >> 8);
        tile[g * 3 + 2] = ((e5 & 0xff) << 24) | (e6 << 12) | e7;
    }
    tile
}

fn decode_tile_bytes(tile: &[u32; T3_WORDS_PER_TILE]) -> [u8; 256] {
    let mut out = [0u8; 256];
    for quad in 0..64 {
        let value = t3_value_word(tile, quad);
        let offset = (quad / 4) * 16 + (quad % 4) * 4;
        out[offset] = (value & 0xff) as u8;
        out[offset + 1] = ((value >> 8) & 0xff) as u8;
        out[offset + 2] = ((value >> 16) & 0xff) as u8;
        out[offset + 3] = ((value >> 24) & 0xff) as u8;
    }
    out
}

#[derive(Clone)]
struct BeamEntry {
    cost: f32,
    err01_init: f32,
    state: u32,
    exts: [u16; 64],
}

#[derive(Clone, Copy)]
struct SeamCandidate {
    base_cost: f32,
    ext62: u16,
    state62: u32,
    beam_idx: usize,
}

fn encode_t3_tile_beam1(targets: &[[f32; 16]; 16]) -> ([u32; T3_WORDS_PER_TILE], [u8; 256]) {
    let mut exts = [0u16; 64];
    let lut0 = fill_quad_luts(quad_target(targets, 0));
    let lut1 = fill_quad_luts(quad_target(targets, 1));
    let mut state = 0u32;

    for quad in 0..62 {
        let luts_owned;
        let luts = match quad {
            0 => &lut0,
            1 => &lut1,
            _ => {
                luts_owned = fill_quad_luts(quad_target(targets, quad));
                &luts_owned
            }
        };
        let syav = T3_SYAV[quad & 3];
        let base = state << 12;
        let mut r = base.wrapping_mul(syav);
        let mut best_err = f32::INFINITY;
        let mut best_ext = 0u32;
        for ext in 0..4096u32 {
            let v = r.wrapping_add((r & 0x8787_8787).wrapping_mul(17));
            let err = quad_err(v, luts);
            if err < best_err {
                best_err = err;
                best_ext = ext;
            }
            r = r.wrapping_add(syav);
        }
        exts[quad] = best_ext as u16;
        state = base | best_ext;
    }

    // Joint circular seam closure over quad 62 (top 32) and quad 63 (all 4096) with quad 0 and 1.
    let lut62 = fill_quad_luts(quad_target(targets, 62));
    let lut63 = fill_quad_luts(quad_target(targets, 63));
    let base62 = state << 12;
    let mut top62 = [(f32::INFINITY, 0u16); T3_SEAM_TOP_K];
    let mut worst_idx = 0usize;
    let mut worst_val = f32::INFINITY;
    let mut r62 = base62.wrapping_mul(T3_SYAV[2]);
    for ext62 in 0..4096u32 {
        let v62 = r62.wrapping_add((r62 & 0x8787_8787).wrapping_mul(17));
        let err62 = quad_err(v62, &lut62);
        if err62 < worst_val {
            top62[worst_idx] = (err62, ext62 as u16);
            worst_val = top62[0].0;
            worst_idx = 0;
            for (idx, &(val, _)) in top62.iter().enumerate().skip(1) {
                if val > worst_val {
                    worst_val = val;
                    worst_idx = idx;
                }
            }
        }
        r62 = r62.wrapping_add(T3_SYAV[2]);
    }

    let ext0 = exts[0] as u32;
    let ext1 = exts[1] as u32;
    let mut err1_by_low8 = [0.0f32; 256];
    for (lo8, slot) in err1_by_low8.iter_mut().enumerate() {
        let ns1 = ((lo8 as u32) << 24) | (ext0 << 12) | ext1;
        let r1 = ns1.wrapping_mul(T3_SYAV[1]);
        let v1 = r1.wrapping_add((r1 & 0x8787_8787).wrapping_mul(17));
        *slot = quad_err(v1, &lut1);
    }

    let step0 = T3_SYAV[0].wrapping_mul(4096);
    let mut best_total = f32::INFINITY;
    let mut best_62 = top62[0].1;
    let mut best_63 = 0u16;
    for &(err62, ext62) in &top62 {
        if !err62.is_finite() {
            continue;
        }
        let state62 = base62 | (ext62 as u32);
        let mut r63 = (state62 << 12).wrapping_mul(T3_SYAV[3]);
        let mut r0 = ((((ext62 as u32) & 0xff) << 24) | ext0).wrapping_mul(T3_SYAV[0]);
        for ext63 in 0..4096u32 {
            let v63 = r63.wrapping_add((r63 & 0x8787_8787).wrapping_mul(17));
            let v0 = r0.wrapping_add((r0 & 0x8787_8787).wrapping_mul(17));
            let total = err62
                + quad_err(v63, &lut63)
                + quad_err(v0, &lut0)
                + err1_by_low8[(ext63 & 0xff) as usize];
            if total < best_total {
                best_total = total;
                best_62 = ext62;
                best_63 = ext63 as u16;
            }
            r63 = r63.wrapping_add(T3_SYAV[3]);
            r0 = r0.wrapping_add(step0);
        }
    }

    exts[62] = best_62;
    exts[63] = best_63;
    let tile = pack_exts_to_tile(&exts);
    let decoded = decode_tile_bytes(&tile);
    (tile, decoded)
}

fn encode_t3_tile(
    targets: &[[f32; 16]; 16],
    beam: usize,
) -> ([u32; T3_WORDS_PER_TILE], [u8; 256]) {
    if beam <= 1 {
        return encode_t3_tile_beam1(targets);
    }
    let lut0 = fill_quad_luts(quad_target(targets, 0));
    let lut1 = fill_quad_luts(quad_target(targets, 1));
    let mut beams = vec![BeamEntry {
        cost: 0.0,
        err01_init: 0.0,
        state: 0,
        exts: [0u16; 64],
    }];

    for quad in 0..62 {
        let luts_owned;
        let luts = match quad {
            0 => &lut0,
            1 => &lut1,
            _ => {
                luts_owned = fill_quad_luts(quad_target(targets, quad));
                &luts_owned
            }
        };
        let syav = T3_SYAV[quad & 3];
        let mut next: Vec<(f32, f32, u32, usize, u16)> = Vec::with_capacity(beam);
        let mut worst_idx = 0usize;
        let mut worst_val = f32::INFINITY;

        for (b_idx, entry) in beams.iter().enumerate() {
            let base = entry.state << 12;
            let mut r = base.wrapping_mul(syav);
            for ext in 0..4096u32 {
                let v = r.wrapping_add((r & 0x8787_8787).wrapping_mul(17));
                let step_err = quad_err(v, luts);
                let total = entry.cost + step_err;
                if next.len() < beam {
                    next.push((total, step_err, base | ext, b_idx, ext as u16));
                    if next.len() == beam {
                        worst_val = next[0].0;
                        worst_idx = 0;
                        for (idx, item) in next.iter().enumerate().skip(1) {
                            if item.0 > worst_val {
                                worst_val = item.0;
                                worst_idx = idx;
                            }
                        }
                    }
                } else if total < worst_val {
                    next[worst_idx] = (total, step_err, base | ext, b_idx, ext as u16);
                    worst_val = next[0].0;
                    worst_idx = 0;
                    for (idx, item) in next.iter().enumerate().skip(1) {
                        if item.0 > worst_val {
                            worst_val = item.0;
                            worst_idx = idx;
                        }
                    }
                }
                r = r.wrapping_add(syav);
            }
        }
        next.sort_by(|a, b| a.0.total_cmp(&b.0));
        beams = next
            .into_iter()
            .map(|(cost, step_err, state, b_idx, ext)| {
                let mut exts = beams[b_idx].exts;
                exts[quad] = ext;
                let err01_init = if quad < 2 {
                    beams[b_idx].err01_init + step_err
                } else {
                    beams[b_idx].err01_init
                };
                BeamEntry { cost, err01_init, state, exts }
            })
            .collect();
    }

    let lut62 = fill_quad_luts(quad_target(targets, 62));
    let lut63 = fill_quad_luts(quad_target(targets, 63));
    let mut top62 = [SeamCandidate {
        base_cost: f32::INFINITY,
        ext62: 0,
        state62: 0,
        beam_idx: 0,
    }; T3_SEAM_TOP_K];
    let mut worst_idx = 0usize;
    let mut worst_val = f32::INFINITY;

    for (b_idx, entry) in beams.iter().enumerate() {
        let base62 = entry.state << 12;
        let prefix_cost = entry.cost - entry.err01_init;
        let mut r62 = base62.wrapping_mul(T3_SYAV[2]);
        for ext62 in 0..4096u32 {
            let v62 = r62.wrapping_add((r62 & 0x8787_8787).wrapping_mul(17));
            let base_cost = prefix_cost + quad_err(v62, &lut62);
            if base_cost < worst_val {
                top62[worst_idx] = SeamCandidate {
                    base_cost,
                    ext62: ext62 as u16,
                    state62: base62 | ext62,
                    beam_idx: b_idx,
                };
                worst_val = top62[0].base_cost;
                worst_idx = 0;
                for (idx, item) in top62.iter().enumerate().skip(1) {
                    if item.base_cost > worst_val {
                        worst_val = item.base_cost;
                        worst_idx = idx;
                    }
                }
            }
            r62 = r62.wrapping_add(T3_SYAV[2]);
        }
    }

    let mut err1_tables = vec![[0.0f32; 256]; beams.len()];
    for (b_idx, entry) in beams.iter().enumerate() {
        let ext0 = entry.exts[0] as u32;
        let ext1 = entry.exts[1] as u32;
        for (lo8, slot) in err1_tables[b_idx].iter_mut().enumerate() {
            let ns1 = ((lo8 as u32) << 24) | (ext0 << 12) | ext1;
            let r1 = ns1.wrapping_mul(T3_SYAV[1]);
            let v1 = r1.wrapping_add((r1 & 0x8787_8787).wrapping_mul(17));
            *slot = quad_err(v1, &lut1);
        }
    }

    let step0 = T3_SYAV[0].wrapping_mul(4096);
    let mut best_total = f32::INFINITY;
    let mut best_beam = 0usize;
    let mut best_62 = 0u16;
    let mut best_63 = 0u16;

    for cand in &top62 {
        if !cand.base_cost.is_finite() {
            continue;
        }
        let b_idx = cand.beam_idx;
        let ext0 = beams[b_idx].exts[0] as u32;
        let err1_by_low8 = &err1_tables[b_idx];
        let mut r63 = (cand.state62 << 12).wrapping_mul(T3_SYAV[3]);
        let mut r0 = ((((cand.ext62 as u32) & 0xff) << 24) | ext0).wrapping_mul(T3_SYAV[0]);
        for ext63 in 0..4096u32 {
            let v63 = r63.wrapping_add((r63 & 0x8787_8787).wrapping_mul(17));
            let v0 = r0.wrapping_add((r0 & 0x8787_8787).wrapping_mul(17));
            let total = cand.base_cost
                + quad_err(v63, &lut63)
                + quad_err(v0, &lut0)
                + err1_by_low8[(ext63 & 0xff) as usize];
            if total < best_total {
                best_total = total;
                best_beam = b_idx;
                best_62 = cand.ext62;
                best_63 = ext63 as u16;
            }
            r63 = r63.wrapping_add(T3_SYAV[3]);
            r0 = r0.wrapping_add(step0);
        }
    }

    let mut exts = beams[best_beam].exts;
    exts[62] = best_62;
    exts[63] = best_63;
    let tile = pack_exts_to_tile(&exts);
    let decoded = decode_tile_bytes(&tile);
    (tile, decoded)
}

/// Encode one F32 matrix `[rows, cols]` into disk-ordered FITQ T3 words and row scales.
pub fn encode_t3_matrix(
    weights: &[f32],
    rows: usize,
    cols: usize,
    isign: &[u32],
    osign: &[u32],
    beam: usize,
) -> Result<(Vec<u32>, Vec<f32>), String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(T3_ROT_OUT) || !cols.is_multiple_of(T3_ROT_IN) {
        return Err(format!(
            "T3 requires rows % {T3_ROT_OUT} == 0 and cols % {T3_ROT_IN} == 0, got [{rows}, {cols}]"
        ));
    }
    if !(1..=MAX_TRELLIS_BEAM).contains(&beam) {
        return Err(format!(
            "trellis beam width must be in 1..={MAX_TRELLIS_BEAM}, got {beam}"
        ));
    }
    if weights.len() != rows * cols || isign.len() != cols / 32 || osign.len() != rows / 32 {
        return Err("T3 encoder input buffer length mismatch".into());
    }
    if let Some(idx) = weights.iter().position(|v| !v.is_finite()) {
        return Err(format!("non-finite weight at index {idx}"));
    }

    let mut w_tilde = weights.to_vec();
    let inv_sqrt_in = 1.0f32 / (T3_ROT_IN as f32).sqrt();
    let inv_sqrt_out = 1.0f32 / (T3_ROT_OUT as f32).sqrt();

    // Right transform: W * D_in * (H_256 / sqrt(256)).
    for r in 0..rows {
        let row = &mut w_tilde[r * cols..(r + 1) * cols];
        apply_signs_in_place(row, isign);
        fwht_in_place(row, T3_ROT_IN);
        for v in row.iter_mut() {
            *v *= inv_sqrt_in;
        }
    }

    // Left transform: (H_128 / sqrt(128)) * D_out * W'.
    for r in 0..rows {
        if ((osign[r / 32] >> (r % 32)) & 1u32) != 0 {
            for v in &mut w_tilde[r * cols..(r + 1) * cols] {
                *v = -*v;
            }
        }
    }
    fwht_columns_in_place(&mut w_tilde, rows, cols, T3_ROT_OUT);
    for v in &mut w_tilde {
        *v *= inv_sqrt_out;
    }

    // Row scale initialization.
    let mut inv_s0 = vec![0.0f32; rows];
    for r in 0..rows {
        let row = &w_tilde[r * cols..(r + 1) * cols];
        let sq: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let rms = (sq / cols as f64).sqrt() as f32;
        let s0 = rms / (T3_SIGMA * 1.05);
        if s0 > 1e-12 {
            inv_s0[r] = 1.0 / s0;
        }
    }

    let row_tiles = rows / 16;
    let col_tiles = cols / 16;
    let mut raw_tiles = vec![0u32; row_tiles * col_tiles * T3_WORDS_PER_TILE];
    let mut row_num = vec![0.0f64; rows];
    let mut row_den = vec![0.0f64; rows];

    for rt in 0..row_tiles {
        for ct in 0..col_tiles {
            let mut target = [[0.0f32; 16]; 16];
            for r_in in 0..16 {
                let r_abs = rt * 16 + r_in;
                let inv = inv_s0[r_abs];
                let src = &w_tilde[r_abs * cols + ct * 16..r_abs * cols + ct * 16 + 16];
                for c_in in 0..16 {
                    target[r_in][c_in] = src[c_in] * inv + T3_CENTRE;
                }
            }
            let (tile_words, decoded) = encode_t3_tile(&target, beam);
            let dst_base = (rt * col_tiles + ct) * T3_WORDS_PER_TILE;
            raw_tiles[dst_base..dst_base + T3_WORDS_PER_TILE].copy_from_slice(&tile_words);

            for r_in in 0..16 {
                let r_abs = rt * 16 + r_in;
                let src = &w_tilde[r_abs * cols + ct * 16..r_abs * cols + ct * 16 + 16];
                let mut n_acc = 0.0f64;
                let mut d_acc = 0.0f64;
                for c_in in 0..16 {
                    let q = (decoded[r_in * 16 + c_in] as f64) - T3_CENTRE_F64;
                    n_acc += (src[c_in] as f64) * q;
                    d_acc += q * q;
                }
                row_num[r_abs] += n_acc;
                row_den[r_abs] += d_acc;
            }
        }
    }

    let mut rscale = vec![0.0f32; rows];
    for r in 0..rows {
        rscale[r] = if row_den[r] > 0.0 {
            (row_num[r] / row_den[r]) as f32
        } else {
            0.0
        };
    }

    let packed = repack_t3(rows, cols, &raw_tiles)?;
    Ok((packed, rscale))
}

/// Reconstruct the effective `[rows, cols]` F32 weight matrix from a T3 projection.
pub fn dequant_t3_matrix(
    packed: &[u32],
    rscale: &[f32],
    isign: &[u32],
    osign: &[u32],
    rows: usize,
    cols: usize,
) -> Result<Vec<f32>, String> {
    if rows == 0 || cols == 0 || !rows.is_multiple_of(T3_ROT_OUT) || !cols.is_multiple_of(T3_ROT_IN) {
        return Err(format!("invalid T3 dequant shape [{rows}, {cols}]"));
    }
    if rscale.len() != rows || isign.len() != cols / 32 || osign.len() != rows / 32 {
        return Err("T3 dequant buffer length mismatch".into());
    }
    let q = unpack_t3(rows, cols, packed)?;
    let mut w = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let s = rscale[r];
        for c in 0..cols {
            w[r * cols + c] = ((q[r * cols + c] as f32) - T3_CENTRE) * s;
        }
    }
    let inv_sqrt_out = 1.0f32 / (T3_ROT_OUT as f32).sqrt();
    let inv_sqrt_in = 1.0f32 / (T3_ROT_IN as f32).sqrt();

    // Undo left transform: D_out * (H_128 / sqrt(128)) * W_tilde.
    fwht_columns_in_place(&mut w, rows, cols, T3_ROT_OUT);
    for r in 0..rows {
        let neg = ((osign[r / 32] >> (r % 32)) & 1u32) != 0;
        let factor = if neg { -inv_sqrt_out } else { inv_sqrt_out };
        for v in &mut w[r * cols..(r + 1) * cols] {
            *v *= factor;
        }
    }

    // Undo right transform: W' * (H_256 / sqrt(256)) * D_in.
    for r in 0..rows {
        let row = &mut w[r * cols..(r + 1) * cols];
        fwht_in_place(row, T3_ROT_IN);
        for v in row.iter_mut() {
            *v *= inv_sqrt_in;
        }
        apply_signs_in_place(row, isign);
    }
    Ok(w)
}

/// IEEE 754 binary16 round-to-nearest-even roundtrip in F32 matching `mx::float16_t`.
fn f32_round_f16(value: f32) -> f32 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    let h: u16 = if exp == 255 {
        let mant = if frac != 0 { 0x0200 | ((frac >> 13) as u16) } else { 0 };
        (sign as u16) | 0x7c00 | mant
    } else {
        let unbiased = exp - 127;
        if unbiased > 15 {
            (sign as u16) | 0x7c00
        } else if unbiased < -24 {
            sign as u16
        } else if unbiased < -14 {
            let shift = (-14 - unbiased) as u32;
            let sig = 0x0080_0000u32 | frac;
            let shift_total = shift + 13;
            let half = 1u32 << (shift_total - 1);
            let mask = (1u32 << shift_total) - 1;
            let rem = sig & mask;
            let mut q = sig >> shift_total;
            if rem > half || (rem == half && (q & 1) != 0) {
                q += 1;
            }
            (sign as u16) | (q as u16)
        } else {
            let h_exp = (unbiased + 15) as u32;
            let rem = frac & 0x1fff;
            let mut q = frac >> 13;
            if rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0) {
                q += 1;
            }
            if q == 0x0400 {
                let next_exp = h_exp + 1;
                if next_exp >= 31 {
                    (sign as u16) | 0x7c00
                } else {
                    (sign as u16) | ((next_exp as u16) << 10)
                }
            } else {
                (sign as u16) | ((h_exp as u16) << 10) | (q as u16)
            }
        }
    };
    f16_to_f32(h)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut e = -14i32;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Reference projection matching `native/trellis_reference.hpp::project` for `TrellisCode::T3`.
pub fn project_t3_reference(
    packed: &[u32],
    rscale: &[f32],
    isign: &[u32],
    osign: &[u32],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, String> {
    if rows == 0
        || cols == 0
        || !rows.is_multiple_of(T3_ROT_OUT)
        || !cols.is_multiple_of(T3_ROT_IN)
        || input.len() != cols
        || rscale.len() != rows
        || isign.len() != cols / 32
        || osign.len() != rows / 32
    {
        return Err("invalid T3 reference projection arguments".into());
    }
    let q = unpack_t3(rows, cols, packed)?;
    let mut x = input.to_vec();
    apply_signs_in_place(&mut x, isign);
    let mut sum = 0.0f32;
    for start in (0..cols).step_by(T3_ROT_IN) {
        sum += (T3_ROT_IN as f32) * x[start];
    }
    fwht_in_place(&mut x, T3_ROT_IN);
    for v in &mut x {
        *v = f32_round_f16(*v / 64.0);
    }
    let offset = T3_CENTRE * sum;
    let normalizer = (1.0 / ((T3_ROT_IN * T3_ROT_OUT) as f64).sqrt()) as f32;
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let w_row = &q[r * cols..(r + 1) * cols];
        let mut dot = 0.0f32;
        for c in 0..cols {
            dot = x[c].mul_add(w_row[c] as f32, dot);
        }
        let scale = rscale[r] * normalizer;
        y[r] = (dot * 64.0 - offset) * scale;
    }
    fwht_in_place(&mut y, T3_ROT_OUT);
    apply_signs_in_place(&mut y, osign);
    for v in &mut y {
        *v = bf16_to_f32(f32_to_bf16_rne(*v));
    }
    Ok(y)
}

#[derive(Clone, Debug)]
struct TensorRef {
    shard: String,
    tensor: SourceTensor,
}

#[derive(Clone, Debug)]
enum ExpertBankSource {
    /// Per-expert MXFP4: `(weight_ref, scale_ref)` for each expert `0..num_experts`.
    PerExpert {
        experts: Vec<(TensorRef, TensorRef)>,
        rows: usize,
        cols: usize,
    },
    /// Stacked 3D MXFP4: `(weight_ref, scale_ref)` with shape `[E, rows, cols/2 or cols/8]`.
    Stacked {
        weight: TensorRef,
        scale: TensorRef,
        num_experts: usize,
        rows: usize,
        cols: usize,
    },
}

impl ExpertBankSource {
    fn num_experts(&self) -> usize {
        match self {
            Self::PerExpert { experts, .. } => experts.len(),
            Self::Stacked { num_experts, .. } => *num_experts,
        }
    }

    fn rows(&self) -> usize {
        match self {
            Self::PerExpert { rows, .. } | Self::Stacked { rows, .. } => *rows,
        }
    }

    fn cols(&self) -> usize {
        match self {
            Self::PerExpert { cols, .. } | Self::Stacked { cols, .. } => *cols,
        }
    }

    fn referenced_shards(&self, out: &mut BTreeSet<String>) {
        match self {
            Self::PerExpert { experts, .. } => {
                for (w, s) in experts {
                    out.insert(w.shard.clone());
                    out.insert(s.shard.clone());
                }
            }
            Self::Stacked { weight, scale, .. } => {
                out.insert(weight.shard.clone());
                out.insert(scale.shard.clone());
            }
        }
    }

    fn read_expert_mxfp4(
        &self,
        expert: usize,
        shard_paths: &BTreeMap<String, PathBuf>,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        let rows = self.rows();
        let cols = self.cols();
        let w_bytes = rows * (cols / 2);
        let s_bytes = rows * (cols / 32);
        match self {
            Self::PerExpert { experts, .. } => {
                let (w_ref, s_ref) = &experts[expert];
                let w = read_exact_range(
                    &shard_paths[&w_ref.shard],
                    w_ref.tensor.start,
                    w_ref.tensor.end - w_ref.tensor.start,
                )?;
                let s = read_exact_range(
                    &shard_paths[&s_ref.shard],
                    s_ref.tensor.start,
                    s_ref.tensor.end - s_ref.tensor.start,
                )?;
                Ok((w, s))
            }
            Self::Stacked { weight, scale, .. } => {
                let w_off = weight.tensor.start + (expert as u64) * (w_bytes as u64);
                let s_off = scale.tensor.start + (expert as u64) * (s_bytes as u64);
                let w = read_exact_range(&shard_paths[&weight.shard], w_off, w_bytes as u64)?;
                let s = read_exact_range(&shard_paths[&scale.shard], s_off, s_bytes as u64)?;
                Ok((w, s))
            }
        }
    }
}

#[derive(Clone, Debug)]
enum StepItem {
    Copy {
        spec: TensorSpec,
        src: TensorRef,
    },
    Mxfp8Pair {
        weight_spec: TensorSpec,
        scale_spec: TensorSpec,
        weight_src: TensorRef,
        qscale_src: TensorRef,
        rows: usize,
        cols: usize,
        already_packed: bool,
    },
    ExpertBank {
        layer: usize,
        role: &'static str,
        bank: ExpertBankSource,
        specs: Vec<TensorSpec>,
    },
}

#[derive(Clone, Debug)]
struct NemoStep {
    label: String,
    output: String,
    items: Vec<StepItem>,
    source_shards: BTreeSet<String>,
    output_bytes: u64,
}

fn dtype_name(dtype: &str) -> Result<&'static str, String> {
    match dtype {
        "BF16" => Ok("BF16"),
        "F16" => Ok("F16"),
        "F32" => Ok("F32"),
        "F64" => Ok("F64"),
        "U8" => Ok("U8"),
        "I8" => Ok("I8"),
        "U16" => Ok("U16"),
        "I16" => Ok("I16"),
        "U32" => Ok("U32"),
        "I32" => Ok("I32"),
        "U64" => Ok("U64"),
        "I64" => Ok("I64"),
        "F8_E4M3" => Ok("F8_E4M3"),
        "F8_E8M0" => Ok("F8_E8M0"),
        other => Err(format!("unsupported SafeTensors dtype {other}")),
    }
}

fn read_exact_range(path: &Path, offset: u64, len: u64) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|err| format!("{}: {err}", path.display()))?;
    let mut buf = vec![0u8; len as usize];
    file.read_exact_at(&mut buf, offset)
        .map_err(|err| format!("{}: {err}", path.display()))?;
    Ok(buf)
}

fn split_layer_key(key: &str) -> Option<(usize, &str)> {
    let rest = key.strip_prefix("layers.")?;
    let (idx_str, suffix) = rest.split_once('.')?;
    if idx_str.is_empty() || suffix.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((idx_str.parse().ok()?, suffix))
}

fn dtype_element_bytes(dtype: &str) -> Result<u64, String> {
    match dtype {
        "U8" | "I8" | "F8_E4M3" | "F8_E8M0" => Ok(1),
        "BF16" | "F16" | "U16" | "I16" => Ok(2),
        "F32" | "U32" | "I32" => Ok(4),
        "F64" | "U64" | "I64" => Ok(8),
        other => Err(format!("unsupported SafeTensors dtype {other}")),
    }
}

fn expected_tensor_bytes(dtype: &str, shape: &[usize]) -> Result<u64, String> {
    let mut total = dtype_element_bytes(dtype)?;
    for &dim in shape {
        total = total
            .checked_mul(dim as u64)
            .ok_or_else(|| format!("tensor byte length overflow for {dtype} {shape:?}"))?;
    }
    Ok(total)
}

fn parse_mxfp4_dims(weight: &SourceTensor, scale: &SourceTensor, stacked: bool) -> Result<(usize, usize, usize), String> {
    if !matches!(scale.dtype.as_str(), "U8" | "F8_E8M0") {
        return Err(format!("unsupported MXFP4 scale dtype {}", scale.dtype));
    }
    if stacked {
        if weight.shape.len() != 3 || scale.shape.len() != 3 {
            return Err(format!(
                "stacked MXFP4 tensors must be 3D, got {:?} and {:?}",
                weight.shape, scale.shape
            ));
        }
        let experts = weight.shape[0];
        let rows = weight.shape[1];
        let cols = match weight.dtype.as_str() {
            "U8" | "I8" => weight.shape[2]
                .checked_mul(2)
                .ok_or_else(|| "MXFP4 column count overflow".to_owned())?,
            "U32" => weight.shape[2]
                .checked_mul(8)
                .ok_or_else(|| "MXFP4 column count overflow".to_owned())?,
            other => return Err(format!("unsupported MXFP4 weight dtype {other}")),
        };
        if !cols.is_multiple_of(32) || scale.shape != [experts, rows, cols / 32] {
            return Err(format!(
                "stacked MXFP4 scale shape {:?} does not match [{experts}, {rows}, {}]",
                scale.shape,
                cols / 32
            ));
        }
        Ok((experts, rows, cols))
    } else {
        if weight.shape.len() != 2 || scale.shape.len() != 2 {
            return Err(format!(
                "per-expert MXFP4 tensors must be 2D, got {:?} and {:?}",
                weight.shape, scale.shape
            ));
        }
        let rows = weight.shape[0];
        let cols = match weight.dtype.as_str() {
            "U8" | "I8" => weight.shape[1]
                .checked_mul(2)
                .ok_or_else(|| "MXFP4 column count overflow".to_owned())?,
            "U32" => weight.shape[1]
                .checked_mul(8)
                .ok_or_else(|| "MXFP4 column count overflow".to_owned())?,
            other => return Err(format!("unsupported MXFP4 weight dtype {other}")),
        };
        if !cols.is_multiple_of(32) || scale.shape != [rows, cols / 32] {
            return Err(format!(
                "per-expert MXFP4 scale shape {:?} does not match [{rows}, {}]",
                scale.shape,
                cols / 32
            ));
        }
        Ok((1, rows, cols))
    }
}

fn expert_output_specs(
    layer: usize,
    role: &str,
    recipe: Recipe,
    group_size: usize,
    num_experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Vec<TensorSpec>, String> {
    let prefix = format!("layers.{layer}.experts.{role}");
    match recipe {
        Recipe::Oq3h => {
            if !rows.is_multiple_of(T3_ROT_OUT) || !cols.is_multiple_of(T3_ROT_IN) {
                return Err(format!(
                    "{prefix}: T3 requires rows ({rows}) % {T3_ROT_OUT} == 0 and cols ({cols}) % {T3_ROT_IN} == 0"
                ));
            }
            let stride = (3 * cols) / 32;
            let isign_shape = if role == "w1" {
                vec![cols / T3_ROT_IN, T3_ROT_IN / 32]
            } else {
                vec![num_experts, cols / T3_ROT_IN, T3_ROT_IN / 32]
            };
            let isign_elems: usize = isign_shape.iter().product();
            Ok(vec![
                TensorSpec {
                    name: format!("{prefix}.tq_words"),
                    dtype: "U32",
                    shape: vec![num_experts, rows, stride],
                    bytes: (num_experts * rows * stride * 4) as u64,
                },
                TensorSpec {
                    name: format!("{prefix}.tq_rscale"),
                    dtype: "F32",
                    shape: vec![num_experts, rows],
                    bytes: (num_experts * rows * 4) as u64,
                },
                TensorSpec {
                    name: format!("{prefix}.tq_isign"),
                    dtype: "U32",
                    shape: isign_shape,
                    bytes: (isign_elems * 4) as u64,
                },
                TensorSpec {
                    name: format!("{prefix}.tq_osign"),
                    dtype: "U32",
                    shape: vec![num_experts, rows / T3_ROT_OUT, T3_ROT_OUT / 32],
                    bytes: (num_experts * (rows / 32) * 4) as u64,
                },
            ])
        }
        Recipe::Oq3e => {
            if !cols.is_multiple_of(group_size) || !cols.is_multiple_of(32) {
                return Err(format!(
                    "{prefix}: affine 3-bit requires cols ({cols}) divisible by group_size ({group_size}) and 32"
                ));
            }
            let stride = (3 * cols) / 32;
            let groups = cols / group_size;
            Ok(vec![
                TensorSpec {
                    name: format!("{prefix}.weight"),
                    dtype: "U32",
                    shape: vec![num_experts, rows, stride],
                    bytes: (num_experts * rows * stride * 4) as u64,
                },
                TensorSpec {
                    name: format!("{prefix}.scales"),
                    dtype: "BF16",
                    shape: vec![num_experts, rows, groups],
                    bytes: (num_experts * rows * groups * 2) as u64,
                },
                TensorSpec {
                    name: format!("{prefix}.biases"),
                    dtype: "BF16",
                    shape: vec![num_experts, rows, groups],
                    bytes: (num_experts * rows * groups * 2) as u64,
                },
            ])
        }
        other => Err(format!("unsupported NemoChonk expert quantization recipe {}", other.as_str())),
    }
}

fn build_plan(
    params: &NemoChonkParams,
    source: &ShardSource,
    recipe: Recipe,
    nc_opts: NemoChonkOptions,
) -> Result<(Vec<NemoStep>, Vec<usize>), String> {
    if matches!(recipe, Recipe::Oqe | Recipe::Oqh) {
        return Err(format!(
            "NemoChonk checkpoints use --recipe oq3h, oq3e or lossless, not {}",
            recipe.as_str()
        ));
    }
    let mut weight_map = BTreeMap::new();
    let mut tensors: BTreeMap<String, TensorRef> = BTreeMap::new();
    for shard in source.shards() {
        for (name, tensor) in &shard.tensors {
            let expected = expected_tensor_bytes(&tensor.dtype, &tensor.shape)?;
            let actual = tensor.end.saturating_sub(tensor.start);
            if actual != expected {
                return Err(format!(
                    "{}: {name}: byte length {actual} does not match expected {expected} for {} {:?}",
                    shard.name, tensor.dtype, tensor.shape
                ));
            }
            if let Some(prev) = weight_map.insert(name.clone(), shard.name.clone()) {
                return Err(format!("duplicate tensor {name} in {prev} and {}", shard.name));
            }
            tensors.insert(
                name.clone(),
                TensorRef { shard: shard.name.clone(), tensor: tensor.clone() },
            );
        }
    }

    let key_plan = validate_weight_map(params, &weight_map)
        .map_err(|err| format!("source checkpoint failed NemoChonk validation: {err}"))?;

    let mut qscale_by_weight: BTreeMap<String, String> = BTreeMap::new();
    let mut qscale_keys: BTreeSet<String> = BTreeSet::new();
    for binding in &key_plan.qscale_bindings {
        qscale_by_weight.insert(binding.weight_key.clone(), binding.qscale_key.clone());
        qscale_keys.insert(binding.qscale_key.clone());
    }

    let mut moe_layers = Vec::new();
    let mut bank_by_layer = BTreeMap::new();
    for bank in &key_plan.expert_banks {
        moe_layers.push(bank.layer);
        bank_by_layer.insert(bank.layer, bank.storage);
    }

    // Group non-skipped keys by sublayer index or top level.
    let mut top_keys = Vec::new();
    let mut non_trunk_keys = Vec::new();
    let mut by_layer: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for key in tensors.keys() {
        if is_skipped_non_trunk_key(key) {
            non_trunk_keys.push(key.clone());
        } else if let Some((layer, _)) = split_layer_key(key) {
            by_layer.entry(layer).or_default().push(key.clone());
        } else {
            top_keys.push(key.clone());
        }
    }

    let mut raw_steps: Vec<(String, Vec<StepItem>)> = Vec::new();

    // Stage 0: top-level tensors.
    let mut top_items = Vec::new();
    for key in top_keys {
        let src = tensors[&key].clone();
        let spec = TensorSpec {
            name: key,
            dtype: dtype_name(&src.tensor.dtype)?,
            shape: src.tensor.shape.clone(),
            bytes: src.tensor.end - src.tensor.start,
        };
        top_items.push(StepItem::Copy { spec, src });
    }
    raw_steps.push(("top".into(), top_items));

    // Stage 1: one step per folded block.
    let add_non_expert_keys = |keys: &[String], items: &mut Vec<StepItem>| -> Result<(), String> {
        for key in keys {
            if qscale_keys.contains(key) {
                continue;
            }
            if let Some(qscale_key) = qscale_by_weight.get(key) {
                let w_src = tensors[key].clone();
                let q_src = tensors[qscale_key].clone();
                let [rows, cols_raw] = w_src.tensor.shape[..] else {
                    return Err(format!("{key}: expected 2D weight for MXFP8 repack"));
                };
                let (cols, already_packed) = match (w_src.tensor.dtype.as_str(), q_src.tensor.dtype.as_str()) {
                    ("BF16", "F32") => (cols_raw, false),
                    ("U32", "U8") => (
                        cols_raw
                            .checked_mul(4)
                            .ok_or_else(|| format!("{key}: column count overflow"))?,
                        true,
                    ),
                    (wd, qd) => {
                        return Err(format!(
                            "{key}: unsupported qscale projection dtypes ({wd}, {qd})"
                        ));
                    }
                };
                if cols == 0 || !cols.is_multiple_of(32) {
                    return Err(format!("{key}: cols {cols} must be a positive multiple of 32"));
                }
                if q_src.tensor.shape != [rows, cols / 32] {
                    return Err(format!(
                        "{qscale_key}: shape {:?} does not match [{rows}, {}]",
                        q_src.tensor.shape,
                        cols / 32
                    ));
                }
                let out_scale_name = match nc_opts.qscale_suffix {
                    QscaleSuffix::QscaleWeight => qscale_key.clone(),
                    QscaleSuffix::Scales => {
                        let stem = key.strip_suffix(".weight").unwrap_or(key);
                        format!("{stem}.scales")
                    }
                };
                items.push(StepItem::Mxfp8Pair {
                    weight_spec: TensorSpec {
                        name: key.clone(),
                        dtype: "U32",
                        shape: vec![rows, cols / 4],
                        bytes: (rows * cols) as u64,
                    },
                    scale_spec: TensorSpec {
                        name: out_scale_name,
                        dtype: "U8",
                        shape: vec![rows, cols / 32],
                        bytes: (rows * (cols / 32)) as u64,
                    },
                    weight_src: w_src,
                    qscale_src: q_src,
                    rows,
                    cols,
                    already_packed,
                });
            } else {
                let src = tensors[key].clone();
                let spec = TensorSpec {
                    name: key.clone(),
                    dtype: dtype_name(&src.tensor.dtype)?,
                    shape: src.tensor.shape.clone(),
                    bytes: src.tensor.end - src.tensor.start,
                };
                items.push(StepItem::Copy { spec, src });
            }
        }
        Ok(())
    };

    for (block_idx, &block) in key_plan.blocks.iter().enumerate() {
        let mut items = Vec::new();
        let label = match block {
            FoldedBlock::GdpDense { gdp_sublayer, ffn_sublayer } => {
                if let Some(keys) = by_layer.get(&gdp_sublayer) {
                    add_non_expert_keys(keys, &mut items)?;
                }
                if let Some(keys) = by_layer.get(&ffn_sublayer) {
                    add_non_expert_keys(keys, &mut items)?;
                }
                format!("block-{block_idx:02}-gdp-dense-{gdp_sublayer}-{ffn_sublayer}")
            }
            FoldedBlock::GdpOnly { gdp_sublayer } => {
                if let Some(keys) = by_layer.get(&gdp_sublayer) {
                    add_non_expert_keys(keys, &mut items)?;
                }
                format!("block-{block_idx:02}-gdp-{gdp_sublayer}")
            }
            FoldedBlock::DsaMoe { sublayer, .. } | FoldedBlock::GdpMoe { sublayer, .. } => {
                let storage = bank_by_layer[&sublayer];
                let layer_keys = by_layer.get(&sublayer).map(Vec::as_slice).unwrap_or(&[]);
                let expert_prefix = format!("layers.{sublayer}.experts.");
                let non_expert: Vec<String> = layer_keys
                    .iter()
                    .filter(|k| !k.starts_with(&expert_prefix))
                    .cloned()
                    .collect();
                add_non_expert_keys(&non_expert, &mut items)?;

                if recipe == Recipe::Lossless {
                    let expert_keys: Vec<String> = layer_keys
                        .iter()
                        .filter(|k| k.starts_with(&expert_prefix))
                        .cloned()
                        .collect();
                    add_non_expert_keys(&expert_keys, &mut items)?;
                } else {
                    let bank_src_for = |role: &'static str| -> Result<ExpertBankSource, String> {
                        match storage {
                            RoutedExpertStorage::NativeMxfp4 => {
                                let num_experts = params.moe.num_experts;
                                let mut experts = Vec::with_capacity(num_experts);
                                let mut rows = 0usize;
                                let mut cols = 0usize;
                                for e in 0..num_experts {
                                    let wk = format!("layers.{sublayer}.experts.{e}.{role}.weight");
                                    let sk = format!("layers.{sublayer}.experts.{e}.{role}.weight_scale");
                                    let w_ref = tensors
                                        .get(&wk)
                                        .ok_or_else(|| format!("missing expert weight {wk}"))?
                                        .clone();
                                    let s_ref = tensors
                                        .get(&sk)
                                        .ok_or_else(|| format!("missing expert scale {sk}"))?
                                        .clone();
                                    let (_, r, c) = parse_mxfp4_dims(&w_ref.tensor, &s_ref.tensor, false)?;
                                    if e == 0 {
                                        rows = r;
                                        cols = c;
                                    } else if (r, c) != (rows, cols) {
                                        return Err(format!(
                                            "layers.{sublayer}.experts.{e}.{role}: shape [{r}, {c}] differs from [{rows}, {cols}]"
                                        ));
                                    }
                                    experts.push((w_ref, s_ref));
                                }
                                Ok(ExpertBankSource::PerExpert { experts, rows, cols })
                            }
                            other => {
                                // Check stacked 3D MXFP4 fallback if present.
                                let wk = format!("layers.{sublayer}.experts.{role}.weight");
                                let sk = format!("layers.{sublayer}.experts.{role}.scales");
                                if let (Some(w_ref), Some(s_ref)) = (tensors.get(&wk), tensors.get(&sk))
                                    && matches!(s_ref.tensor.dtype.as_str(), "U8" | "F8_E8M0")
                                {
                                    let (num_experts, rows, cols) =
                                        parse_mxfp4_dims(&w_ref.tensor, &s_ref.tensor, true)?;
                                    return Ok(ExpertBankSource::Stacked {
                                        weight: w_ref.clone(),
                                        scale: s_ref.clone(),
                                        num_experts,
                                        rows,
                                        cols,
                                    });
                                }
                                Err(format!(
                                    "layer {sublayer} routed experts already use {other:?}, expected NativeMxfp4 source"
                                ))
                            }
                        }
                    };

                    // Process w1 and w2 strictly sequentially so only one bank stays resident.
                    for role in ["w1", "w2"] {
                        let bank = bank_src_for(role)?;
                        let specs = expert_output_specs(
                            sublayer,
                            role,
                            recipe,
                            nc_opts.group_size,
                            bank.num_experts(),
                            bank.rows(),
                            bank.cols(),
                        )?;
                        items.push(StepItem::ExpertBank { layer: sublayer, role, bank, specs });
                    }
                }
                let kind = if matches!(block, FoldedBlock::DsaMoe { .. }) { "dsa-moe" } else { "gdp-moe" };
                format!("block-{block_idx:02}-{kind}-{sublayer}")
            }
        };
        raw_steps.push((label, items));
    }

    if nc_opts.keep_non_trunk && !non_trunk_keys.is_empty() {
        let mut items = Vec::new();
        for key in non_trunk_keys {
            let src = tensors[&key].clone();
            let spec = TensorSpec {
                name: key,
                dtype: dtype_name(&src.tensor.dtype)?,
                shape: src.tensor.shape.clone(),
                bytes: src.tensor.end - src.tensor.start,
            };
            items.push(StepItem::Copy { spec, src });
        }
        raw_steps.push(("non-trunk".into(), items));
    }

    let total_shards = raw_steps.len();
    let mut steps = Vec::with_capacity(total_shards);
    for (idx, (label, items)) in raw_steps.into_iter().enumerate() {
        let output = format!("model-{:05}-of-{:05}.safetensors", idx + 1, total_shards);
        let mut source_shards = BTreeSet::new();
        let mut output_bytes = 0u64;
        for item in &items {
            match item {
                StepItem::Copy { spec, src } => {
                    source_shards.insert(src.shard.clone());
                    output_bytes += spec.bytes;
                }
                StepItem::Mxfp8Pair { weight_spec, scale_spec, weight_src, qscale_src, .. } => {
                    source_shards.insert(weight_src.shard.clone());
                    source_shards.insert(qscale_src.shard.clone());
                    output_bytes += weight_spec.bytes + scale_spec.bytes;
                }
                StepItem::ExpertBank { bank, specs, .. } => {
                    bank.referenced_shards(&mut source_shards);
                    output_bytes += specs.iter().map(|s| s.bytes).sum::<u64>();
                }
            }
        }
        steps.push(NemoStep { label, output, items, source_shards, output_bytes });
    }
    Ok((steps, moe_layers))
}

fn copy_range_to_writer(
    src_path: &Path,
    start: u64,
    end: u64,
    writer: &mut SafeTensorsWriter,
) -> Result<(), String> {
    let file = File::open(src_path).map_err(|err| format!("{}: {err}", src_path.display()))?;
    let mut buf = vec![0u8; CHUNK_BYTES.min((end - start) as usize).max(1)];
    let mut pos = start;
    while pos < end {
        let take = ((end - pos) as usize).min(buf.len());
        file.read_exact_at(&mut buf[..take], pos)
            .map_err(|err| format!("{}: {err}", src_path.display()))?;
        writer.write(&buf[..take]).map_err(|err| err.to_string())?;
        pos += take as u64;
    }
    Ok(())
}

fn write_u32_slice(writer: &mut SafeTensorsWriter, data: &[u32]) -> Result<(), String> {
    for chunk in data.chunks(CHUNK_BYTES / 4) {
        let mut bytes = Vec::with_capacity(chunk.len() * 4);
        for &w in chunk {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        writer.write(&bytes).map_err(|err| err.to_string())?;
    }
    Ok(())
}

fn write_f32_slice(writer: &mut SafeTensorsWriter, data: &[f32]) -> Result<(), String> {
    for chunk in data.chunks(CHUNK_BYTES / 4) {
        let mut bytes = Vec::with_capacity(chunk.len() * 4);
        for &v in chunk {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        writer.write(&bytes).map_err(|err| err.to_string())?;
    }
    Ok(())
}

fn write_u16_slice(writer: &mut SafeTensorsWriter, data: &[u16]) -> Result<(), String> {
    for chunk in data.chunks(CHUNK_BYTES / 2) {
        let mut bytes = Vec::with_capacity(chunk.len() * 2);
        for &v in chunk {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        writer.write(&bytes).map_err(|err| err.to_string())?;
    }
    Ok(())
}

fn write_expert_bank_oq3h(
    layer: usize,
    role: &str,
    bank: &ExpertBankSource,
    shard_paths: &BTreeMap<String, PathBuf>,
    beam: usize,
    writer: &mut SafeTensorsWriter,
) -> Result<(), String> {
    let num_experts = bank.num_experts();
    let rows = bank.rows();
    let cols = bank.cols();
    let words_per_expert = rows * ((3 * cols) / 32);
    let isign_words = cols / 32;
    let osign_words = rows / 32;
    let shared_isign = role == "w1";

    let mut all_words = vec![0u32; num_experts * words_per_expert];
    let mut all_rscale = vec![0.0f32; num_experts * rows];
    let mut all_osign = vec![0u32; num_experts * osign_words];
    let mut all_isign = if shared_isign {
        deterministic_isign(layer, role, "shared", cols)
    } else {
        vec![0u32; num_experts * isign_words]
    };

    if !shared_isign {
        for e in 0..num_experts {
            let tag = format!("e{e}");
            let signs = deterministic_isign(layer, role, &tag, cols);
            all_isign[e * isign_words..(e + 1) * isign_words].copy_from_slice(&signs);
        }
    }
    for e in 0..num_experts {
        let tag = format!("e{e}");
        let signs = deterministic_osign(layer, role, &tag, rows);
        all_osign[e * osign_words..(e + 1) * osign_words].copy_from_slice(&signs);
    }

    let chunk_size = rayon::current_num_threads().clamp(1, MAX_PARALLEL_EXPERTS);
    let mut first = 0usize;
    while first < num_experts {
        let count = chunk_size.min(num_experts - first);
        let words_chunk = &mut all_words[first * words_per_expert..(first + count) * words_per_expert];
        let rscale_chunk = &mut all_rscale[first * rows..(first + count) * rows];
        let osign_chunk = &all_osign[first * osign_words..(first + count) * osign_words];

        words_chunk
            .par_chunks_mut(words_per_expert)
            .zip(rscale_chunk.par_chunks_mut(rows))
            .enumerate()
            .try_for_each(|(local_idx, (w_out, r_out))| -> Result<(), String> {
                let e = first + local_idx;
                let (mxfp4_w, mxfp4_s) = bank.read_expert_mxfp4(e, shard_paths)?;
                let fp32 = dequant_mxfp4_matrix(&mxfp4_w, &mxfp4_s, rows, cols)?;
                let isign_slice = if shared_isign {
                    &all_isign[..]
                } else {
                    &all_isign[e * isign_words..(e + 1) * isign_words]
                };
                let osign_slice = &osign_chunk[local_idx * osign_words..(local_idx + 1) * osign_words];
                let (packed, rscale) = encode_t3_matrix(&fp32, rows, cols, isign_slice, osign_slice, beam)?;
                w_out.copy_from_slice(&packed);
                r_out.copy_from_slice(&rscale);
                Ok(())
            })?;

        first += count;
    }

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_u32_slice(writer, &all_words)?;
    drop(all_words);

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_f32_slice(writer, &all_rscale)?;
    drop(all_rscale);

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_u32_slice(writer, &all_isign)?;
    drop(all_isign);

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_u32_slice(writer, &all_osign)?;
    Ok(())
}

fn write_expert_bank_oq3e(
    bank: &ExpertBankSource,
    shard_paths: &BTreeMap<String, PathBuf>,
    group_size: usize,
    writer: &mut SafeTensorsWriter,
) -> Result<(), String> {
    let num_experts = bank.num_experts();
    let rows = bank.rows();
    let cols = bank.cols();
    let words_per_expert = rows * ((3 * cols) / 32);
    let groups_per_expert = rows * (cols / group_size);

    let mut all_words = vec![0u32; num_experts * words_per_expert];
    let mut all_scales = vec![0u16; num_experts * groups_per_expert];
    let mut all_biases = vec![0u16; num_experts * groups_per_expert];

    let chunk_size = rayon::current_num_threads().clamp(1, MAX_PARALLEL_EXPERTS);
    let mut first = 0usize;
    while first < num_experts {
        let count = chunk_size.min(num_experts - first);
        let words_chunk = &mut all_words[first * words_per_expert..(first + count) * words_per_expert];
        let scales_chunk = &mut all_scales[first * groups_per_expert..(first + count) * groups_per_expert];
        let biases_chunk = &mut all_biases[first * groups_per_expert..(first + count) * groups_per_expert];

        words_chunk
            .par_chunks_mut(words_per_expert)
            .zip(scales_chunk.par_chunks_mut(groups_per_expert))
            .zip(biases_chunk.par_chunks_mut(groups_per_expert))
            .enumerate()
            .try_for_each(|(local_idx, ((w_out, s_out), b_out))| -> Result<(), String> {
                let e = first + local_idx;
                let (mxfp4_w, mxfp4_s) = bank.read_expert_mxfp4(e, shard_paths)?;
                let fp32 = dequant_mxfp4_matrix(&mxfp4_w, &mxfp4_s, rows, cols)?;
                let (packed, scales, biases) = quantize_affine_3bit_matrix(&fp32, rows, cols, group_size)?;
                w_out.copy_from_slice(&packed);
                s_out.copy_from_slice(&scales);
                b_out.copy_from_slice(&biases);
                Ok(())
            })?;

        first += count;
    }

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_u32_slice(writer, &all_words)?;
    drop(all_words);

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_u16_slice(writer, &all_scales)?;
    drop(all_scales);

    writer.next_tensor().map_err(|err| err.to_string())?;
    write_u16_slice(writer, &all_biases)?;
    Ok(())
}

fn execute_step(
    step: &NemoStep,
    shard_paths: &BTreeMap<String, PathBuf>,
    out_path: &Path,
    recipe: Recipe,
    nc_opts: NemoChonkOptions,
) -> Result<writer::Written, String> {
    let mut specs = Vec::new();
    for item in &step.items {
        match item {
            StepItem::Copy { spec, .. } => specs.push(spec.clone()),
            StepItem::Mxfp8Pair { weight_spec, scale_spec, .. } => {
                specs.push(weight_spec.clone());
                specs.push(scale_spec.clone());
            }
            StepItem::ExpertBank { specs: bank_specs, .. } => {
                specs.extend(bank_specs.iter().cloned());
            }
        }
    }
    let mut writer = SafeTensorsWriter::create(out_path, specs)
        .map_err(|err| format!("{}: {err}", out_path.display()))?;

    for item in &step.items {
        match item {
            StepItem::Copy { src, .. } => {
                writer.next_tensor().map_err(|err| err.to_string())?;
                copy_range_to_writer(
                    &shard_paths[&src.shard],
                    src.tensor.start,
                    src.tensor.end,
                    &mut writer,
                )?;
            }
            StepItem::Mxfp8Pair {
                weight_src,
                qscale_src,
                rows,
                cols,
                already_packed,
                ..
            } => {
                if *already_packed {
                    writer.next_tensor().map_err(|err| err.to_string())?;
                    copy_range_to_writer(
                        &shard_paths[&weight_src.shard],
                        weight_src.tensor.start,
                        weight_src.tensor.end,
                        &mut writer,
                    )?;
                    writer.next_tensor().map_err(|err| err.to_string())?;
                    copy_range_to_writer(
                        &shard_paths[&qscale_src.shard],
                        qscale_src.tensor.start,
                        qscale_src.tensor.end,
                        &mut writer,
                    )?;
                } else {
                    let w_bytes = read_exact_range(
                        &shard_paths[&weight_src.shard],
                        weight_src.tensor.start,
                        weight_src.tensor.end - weight_src.tensor.start,
                    )?;
                    let q_bytes = read_exact_range(
                        &shard_paths[&qscale_src.shard],
                        qscale_src.tensor.start,
                        qscale_src.tensor.end - qscale_src.tensor.start,
                    )?;
                    let mut w_u16 = Vec::with_capacity(w_bytes.len() / 2);
                    for pair in w_bytes.chunks_exact(2) {
                        w_u16.push(u16::from_le_bytes([pair[0], pair[1]]));
                    }
                    let mut q_f32 = Vec::with_capacity(q_bytes.len() / 4);
                    for quad in q_bytes.chunks_exact(4) {
                        q_f32.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
                    }
                    let (packed, scales) = pack_block_fp8_to_mxfp8(&w_u16, &q_f32, *rows, *cols)
                        .map_err(|err| err.to_string())?;
                    writer.next_tensor().map_err(|err| err.to_string())?;
                    writer.write(&packed).map_err(|err| err.to_string())?;
                    writer.next_tensor().map_err(|err| err.to_string())?;
                    writer.write(&scales).map_err(|err| err.to_string())?;
                }
            }
            StepItem::ExpertBank { layer, role, bank, .. } => match recipe {
                Recipe::Oq3h => {
                    write_expert_bank_oq3h(
                        *layer,
                        role,
                        bank,
                        shard_paths,
                        nc_opts.trellis_beam,
                        &mut writer,
                    )?;
                }
                Recipe::Oq3e => {
                    write_expert_bank_oq3e(bank, shard_paths, nc_opts.group_size, &mut writer)?;
                }
                other => {
                    return Err(format!("unexpected expert bank recipe {}", other.as_str()));
                }
            },
        }
    }

    writer
        .finish()
        .map_err(|err| format!("{}: {err}", out_path.display()))
}

fn companion_config_json(
    params: &NemoChonkParams,
    recipe: Recipe,
    group_size: usize,
    moe_layers: &[usize],
) -> Result<Vec<u8>, String> {
    let mut root = Map::new();
    root.insert("model_type".into(), json!("nemochonk"));

    match recipe {
        Recipe::Oq3h => {
            if params.quantization.is_some() {
                root.insert(
                    "quantization".into(),
                    json!({
                        "bits": 8,
                        "group_size": 32,
                        "mode": "mxfp8"
                    }),
                );
            }
            let mut tensors = Map::new();
            for &layer in moe_layers {
                tensors.insert(format!("layers.{layer}.experts.w1"), json!({ "code": "t3" }));
                tensors.insert(format!("layers.{layer}.experts.w2"), json!({ "code": "t3" }));
            }
            root.insert(
                "omlx_oqh".into(),
                json!({
                    "version": 2,
                    "tensors": Value::Object(tensors),
                }),
            );
        }
        Recipe::Oq3e => {
            let mut quant = Map::new();
            quant.insert("bits".into(), json!(8));
            quant.insert("group_size".into(), json!(32));
            quant.insert("mode".into(), json!("mxfp8"));
            for &layer in moe_layers {
                for role in ["w1", "w2"] {
                    quant.insert(
                        format!("layers.{layer}.experts.{role}"),
                        json!({
                            "bits": 3,
                            "group_size": group_size,
                            "mode": "affine",
                        }),
                    );
                }
            }
            root.insert("quantization".into(), Value::Object(quant));
        }
        Recipe::Lossless => {
            if params.quantization.is_some() {
                root.insert(
                    "quantization".into(),
                    json!({
                        "bits": 8,
                        "group_size": 32,
                        "mode": "mxfp8"
                    }),
                );
            }
        }
        other => {
            return Err(format!("unsupported NemoChonk recipe {}", other.as_str()));
        }
    }

    serde_json::to_vec_pretty(&Value::Object(root)).map_err(|err| err.to_string())
}

fn plan_fingerprint(options: &Options, source_id: &str) -> String {
    let nc = options.nemochonk;
    let plan = json!({
        "tool": concat!("vesperforge ", env!("CARGO_PKG_VERSION")),
        "kind": "nemochonk",
        "source": source_id,
        "in_place": options.target == Target::InPlace,
        "recipe": options.calibration.recipe.as_str(),
        "group_size": nc.group_size,
        "trellis_beam": nc.trellis_beam,
        "keep_non_trunk": nc.keep_non_trunk,
        "qscale_suffix": nc.qscale_suffix.as_str(),
    });
    hex_sha256(&sha256_bytes(plan.to_string().as_bytes()))
}

fn read_tensor_bytes(root: &Path, weight_map: &BTreeMap<String, String>, name: &str) -> Result<(SourceTensor, Vec<u8>), String> {
    let shard_name = weight_map
        .get(name)
        .ok_or_else(|| format!("missing output tensor {name}"))?;
    let shard_path = root.join(shard_name);
    let size = fs::metadata(&shard_path)
        .map_err(|err| format!("{}: {err}", shard_path.display()))?
        .len();
    let header = source::parse_header(shard_name, &super::read_header(&shard_path)?, size)?;
    let info = header
        .tensors
        .get(name)
        .ok_or_else(|| format!("{shard_name}: missing tensor {name}"))?
        .clone();
    let bytes = read_exact_range(&shard_path, info.start, info.end - info.start)?;
    Ok((info, bytes))
}

fn relative_l2(reference: &[f32], actual: &[f32]) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        let d = (a - r) as f64;
        num += d * d;
        den += (r as f64) * (r as f64);
    }
    if den == 0.0 {
        num.sqrt()
    } else {
        (num / den).sqrt()
    }
}

/// Compute relative L2 error and verify both finiteness and the upper bound.
pub fn check_rel_l2_bound(
    label: &str,
    reference: &[f32],
    actual: &[f32],
    bound: f64,
) -> Result<f64, String> {
    if reference.len() != actual.len() {
        return Err(format!(
            "verify: {label} length mismatch ({} vs {})",
            reference.len(),
            actual.len()
        ));
    }
    let rel = relative_l2(reference, actual);
    if !rel.is_finite() || rel > bound {
        return Err(format!(
            "verify: {label} rel_L2 {rel:.4} exceeds {bound}"
        ));
    }
    Ok(rel)
}

fn verify_step_spot_check(
    step: &NemoStep,
    shard_paths: &BTreeMap<String, PathBuf>,
    out_shard: &Path,
    recipe: Recipe,
    nc_opts: NemoChonkOptions,
    log: &mut dyn Write,
) -> Result<(), String> {
    let size = fs::metadata(out_shard)
        .map_err(|err| format!("{}: {err}", out_shard.display()))?
        .len();
    let shard_name = out_shard
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("shard");
    let header = source::parse_header(shard_name, &super::read_header(out_shard)?, size)?;

    let mut checked_mxfp8 = false;
    for item in &step.items {
        match item {
            StepItem::Mxfp8Pair {
                weight_spec,
                scale_spec,
                weight_src,
                rows,
                cols,
                already_packed,
                ..
            } if !checked_mxfp8 && !already_packed => {
                let w_info = header
                    .tensors
                    .get(&weight_spec.name)
                    .ok_or_else(|| format!("verify: missing {}", weight_spec.name))?;
                let s_info = header
                    .tensors
                    .get(&scale_spec.name)
                    .ok_or_else(|| format!("verify: missing {}", scale_spec.name))?;
                let packed = read_exact_range(out_shard, w_info.start, w_info.end - w_info.start)?;
                let scales = read_exact_range(out_shard, s_info.start, s_info.end - s_info.start)?;
                let src_bf16 = read_exact_range(
                    &shard_paths[&weight_src.shard],
                    weight_src.tensor.start,
                    weight_src.tensor.end - weight_src.tensor.start,
                )?;
                let mut max_abs = 0.0f32;
                let mut ref_vals = Vec::with_capacity((*rows) * (*cols));
                let mut rec_vals = Vec::with_capacity((*rows) * (*cols));
                let blocks = cols / 32;
                for r in 0..*rows {
                    for c in 0..*cols {
                        let idx = r * (*cols) + c;
                        let ref_v = bf16_to_f32(u16::from_le_bytes([
                            src_bf16[2 * idx],
                            src_bf16[2 * idx + 1],
                        ]));
                        let rec_v = dequant_fp8_e4m3(packed[idx]) * ue8m0_to_f32(scales[r * blocks + c / 32]);
                        let abs_err = (rec_v - ref_v).abs();
                        if !abs_err.is_finite() {
                            max_abs = abs_err;
                        } else if max_abs.is_finite() && abs_err > max_abs {
                            max_abs = abs_err;
                        }
                        ref_vals.push(ref_v);
                        rec_vals.push(rec_v);
                    }
                }
                let rel = relative_l2(&ref_vals, &rec_vals);
                if !rel.is_finite() || !max_abs.is_finite() || rel > 5e-2 {
                    return Err(format!(
                        "verify: MXFP8 projection {} rel_L2 {rel:.4} exceeds 5e-2 (max_abs={max_abs:.4})",
                        weight_spec.name
                    ));
                }
                checked_mxfp8 = true;
            }
            StepItem::ExpertBank { layer, role, bank, .. } => {
                let prefix = format!("layers.{layer}.experts.{role}");
                let rows = bank.rows();
                let cols = bank.cols();
                let sample_count = bank.num_experts().min(2);
                match recipe {
                    Recipe::Oq3h => {
                        let w_info = &header.tensors[&format!("{prefix}.tq_words")];
                        let r_info = &header.tensors[&format!("{prefix}.tq_rscale")];
                        let i_info = &header.tensors[&format!("{prefix}.tq_isign")];
                        let o_info = &header.tensors[&format!("{prefix}.tq_osign")];
                        let words_per = (rows * ((3 * cols) / 32)) as u64 * 4;
                        let rscale_per = (rows as u64) * 4;
                        let isign_per = ((cols / 32) as u64) * 4;
                        let osign_per = ((rows / 32) as u64) * 4;
                        let shared_isign = i_info.shape.len() == 2;
                        for e in 0..sample_count {
                            let (src_w, src_s) = bank.read_expert_mxfp4(e, shard_paths)?;
                            let ref_w = dequant_mxfp4_matrix(&src_w, &src_s, rows, cols)?;
                            let wb = read_exact_range(out_shard, w_info.start + (e as u64) * words_per, words_per)?;
                            let rb = read_exact_range(out_shard, r_info.start + (e as u64) * rscale_per, rscale_per)?;
                            let ib_off = if shared_isign { 0 } else { (e as u64) * isign_per };
                            let ib = read_exact_range(out_shard, i_info.start + ib_off, isign_per)?;
                            let ob = read_exact_range(out_shard, o_info.start + (e as u64) * osign_per, osign_per)?;
                            let words: Vec<u32> = wb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            let rscale: Vec<f32> = rb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            let isign: Vec<u32> = ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            let osign: Vec<u32> = ob.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            let recon = dequant_t3_matrix(&words, &rscale, &isign, &osign, rows, cols)?;
                            check_rel_l2_bound(&format!("{prefix} expert {e} oQ3h"), &ref_w, &recon, 0.25)?;
                        }
                    }
                    Recipe::Oq3e => {
                        let w_info = &header.tensors[&format!("{prefix}.weight")];
                        let s_info = &header.tensors[&format!("{prefix}.scales")];
                        let b_info = &header.tensors[&format!("{prefix}.biases")];
                        let words_per = (rows * ((3 * cols) / 32)) as u64 * 4;
                        let groups_per = (rows * (cols / nc_opts.group_size)) as u64 * 2;
                        for e in 0..sample_count {
                            let (src_w, src_s) = bank.read_expert_mxfp4(e, shard_paths)?;
                            let ref_w = dequant_mxfp4_matrix(&src_w, &src_s, rows, cols)?;
                            let wb = read_exact_range(out_shard, w_info.start + (e as u64) * words_per, words_per)?;
                            let sb = read_exact_range(out_shard, s_info.start + (e as u64) * groups_per, groups_per)?;
                            let bb = read_exact_range(out_shard, b_info.start + (e as u64) * groups_per, groups_per)?;
                            let words: Vec<u32> = wb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                            let scales: Vec<u16> = sb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                            let biases: Vec<u16> = bb.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                            let recon = dequant_affine_3bit_matrix(&words, &scales, &biases, rows, cols, nc_opts.group_size)?;
                            let bound = if nc_opts.group_size <= 64 { 0.30 } else { 0.35 };
                            check_rel_l2_bound(&format!("{prefix} expert {e} oQ3e"), &ref_w, &recon, bound)?;
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }
    writeln!(log, "verify: {} passed", step.output).ok();
    Ok(())
}

fn finalize_output(
    source: &ShardSource,
    raw_params: &[u8],
    params: &NemoChonkParams,
    out: &Path,
    steps: &[NemoStep],
    moe_layers: &[usize],
    recipe: Recipe,
    nc_opts: NemoChonkOptions,
) -> Result<(), String> {
    super::copy_extras(source, out)?;

    let mut weight_map = BTreeMap::new();
    let mut total_size = 0u64;
    for step in steps {
        let path = out.join(&step.output);
        let size = fs::metadata(&path)
            .map_err(|err| format!("{}: {err}", path.display()))?
            .len();
        let header = source::parse_header(&step.output, &super::read_header(&path)?, size)?;
        for (tensor, info) in &header.tensors {
            if let Some(other) = weight_map.insert(tensor.clone(), step.output.clone()) {
                return Err(format!("{tensor} appears in both {other} and {}", step.output));
            }
            total_size += info.end - info.start;
        }
    }

    let index = json!({
        "metadata": { "total_size": total_size },
        "weight_map": weight_map,
    });
    writer::write_atomic(
        &out.join("model.safetensors.index.json"),
        &serde_json::to_vec_pretty(&index).map_err(|err| err.to_string())?,
    )
    .map_err(|err| err.to_string())?;

    writer::write_atomic(&out.join("params.json"), raw_params).map_err(|err| err.to_string())?;

    let config_bytes = companion_config_json(params, recipe, nc_opts.group_size, moe_layers)?;
    writer::write_atomic(&out.join("config.json"), &config_bytes).map_err(|err| err.to_string())?;

    // Validate output metadata and tensor map before swapping into place.
    let parsed_params = NemoChonkParams::from_file(&out.join("params.json"))
        .map_err(|err| format!("output params.json validation failed: {err}"))?;
    let parsed_cfg: Value = serde_json::from_slice(&config_bytes)
        .map_err(|err| format!("output config.json parse failed: {err}"))?;
    let quant = Quantization::from_config(&parsed_cfg)
        .map_err(|err| format!("output config.json quantization failed: {err}"))?;
    match recipe {
        Recipe::Oq3h => match &quant.oqh {
            Some(OqhConfig::V2 { tensors }) => {
                for &layer in moe_layers {
                    for role in ["w1", "w2"] {
                        let key = format!("layers.{layer}.experts.{role}");
                        if tensors.get(&key) != Some(&TrellisCode::T3) {
                            return Err(format!("output config.json missing T3 entry for {key}"));
                        }
                    }
                }
            }
            other => return Err(format!("output config.json expected omlx_oqh V2, got {other:?}")),
        },
        Recipe::Oq3e => {
            for &layer in moe_layers {
                for role in ["w1", "w2"] {
                    let key = format!("layers.{layer}.experts.{role}");
                    let spec = quant
                        .resolve(&key)
                        .ok_or_else(|| format!("output config.json missing affine spec for {key}"))?;
                    if spec.bits != 3 || spec.group_size != nc_opts.group_size as i32 {
                        return Err(format!("output config.json wrong affine spec for {key}: {spec:?}"));
                    }
                }
            }
        }
        Recipe::Lossless => {}
        _ => {}
    }

    if nc_opts.qscale_suffix == QscaleSuffix::QscaleWeight {
        let plan = validate_weight_map(&parsed_params, &weight_map)
            .map_err(|err| format!("output weight_map failed loader validation: {err}"))?;
        if !nc_opts.keep_non_trunk && plan.skipped_key_count != 0 {
            return Err(format!(
                "output still contains {} skipped non-trunk keys",
                plan.skipped_key_count
            ));
        }
        let expected_storage = match recipe {
            Recipe::Oq3h => RoutedExpertStorage::OqhTrellis,
            Recipe::Oq3e => RoutedExpertStorage::OqhAffine,
            Recipe::Lossless => RoutedExpertStorage::NativeMxfp4,
            _ => unreachable!(),
        };
        for bank in &plan.expert_banks {
            if bank.storage != expected_storage {
                return Err(format!(
                    "layer {} expert bank resolved to {:?}, expected {expected_storage:?}",
                    bank.layer, bank.storage
                ));
            }
        }
        // Sanity check that the first expert tensor is readable from disk.
        if let Some(first_bank) = plan.expert_banks.first()
            && let Some(first_key) = first_bank.w1_keys.first()
        {
            let _ = read_tensor_bytes(out, &weight_map, first_key)?;
        }
    }
    Ok(())
}

/// Print the NemoChonk quantization plan and disk budget without writing files.
pub(crate) fn dry_run(
    options: &Options,
    target: &Path,
    work: &Path,
    source: ShardSource,
    log: &mut dyn Write,
) -> Result<Report, String> {
    let raw_params = source
        .params()
        .ok_or_else(|| "NemoChonk checkpoint is missing params.json".to_owned())?;
    let params_text = std::str::from_utf8(raw_params).map_err(|err| format!("params.json: {err}"))?;
    let params = NemoChonkParams::from_json_str(params_text)
        .map_err(|err| format!("params.json: {err}"))?;
    let (steps, moe_layers) = build_plan(&params, &source, options.calibration.recipe, options.nemochonk)?;
    let source_bytes: u64 = source.shards().iter().map(|s| s.size).sum();
    let output_bytes: u64 = steps.iter().map(|s| s.output_bytes).sum();

    writeln!(
        log,
        "source: {} (NemoChonk, {} shards, {})",
        source.identity(),
        source.shards().len(),
        super::gib(source_bytes)
    )
    .ok();
    writeln!(log, "target: {}", target.display()).ok();
    writeln!(log, "work directory: {}", work.display()).ok();
    writeln!(
        log,
        "recipe: {} ({} MoE layers, group_size={}, trellis_beam={})",
        options.calibration.recipe.as_str(),
        moe_layers.len(),
        options.nemochonk.group_size,
        options.nemochonk.trellis_beam
    )
    .ok();
    if options.calibration.recipe == Recipe::Oq3e
        && options.nemochonk.group_size == 64
        && params.is_nano_95b()
    {
        writeln!(
            log,
            "warning: oq3e with group_size=64 exceeds the 64 GiB 1M memory budget for Nano-95B, use group_size=128 for 64 GiB hosts"
        )
        .ok();
    }
    writeln!(log, "output: {} across {} shards", super::gib(output_bytes), steps.len()).ok();
    for (idx, step) in steps.iter().enumerate() {
        writeln!(
            log,
            "  {:>3}. {} [{} , {}]",
            idx + 1,
            step.output,
            step.label,
            super::gib(step.output_bytes)
        )
        .ok();
    }
    Ok(Report { target: target.to_path_buf(), ..Report::default() })
}

/// Run streaming NemoChonk quantization with journaled crash recovery.
pub(crate) fn run(
    options: &Options,
    target: &Path,
    work: &Path,
    mut source: ShardSource,
    journal_loaded: Option<Journal>,
    log: &mut dyn Write,
) -> Result<Report, String> {
    let raw_params = source
        .params()
        .ok_or_else(|| "NemoChonk checkpoint is missing params.json".to_owned())?
        .to_vec();
    let params_text = std::str::from_utf8(&raw_params).map_err(|err| format!("params.json: {err}"))?;
    let params = NemoChonkParams::from_json_str(params_text)
        .map_err(|err| format!("params.json: {err}"))?;

    let recipe = options.calibration.recipe;
    let nc_opts = options.nemochonk;
    if recipe == Recipe::Oq3e && nc_opts.group_size == 64 && params.is_nano_95b() {
        writeln!(
            log,
            "warning: oq3e with group_size=64 exceeds the 64 GiB 1M memory budget for Nano-95B, use group_size=128 for 64 GiB hosts"
        )
        .ok();
    }

    let (steps, moe_layers) = build_plan(&params, &source, recipe, nc_opts)?;
    let identity = source.identity();
    let config_sha256 = hex_sha256(&sha256_bytes(&raw_params));
    let plan = plan_fingerprint(options, &identity);
    let target_mode = if options.target == Target::InPlace {
        TargetMode::InPlace
    } else {
        TargetMode::Out
    };
    let target_path = target.display().to_string();
    let out = work.join("out");

    let mut journal = match journal_loaded {
        Some(journal) => {
            if let Some(recorded) = journal.state.target_path.as_deref()
                && recorded != target_path
            {
                return Err(format!(
                    "{} holds an unfinished run for {recorded}, not {target_path}.",
                    work.display()
                ));
            }
            if journal.state.plan != plan || journal.state.source != identity {
                if journal.state.has_irreversible_in_place_state(target) {
                    return Err(format!(
                        "{} holds an unfinished in-place run ({}) that already deleted source files. Resume that in-place command instead.",
                        work.display(),
                        journal.state.source
                    ));
                }
                return Err(format!(
                    "{} holds an unfinished run of another plan ({}). Rerun that command or pass --fresh.",
                    work.display(),
                    journal.state.source
                ));
            }
            if journal.state.config_sha256.as_deref().is_some_and(|sha| sha != config_sha256) {
                return Err("source params.json changed since the run started. Pass --fresh.".into());
            }
            for shard in source.shards() {
                if journal.state.source_shards.get(&shard.name) != Some(&shard.identity) {
                    return Err(format!(
                        "source shard {} changed since the run started. Pass --fresh.",
                        shard.name
                    ));
                }
            }
            super::verify_committed_outputs(&out, &journal.state.done, &journal.state.source_shards, log)?;
            journal
        }
        None => {
            let state = JournalState {
                version: 1,
                source: identity.clone(),
                target_mode: Some(target_mode),
                target_path: Some(target_path),
                config_sha256: Some(config_sha256),
                plan,
                source_shards: source
                    .shards()
                    .iter()
                    .map(|shard| (shard.name.clone(), shard.identity.clone()))
                    .collect(),
                ..JournalState::default()
            };
            let journal = Journal::new(work, state);
            journal.save()?;
            journal
        }
    };

    fs::create_dir_all(&out).map_err(|err| format!("{}: {err}", out.display()))?;
    writer::write_atomic(&out.join(journal::INCOMPLETE), b"").map_err(|err| err.to_string())?;
    journal::remove_parts(&out)?;

    let shard_sizes: BTreeMap<String, u64> = source
        .shards()
        .iter()
        .map(|shard| (shard.name.clone(), shard.size))
        .collect();
    let mut last_step_for_shard: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, step) in steps.iter().enumerate() {
        for shard in &step.source_shards {
            last_step_for_shard.insert(shard.clone(), idx);
        }
    }

    let mut report = Report { target: target.to_path_buf(), ..Report::default() };

    for (idx, step) in steps.iter().enumerate() {
        if journal.state.done.contains_key(&step.output) {
            report.steps_skipped += 1;
        } else {
            let fetch_bytes: u64 = step
                .source_shards
                .iter()
                .filter(|shard| source.needs_fetch(shard, None))
                .filter_map(|shard| shard_sizes.get(shard.as_str()))
                .copied()
                .sum();
            let needed = step.output_bytes.saturating_add(fetch_bytes);
            let free = journal::free_bytes(work)?;
            if free < needed {
                return Err(format!(
                    "{} needs {} free and the volume has {}. Free space and rerun the same command to continue.",
                    step.output,
                    super::gib(needed),
                    super::gib(free)
                ));
            }

            let mut shard_paths = BTreeMap::new();
            for shard in &step.source_shards {
                let path = source.ensure(shard, None, &options.stop)?;
                shard_paths.insert(shard.clone(), path);
            }

            let out_path = out.join(&step.output);
            let written = execute_step(step, &shard_paths, &out_path, recipe, nc_opts)?;
            if options.calibration.verify {
                verify_step_spot_check(step, &shard_paths, &out_path, recipe, nc_opts, log)?;
            }

            let file = OutputFile {
                path: step.output.clone(),
                size: written.size,
                sha256: hex_sha256(&written.sha256),
                payload: Some((written.payload_start, hex_sha256(&written.payload_sha256))),
            };
            writeln!(
                log,
                "[{}/{}] {} [{}] ({})",
                idx + 1,
                steps.len(),
                step.output,
                step.label,
                super::gib(file.size)
            )
            .ok();
            journal.state.done.insert(step.output.clone(), file);
            journal.save()?;
            report.steps_run += 1;
            options.stop.check(&Point::Committed { output: &step.output })?;
        }

        if matches!(source, ShardSource::Hf(_)) {
            let releasable: Vec<String> = step
                .source_shards
                .iter()
                .filter(|shard| {
                    last_step_for_shard.get(shard.as_str()) == Some(&idx)
                        && !journal.state.released.contains(shard.as_str())
                })
                .cloned()
                .collect();
            for shard in releasable {
                journal.state.released.insert(shard.clone());
                journal.save()?;
                source.release(&shard)?;
                options.stop.check(&Point::Released { shard: &shard })?;
            }
        }
    }

    options.stop.check(&Point::Finalizing)?;
    finalize_output(&source, &raw_params, &params, &out, &steps, &moe_layers, recipe, nc_opts)?;

    journal.state.phase = Phase::Swapping;
    journal.save()?;
    let swapped = super::swap(options, target, work, &journal)?;
    report.files = swapped.files;
    writeln!(log, "finished {}", target.display()).ok();
    Ok(report)
}
