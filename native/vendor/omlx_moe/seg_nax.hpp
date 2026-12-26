// SPDX-License-Identifier: Apache-2.0
// Adapted from installed oMLX 0.8.4, omlx/patches/m5_gather_qmm_nax.py.
// Source SHA-256 a5ca8e9fdffd3a586554c648c4b6cb49e51a244c05e985ecbe112370f235b557.
// The full segmented (seg), double-buffered (db) and single-buffered (sb) sorted
// NAX gather schedules with BM 16/32/64/96/128, BK 64/128, the tile-on-x layout
// and threadgroup padding: the plain affine product (MoE down projection) and
// the row-mapped split affine clamped SwiGLU (MoE gate/up). The FP4 operand is
// left out.
// Extended locally with 2/3/5/6-bit TileLoader unpacking, weighted SwiGLU and
// single-buffered software-pipelined 16-row simdgroup schedules.
#pragma once

#include <string>

namespace vf::omlx_moe::seg {

inline constexpr auto header = R"nax(
using namespace metal;
using namespace mlx::steel;

namespace omlx_gqmm {

STEEL_CONST int kBN = 64;
STEEL_CONST int kWN = 2;
STEEL_CONST short kSN = kBN / kWN;
STEEL_CONST short kSK = 32;
STEEL_CONST short kTN = kSN / 16;
STEEL_CONST short kTK = kSK / 16;

// Tile geometry: BM rows in BM / kSM row simdgroups times kWN column
// simdgroups, K steps BK deep. kLT loader threads dequantize the kBN x BK
// weight tile, each kVPT consecutive values of one weight row: every
// thread when they split the tile evenly, else the largest power of two
// below the thread count (96-row tiles: 128 of 192).
template <int BM, int BK, short SM = (BM <= 32 ? short(16) : short(32))>
struct Geo {
  STEEL_CONST int kBM = BM;
  STEEL_CONST int kBK = BK;
  STEEL_CONST short kSM = SM;
  STEEL_CONST short kTM = kSM / 16;
  STEEL_CONST int kWM = BM / kSM;
  STEEL_CONST int kThreads = kWM * kWN * 32;
  STEEL_CONST int kLT = (kThreads & (kThreads - 1)) == 0
      ? kThreads
      : (kThreads > 256 ? 256 : (kThreads > 128 ? 128 : 64));
  STEEL_CONST int kVPT = kBN * BK / kLT;
  STEEL_CONST int kTPR = BK / kVPT;
  static_assert((BM == 16 || BM % 32 == 0) && BM % SM == 0 && BK % kSK == 0, "tile geometry");
  static_assert(kTPR >= 1 && kTPR * kVPT == BK, "loader split");
};

template <typename...>
using void_t = void;

template <typename G, typename = void>
struct GeoRows {
  STEEL_CONST short kSM = 32;
  STEEL_CONST short kTM = 2;
};

template <typename G>
struct GeoRows<G, void_t<decltype(G::kSM)>> {
  STEEL_CONST short kSM = G::kSM;
  STEEL_CONST short kTM = G::kTM;
};

// Affine: w = scale * q + bias computed in fp32 and rounded once to T, as
// mlx's dequantize() does (scale * q is exact in fp32).
template <typename T, int GS, int BITS>
struct AffineQ {
  using WT = T;
  STEEL_CONST int kBits = BITS;
  STEEL_CONST int kGroup = GS;
  const device T* scales;
  const device T* biases;

  struct P {
    float s;
    float b;
  };

  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
    biases += n;
  }
  METAL_FUNC P params(const int g) const thread {
    return P{float(scales[g]), float(biases[g])};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    return static_cast<WT>(p.s * float(q) + p.b);
  }
};

// Gate/up pairing (activation epilogue): weight rows [gate; up] of one
// expert, half_n rows each. Row r of a paired kBN x BK weight tile loads
// weight row pair_row(r) past the tile's first gate row: 16-row blocks
// alternate the gate and the up rows of the same 16 output columns, so the
// two 16-column fragments of every simdgroup's 32-column block accumulate
// gate and up of the same output columns in the same lanes.
METAL_FUNC int pair_row(const int r, const int half_n) {
  return ((r >> 4) & 1) * half_n + ((r >> 5) << 4) + (r & 15);
}

// Split gate/up: gate and up are separate [E, half_n, K] operands.
// True when loader thread lid loads an up row (the odd 16-row blocks).
// The caller passes that thread the up operand; its row there is pair_row(r, 0).
template <typename G>
METAL_FUNC bool loads_up(const uint lid) {
  return ((lid / G::kTPR) >> 4) & 1;
}

// Epilogue operands. EPI 2 reads limit, in T.
// EPI 3 reads the float SwiGLU-OAI constants and the tile's expert scales.
// EPI 4 reads the FP32 limit and route weights in sorted row order.
template <typename T>
struct ActArgs {
  T limit;
  float alpha;
  float bound;
  float beta;
  float gate_scale;
  float up_scale;
  float weighted_limit;
  const device float* row_w;
};

// Activation epilogue of a paired simdgroup block (defined with the
// activation kernels only; see _ACT_HEADER).
template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    const int row_start,
    thread const ActArgs<T>& args);

// Weight-tile loader: loader thread lid owns row lid / kTPR of the
// kBN x BK tile and the kVPT values from column (lid % kTPR) * kVPT, in
// kNG chunks that each lie in one quantization group. fetch() reads the
// packed words and group parameters of one K step, store() dequantizes
// them into threadgroup memory (row stride BKP). The *_tail variants
// cover a K tail of k_valid (a multiple of 32) columns and never touch a
// word or group at or past it. PAIR maps tile rows through pair_row().
template <typename Q, typename G, bool PAIR = false>
struct TileLoader {
  using WT = typename Q::WT;
  using P = typename Q::P;
  STEEL_CONST int kBits = Q::kBits;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kWords = kVPT * kBits / 32;
  STEEL_CONST int kPer = 32 / kBits;
  STEEL_CONST uint32_t kMask = (1u << kBits) - 1u;
  STEEL_CONST int kGV = kVPT < Q::kGroup ? kVPT : Q::kGroup;
  STEEL_CONST int kNG = kVPT / kGV;
  STEEL_CONST int kWPG = kGV * kBits / 32;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kWords * 32 == kVPT * kBits, "whole words per thread");
  static_assert(kWPG >= 1 && kNG * kWPG == kWords, "group split");

  const device uint32_t* src;
  Q q;
  const short row;
  const short col;
  uint32_t raw[kWords];
  P p[kNG];

  METAL_FUNC TileLoader(
      const device uint8_t* w_tile,
      const int K,
      thread const Q& q_,
      const uint lid,
      const int half_n = 0) thread
      : q(q_),
        row(short(lid / G::kTPR)),
        col(short((lid % G::kTPR) * kVPT)) {
    const size_t w_off = PAIR ? size_t(pair_row(row, half_n)) : size_t(row);
    src = (const device uint32_t*)(w_tile + w_off * (K * kBits / 8) +
                                   col * kBits / 8);
    q.advance(w_off * (K / Q::kGroup));
  }

  METAL_FUNC void fetch(const int kb) thread {
    const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
    if constexpr (kWords == 4) {
      const uint4 v = *(const device packed_uint4*)ptr;
      raw[0] = v.x;
      raw[1] = v.y;
      raw[2] = v.z;
      raw[3] = v.w;
    } else if constexpr (kWords == 2) {
      const uint2 v = *(const device packed_uint2*)ptr;
      raw[0] = v.x;
      raw[1] = v.y;
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kWords; i++) {
        raw[i] = ptr[i];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
    }
  }

  METAL_FUNC void fetch_tail(const int kb, const int k_valid) thread {
    const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      if (col + (i * 32) / kBits < k_valid) {
        raw[i] = ptr[i];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      if (col + g * kGV < k_valid) {
        p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
      }
    }
  }

  template <bool FULL = false>
  METAL_FUNC void store_words(threadgroup WT* Ws, const int k_valid) const
      thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    if constexpr (FULL && kBits == 2) {
      STEEL_PRAGMA_UNROLL
      for (short w = 0; w < kWords; ++w) {
        const auto pg = p[w / kWPG];
        const float sc[4] = {pg.s, pg.s * 0.25f, pg.s * 0.0625f, pg.s * 0.015625f};
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; ++h) {
          vec<WT, 8> v;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 8; ++i) {
            const short shift = (i % 4) * 2;
            const uint32_t byte = raw[w] >> (h * 16 + (i / 4) * 8);
            v[i] = static_cast<WT>(sc[i % 4] * float(byte & (3u << shift)) + pg.b);
          }
          *(threadgroup vec<WT, 8>*)(dst + w * 16 + h * 8) = v;
        }
      }
    } else if constexpr (FULL && kBits == 3) {
      STEEL_PRAGMA_UNROLL
      for (short g8 = 0; g8 < kVPT; g8 += 8) {
        const short bit0 = g8 * 3;
        const short w0 = bit0 / 32;
        const short s0 = bit0 % 32;
        uint32_t bits24 = raw[w0] >> s0;
        if (s0 > 8 && w0 + 1 < kWords) {
          bits24 |= raw[w0 + 1] << (32 - s0);
        }
        const auto pg = p[g8 / kGV];
        vec<WT, 8> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 8; ++j) {
          v[j] = Q::dq(pg, (bits24 >> (j * 3)) & 7u);
        }
        *(threadgroup vec<WT, 8>*)(dst + g8) = v;
      }
    } else if constexpr (kBits == 2 || kBits == 3 || kBits == 5 || kBits == 6) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kVPT; ++i) {
        if (FULL || col + i < k_valid) {
          const short bit = i * kBits;
          const short word = bit / 32;
          const short shift = bit % 32;
          uint32_t code = raw[word] >> shift;
          if (shift > 32 - kBits && word + 1 < kWords) {
            code |= raw[word + 1] << (32 - shift);
          }
          dst[i] = Q::dq(p[i / kGV], code & kMask);
        }
      }
    } else {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kWords; i++) {
        if (FULL || col + i * kPer < k_valid) {
          vec<WT, kPer> v;
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < kPer; j++) {
            v[j] = Q::dq(p[i / kWPG], (raw[i] >> (kBits * j)) & kMask);
          }
          *(threadgroup vec<WT, kPer>*)(dst + i * kPer) = v;
        }
      }
    }
  }

  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    store_words<true>(Ws, G::kBK);
  }

  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kVPT; i++) {
      dst[i] = WT(0);
    }
  }
};

// One 32-deep sub-step of a simdgroup's kSM x 32 block: full row blocks run
// tile_matmad_nax; partial ones skip the 16-row fragments without rows
// (the tensor ops of the others are the ones tile_matmad_nax issues).
template <typename T, typename WT, int BKP, bool FULL, short TM>
METAL_FUNC void sub_step(
    thread NAXTile<float, TM, kTN>& Dtile,
    const device T* xn,
    const threadgroup WT* ws,
    const int K,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, TM, kTK> Atile;

    volatile int compiler_barrier;

    Atile.load(xn, K);
    Btile.template load<WT, BKP, 1>(ws);

    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});

    (void)compiler_barrier;
  } else {
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        Arow.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

// Row-mapped activations (MAP): sorted row r of the product is token row
// rmap[r] of x, read in place instead of from a replicated copy. a_off[i][h]
// is this lane's element offset of activation row i * 16 + h * 8 + sc.y of
// its simdgroup block (rmap[row] * K + sc.x; rows past the block point at
// its last row), so lane values are exactly those NAXTile::load reads from
// the copy.
template <typename T, short R, short TM>
METAL_FUNC void load_a_map(
    thread NAXTile<T, R, kTK>& A,
    const device T* xk,
    const thread uint (&a_off)[TM][2],
    const short i0) {
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R; r++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const device T* xp = xk + a_off[i0 + r][h];
      STEEL_PRAGMA_UNROLL
      for (short kk = 0; kk < kTK; kk++) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(xp + kk * 16);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
          A.frag_at(r, kk)[h * 4 + c] = v[c];
        }
      }
    }
  }
}

// sub_step with row-mapped activations (xk: the token rows advanced to this
// sub-step's K offset): the same fragment values (rows past sgp_sm of a
// partial block zero as load_safe makes them) and the same tensor ops in the
// same order.
template <typename T, typename WT, int BKP, bool FULL, short TM>
METAL_FUNC void sub_step_map(
    thread NAXTile<float, TM, kTN>& Dtile,
    const device T* xk,
    const thread uint (&a_off)[TM][2],
    const threadgroup WT* ws,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, TM, kTK> Atile;

    volatile int compiler_barrier;

    load_a_map<T, TM, TM>(Atile, xk, a_off, 0);
    Btile.template load<WT, BKP, 1>(ws);

    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});

    (void)compiler_barrier;
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < TM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        load_a_map<T, 1, TM>(Arow, xk, a_off, mm);
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          if (mm * 16 + h * 8 + sc.y >= sgp_sm) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < kTK; kk++) {
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; c++) {
                Arow.frag_at(0, kk)[h * 4 + c] = T(0);
              }
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

// Element offsets of this lane's activation rows (see load_a_map) for the
// simdgroup block starting at tile row m0 of a tile of tile_rows rows at
// sorted row row_start.
template <short TM>
METAL_FUNC void map_rows(
    thread uint (&a_off)[TM][2],
    const device uint32_t* rmap,
    const int row_start,
    const int tile_rows,
    const int m0,
    const int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < TM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(m0 + i * 16 + h * 8 + int(sc.y), tile_rows - 1);
      a_off[i][h] = rmap[row_start + r] * uint(K) + uint(sc.x);
    }
  }
}

// seg: mlx's segmented sorted gather kernel (affine_gather_qmm_rhs_seg_nax /
// fp_gather_qmm_rhs_seg_nax): one single-expert BM x kBN tile per
// threadgroup, the weight tile of each BK-deep K step dequantized into
// threadgroup memory between two barriers. K tail (K % BK, a multiple of
// 32): only its sub-steps run. N tail: weight rows past N are zero, stores
// are bounded.
//
// EPI > 0 (activation epilogue; N = 2 * half_n [gate; up] rows, aligned):
// the tile of fused columns [y_col, y_col + kBN) computes gate and up of
// output columns [y_col / 2, y_col / 2 + kBN / 2) through the paired row
// map and writes act(gate, up) to the [M, half_n] output.
// SPLIT: see loads_up; N is still 2 * half_n.
template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI = 0,
    bool MAP = false,
    bool SPLIT = false>
METAL_FUNC void gather_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs<T> args = ActArgs<T>{}) {
  using WT = typename Q::WT;
  constexpr bool kPair = EPI != 0;
  static_assert(!kPair || ALIGN_N, "paired gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  // First weight row of the tile past the expert's rows and the output
  // row stride (paired: the tile's first output column, half_n columns).
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const int ldy = kPair ? half_n : N;

  const size_t w_row = size_t(expert) * (SPLIT ? half_n : N) + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, SPLIT ? 0 : half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  if constexpr (!MAP) {
    x += size_t(row_start) * K;
  }
  y += size_t(row_start) * ldy + w_col;

  constexpr short kSM = GeoRows<G>::kSM;
  constexpr short kTM = GeoRows<G>::kTM;
  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const bool sg_active = sgp_sm > 0;
  uint a_off[kTM][2];
  if constexpr (MAP) {
    map_rows<kTM>(a_off, rmap, row_start, rows, int(tm), K);
  }

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  // MAP: xn walks K over the token rows; a_off selects each lane's rows.
  const device T* xn = MAP ? x : x + tm * K;
  const threadgroup WT* ws = Ws + tn * BKP;

  dispatch_bool(sgp_sm == kSM, [&](auto kAlignedM) {
    for (int k = 0; k < K_it; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch(k);
          loader.store(Ws);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
      xn += G::kBK;
    }

    if (!ALIGN_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch_tail(K_it, k_remain);
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value, kTM>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }

    if constexpr (kPair) {
      if (sg_active) {
        store_act<T, EPI>(
            Dtile, y + tm * ldy + tn / 2, ldy, int(sgp_sm), row_start + tm, args);
      }
    } else if (kAlignedM.value && sgp_sn == kSN) {
      Dtile.store(y + tm * N + tn, N);
    } else if (sg_active) {
      Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
    }
  });
}

// db: the same tiles and arithmetic with double-buffered 64-deep weight
// tiles: the packed words of step k + 1 are fetched before the tensor ops
// of step k and dequantized into the other buffer after them, so each K
// step has a single barrier. Activation fragments are read straight from
// device memory (rows past the tile are clamped to its last row and never
// stored) and 16-row fragments without rows of the tile are skipped.
// Requires K % 64 == 0 and N % 64 == 0. EPI > 0: the activation epilogue
// of gather_seg, SPLIT as there.
template <
    typename T,
    typename Q,
    typename G,
    int EPI = 0,
    bool MAP = false,
    bool SPLIT = false>
METAL_FUNC void gather_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs<T> args = ActArgs<T>{}) {
  using WT = typename Q::WT;
  static_assert(G::kBK == 64, "db runs 64-deep K steps");
  constexpr bool kPair = EPI != 0;
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;

  const size_t w_row = size_t(expert) * (SPLIT ? half_n : N) + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, SPLIT ? 0 : half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);

  constexpr short kSM = GeoRows<G>::kSM;
  constexpr short kTM = GeoRows<G>::kTM;
  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  // MAP: x holds the token rows; offsets address them through rmap.
  const device T* xs = MAP
      ? x
      : x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;

  const short2 sc = BaseNAXFrag::get_coord();
  metal::conditional_t<MAP, uint, int> x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      if constexpr (MAP) {
        x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) +
            uint(sc.x);
      } else {
        x_off[i][h] = r * K + sc.x;
      }
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (loads) {
    loader.fetch(0);
    loader.store(Ws);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more && loads) {
      loader.fetch(kb + 1);
    }
    const threadgroup WT* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_UNROLL
    for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      NAXTile<WT, kTN, 2> Btile;
      Btile.template load<WT, BKP, 1>(wb + kk1);
      const int k = kb * G::kBK + kk1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = xs + x_off[i][h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more && loads) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_act<T, EPI>(
          D,
          y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN),
          half_n,
          rows,
          row_start + m0,
          args);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
    if (rows >= kSM) {
      D.store(yb, N);
    } else if (rows > 0) {
      D.store_safe(yb, N, short2(kSN, short(rows)));
    }
  }
}

// sb: single-buffered software-pipelined schedule with BK-deep K steps (128
// deep fits in half the threadgroup memory of double buffering) and 16-row
// simdgroup tiles (kSM = 16, kTM = 1). Packed weights for step kb + 1 are
// fetched into registers while NAX runs the sub-steps of step kb.
template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI = 0,
    bool MAP = false,
    bool SPLIT = false,
    bool SKIP_INACTIVE = true>
METAL_FUNC void gather_sb(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs<T> args = ActArgs<T>{}) {
  using WT = typename Q::WT;
  constexpr bool kPair = EPI != 0;
  static_assert(!kPair || ALIGN_N, "paired gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const int k_remain = K - K_it * G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;

  const uint lid = sgid * 32 + lane;
  const bool loads = G::kLT == G::kThreads || lid < uint(G::kLT);
  const size_t w_row = size_t(expert) * (SPLIT ? half_n : N) + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, loads ? lid : 0u, SPLIT ? 0 : half_n);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  constexpr short kSM = GeoRows<G>::kSM;
  constexpr short kTM = GeoRows<G>::kTM;
  const int m0 = kSM * int(sgid / kWN);
  const int tn = kSN * int(sgid % kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const device T* xs = MAP
      ? x
      : x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;

  const short2 sc = BaseNAXFrag::get_coord();
  metal::conditional_t<MAP, uint, int> x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      if constexpr (MAP) {
        x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) +
            uint(sc.x);
      } else {
        x_off[i][h] = r * K + sc.x;
      }
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + tn * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (K_it > 0) {
    if (loads && row_live) {
      loader.fetch(0);
    }
    for (int kb = 0; kb < K_it; kb++) {
      if (loads) {
        if (row_live) {
          loader.store(Ws);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (kb + 1 < K_it) {
        if (loads && row_live) {
          loader.fetch(kb + 1);
        }
      } else if constexpr (!ALIGN_K) {
        if (k_remain > 0 && loads && row_live) {
          loader.fetch_tail(K_it, k_remain);
        }
      }
      if (!SKIP_INACTIVE || m_frags > 0) {
        STEEL_PRAGMA_UNROLL
        for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
          NAXTile<WT, kTN, 2> Btile;
          Btile.template load<WT, BKP, 1>(wsg + kk1);
          const int k = kb * G::kBK + kk1;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kTM; i++) {
            if (i < m_frags) {
              NAXTile<T, 1, 2> Atile;
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; h++) {
                const device T* xp = xs + x_off[i][h] + k;
                const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
                  Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short kk = 0; kk < 2; kk++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kTN; j += 2) {
                  BaseNAXFrag::mma(
                      D.frag_at(i, j),
                      D.frag_at(i, j + 1),
                      Atile.frag_at(0, kk),
                      metal::bool_constant<false>{},
                      Btile.frag_at(j, kk),
                      Btile.frag_at(j + 1, kk),
                      metal::bool_constant<true>{});
                }
              }
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (!ALIGN_K) {
    if (k_remain > 0) {
      if (K_it == 0 && loads && row_live) {
        loader.fetch_tail(0, k_remain);
      }
      if (loads) {
        if (row_live) {
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!SKIP_INACTIVE || m_frags > 0) {
        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
          NAXTile<WT, kTN, 2> Btile;
          Btile.template load<WT, BKP, 1>(wsg + kk1);
          const int k = K_it * G::kBK + kk1;
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < kTM; i++) {
            if (i < m_frags) {
              NAXTile<T, 1, 2> Atile;
              STEEL_PRAGMA_UNROLL
              for (short h = 0; h < 2; h++) {
                const device T* xp = xs + x_off[i][h] + k;
                const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
                const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
                STEEL_PRAGMA_UNROLL
                for (short c = 0; c < 4; c++) {
                  Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
                  Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
                }
              }
              STEEL_PRAGMA_UNROLL
              for (short kk = 0; kk < 2; kk++) {
                STEEL_PRAGMA_UNROLL
                for (short j = 0; j < kTN; j += 2) {
                  BaseNAXFrag::mma(
                      D.frag_at(i, j),
                      D.frag_at(i, j + 1),
                      Atile.frag_at(0, kk),
                      metal::bool_constant<false>{},
                      Btile.frag_at(j, kk),
                      Btile.frag_at(j + 1, kk),
                      metal::bool_constant<true>{});
                }
              }
            }
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_act<T, EPI>(
          D,
          y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN),
          half_n,
          rows,
          row_start + m0,
          args);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * N + y_col + tn;
    if (rows >= kSM && sgp_sn == kSN) {
      D.store(yb, N);
    } else if (rows > 0 && sgp_sn > 0) {
      D.store_safe(yb, N, short2(sgp_sn, short(rows)));
    }
  }
}

// The row tile and output column of this threadgroup. GX == 0: grid
// (columns, tiles) as mlx lays it out. GX > 0: tile t on grid x t % GX and
// (t / GX, column) on y, so all threadgroups of a row tile share one x
// coordinate and a tile's columns run GX threadgroups apart.
template <int GX>
METAL_FUNC bool tile_of(
    const device uint32_t* tiles,
    const uint tile_count,
    const uint3 tid,
    const int N,
    thread uint4& desc,
    thread int& y_col) {
  uint t;
  uint c;
  if constexpr (GX > 0) {
    const uint n_cols = uint((N + kBN - 1) / kBN);
    t = (tid.y / n_cols) * GX + tid.x;
    c = tid.y % n_cols;
  } else {
    t = tid.y;
    c = tid.x;
  }
  if (t >= tile_count) {
    return false;
  }
  desc = *((const device uint4*)tiles + t);
  y_col = int(c) * kBN;
  return true;
}

} // namespace omlx_gqmm

inline float vf_bailing_sigmoid_f32(float);
namespace omlx_gqmm {

// The unfused path's activation on the two rounded projections, op for op
// and every intermediate in T like MLX's compiled kernel of
// nn.silu(gate) * up (Sigmoid, Multiply, Multiply); EPI == 2 first clips
// like GLM-5.3's clamped SwiGLU: gate = minimum(gate, limit),
// up = minimum(maximum(up, -limit), limit).
// EPI == 3 is MiniMax's scaled SwiGLU-OAI, every intermediate in float.
// Gate and up are scaled per expert and clipped as above.
// The result is gate * sigmoid(alpha * gate) * (up + beta).
template <typename T, int EPI>
METAL_FUNC T act(T g, T u, thread const ActArgs<T>& a, float row_w) {
  if constexpr (EPI == 4) {
    float fg = float(g);
    float fu = float(u);
    const float lim = a.weighted_limit;
    if (lim > 0.0f) {
      fu = clamp(fu, -lim, lim);
      fg = min(fg, lim);
    }
    const float y = 1.0f / (1.0f + metal::precise::exp(fabs(fg)));
    const float sig = (fg < 0.0f) ? y : (1.0f - y);
    const float weighted = ((fg * sig) * fu) * row_w;
    return static_cast<T>(weighted);
  } else if constexpr (EPI == 5) {
    const float fg = float(g), fu = float(u), lim = a.weighted_limit;
    const float silu = fg * vf_bailing_sigmoid_f32(fg);
    return static_cast<T>((lim > 0.0f && !metal::isnan(silu) ? min(silu, lim) : silu) *
                          (lim > 0.0f && !metal::isnan(fu) ? clamp(fu, -lim, lim) : fu));
  } else if constexpr (EPI == 3) {
    const float fg = Minimum()(Multiply()(float(g), a.gate_scale), a.bound);
    const float fu = Minimum()(
        Maximum()(Multiply()(float(u), a.up_scale), -a.bound), a.bound);
    return static_cast<T>(Multiply()(
        Multiply()(fg, Sigmoid()(Multiply()(a.alpha, fg))),
        Add()(fu, a.beta)));
  } else {
    if constexpr (EPI == 2) {
      g = Minimum()(g, a.limit);
      u = Minimum()(Maximum()(u, T(-a.limit)), a.limit);
    }
    return Multiply()(Multiply()(g, Sigmoid()(g)), u);
  }
}

// D.frag_at(i, 0) holds gate and D.frag_at(i, 1) up of the same 16 output
// columns (pair_row), so each lane holds both projections of its (row,
// column) elements. Each is rounded to T as the plain store rounds it,
// then act() writes the [rows, 16] block of the [M, ld] output (y points
// at its first element).
template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    const int row_start,
    thread const ActArgs<T>& args) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < DTile::kTileRows; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < BaseNAXFrag::kElemRows; h++) {
      const int r = i * BaseNAXFrag::kFragRows +
          h * BaseNAXFrag::kElemRowsJump + sc.y;
      if (r < rows) {
        float row_w = 1.0f;
        if constexpr (EPI == 4) {
          row_w = args.row_w[row_start + r];
        }
        vec<T, BaseNAXFrag::kElemCols> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
          const short e = h * BaseNAXFrag::kElemCols + j;
          v[j] = act<T, EPI>(
              static_cast<T>(D.frag_at(i, 0)[e]),
              static_cast<T>(D.frag_at(i, 1)[e]),
              args, row_w);
        }
        *(device vec<T, BaseNAXFrag::kElemCols>*)(y + size_t(r) * ld + sc.x) =
            v;
      }
    }
  }
}

} // namespace omlx_gqmm
)nax";

// Plain affine product: inputs x, w, scales, biases, tiles, tile_count, params.
// Templates T, GS, BITS, SCHED, ALIGN_N, ALIGN_K, BM, BK, GX, PAD.
inline constexpr auto plain_source = R"nax(
    using Q = omlx_gqmm::AffineQ<T, GS, BITS>;
    constexpr short kGeoSM = (BM <= 32 || SCHED == 2 || SCHED == 3) ? short(16) : short(32);
    using G = omlx_gqmm::Geo<BM, BK, kGeoSM>;
    using WT = typename Q::WT;
    constexpr int BKP = BK + 16 / sizeof(WT);
    threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP +
                      PAD / sizeof(WT)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(
            tiles, tile_count[0], threadgroup_position_in_grid, params[0],
            desc, y_col)) {
        return;
    }
    Q q{scales, biases};
    if constexpr (SCHED == 1) {
        omlx_gqmm::gather_db<T, Q, G>(
            x, tiles, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
    } else if constexpr (SCHED == 2 || SCHED == 3) {
        omlx_gqmm::gather_sb<T, Q, G, ALIGN_N, ALIGN_K, 0, false, false, SCHED == 2>(
            x, tiles, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
    } else {
        omlx_gqmm::gather_seg<T, Q, G, ALIGN_N, ALIGN_K>(
            x, tiles, (const device uint8_t*)w, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup);
    }
)nax";

// Row-mapped split affine SwiGLU: inputs x, w, scales, biases, wu, su, bu,
// tiles, tile_count, params, lim, rmap.
// Templates T, GS, BITS, SCHED, EPI, ALIGN_K, BM, BK, GX, PAD.
inline std::string split_act_source(const char* operands = "    const omlx_gqmm::ActArgs<T> args{lim[0]};\n") {
    return std::string(R"nax(
    using Q = omlx_gqmm::AffineQ<T, GS, BITS>;
    constexpr short kGeoSM = (BM <= 32 || SCHED == 2 || SCHED == 3) ? short(16) : short(32);
    using G = omlx_gqmm::Geo<BM, BK, kGeoSM>;
    using WT = typename Q::WT;
    constexpr int BKP = BK + 16 / sizeof(WT);
    threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP +
                      PAD / sizeof(WT)];
    uint4 desc;
    int y_col;
    if (!omlx_gqmm::tile_of<GX>(
            tiles, tile_count[0], threadgroup_position_in_grid, params[0],
            desc, y_col)) {
        return;
    }
    const bool up_row = omlx_gqmm::loads_up<G>(
        simdgroup_index_in_threadgroup * 32 + thread_index_in_simdgroup);
    Q q{up_row ? su : scales, up_row ? bu : biases};
    const device uint8_t* w_sel = (const device uint8_t*)(up_row ? wu : w);
)nax") + operands + R"nax(
    if constexpr (SCHED == 1) {
        omlx_gqmm::gather_db<T, Q, G, EPI, true, true>(
            x, rmap, w_sel, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, args);
    } else if constexpr (SCHED == 2 || SCHED == 3) {
        omlx_gqmm::gather_sb<T, Q, G, true, ALIGN_K, EPI, true, true, SCHED == 2>(
            x, rmap, w_sel, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, args);
    } else {
        omlx_gqmm::gather_seg<T, Q, G, true, ALIGN_K, EPI, true, true>(
            x, rmap, w_sel, q, desc, y_col, y, params[0],
            params[1], Ws, simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup, args);
    }
)nax";
}

// The weighted epilogue also reads the FP32 row_w input and FP32 limit.
inline std::string split_weighted_act_source() {
    return split_act_source("    const omlx_gqmm::ActArgs<T> args{T(0), 0, 0, 0, 0, 0, lim[0], row_w};\n");
}

} // namespace vf::omlx_moe::seg
