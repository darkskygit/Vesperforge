# Vesperforge System Architecture and Numerical Invariants

## 1. Execution Split and FFI Boundary

Rust owns request admission, tokenization, chat templates, multimodal patch coordinates, precision plan selection, memory budgets, continuous-batch scheduling, transactional savepoints, and online sentinel checks. C++20 and Metal own numerical execution on Apple MLX and Metal 4 NAX tensor operations.

The runtime crosses the FFI boundary once per prefill cohort step, decode tick, or diffusion step group:

- Stateless point-wise projections, RMSNorm, hyper-connections (HC), and sorted MoE projections run once across all active rows in a ragged cohort (`[sum(rows_i), D]`) without padding.
- Stateful sequence operators (GDN, KDA, QSA, sparse MLA, full SDPA, and per-layer embeddings) step per request segment while preserving independent KV caches, unfinished sparse-index blocks, convolution tails, and FP32 recurrent state.
- Every fused Metal operator is gated by a synthetic `0-ULP` parity suite against the stock MLX reference graph before entering the default `exact` / `auto` path, with seven verified exceptions: QSA sparse prefill attention on NAX and non-NAX GPUs (which keeps bit-exact block selection and bit-exact chunk and cohort self-consistency while verifying output against the stock reference within tolerance), `MOSS-Image` `--precision auto` native `BF16` block projections with an `FP32` residual trunk (with `--precision exact` retaining the full `TF32`/`FP32` path, and `VESPERFORGE_MOSS_FP16_PROJ=1` / `VESPERFORGE_MOSS_FP16_SDPA=1` available as explicit opt-in prescaled `FP16` paths), Ling-3.2 fused Metal kernels (paged Flash-MLA prefill, block-FP8 matrix MoE prefill, and 2-pass paged MLA decode, which keep bit-exact single-row, batched-decode, and NextN verify self-consistency while verifying output against the FP32 reference within tolerance), ERNIE-5.5 prefill kernels (`Plan::C_ERNIE55_PREFILL`, using Metal 4 NAX 4-SG Split-D prefill attention and BF16 absorbed MLA matmul verified within tolerance against the FP32 reference, while `--precision exact`, decode and DSpark verification keep bit-exact FP32/reference paths), affine NAX decode projections for Qwen3.8-27B and Qwen4-35B-A3B (`Plan::C_VERIFY_NAX_QMV`, verified within tolerance against the FP32 reference on NAX GPUs for two to four native greedy lanes and for eight-row DFlash2 verification on one eligible greedy Qwen3.8-27B lane), DeepSeek-V4.1 sparse attention for NAX prefill chunks of at least 16 rows (`Plan::C_DS41_PREFILL`, verified within tolerance against the FP32 reference), and Metal 4 NAX 4-SG Split-D BF16 decode SDPA for Qwen3.8-27B (`Plan::C_VERIFY_NAX_SDPA`, verified within tolerance against the FP32 reference for one to four greedy lanes on NAX GPUs, while `--precision exact`, sampled or constrained lanes, Qwen4-35B-A3B at `W = 1` and GPUs without NAX keep bit-exact paths).
- Every custom Metal kernel in `native/` is built through `vf::metal_kernel` (`native/metal_kernel.hpp`). On a GPU without NAX a launch of more than 256 threads uses a build that carries `max_total_threads_per_threadgroup(512)` or `(1024)`, the smallest bound that covers it, so the compiler keeps the pipeline launchable even where an older GPU would trade threads for registers. The attribute changes register allocation only, not results. Launches of up to 256 threads and every launch on a NAX GPU use the unchanged source. The three routes that launch 1,024-thread kernels without another check (indexed QSA decode, its batched form and GLM sparse MLA decode) also run a one-time launch check and take their stock MLX path if it fails.

## 2. Full `max_position_embeddings` Context Support (1M+ Tokens)

No artificial context ceilings (such as 200K or 256K cliffs) are hardcoded in either the scheduler or Metal kernels:

- **Prefill chunking**: Full chunks (`4,096` tokens on `Qwen4-35B-A3B`, `1,024` tokens on `GLM-5.3-Flash`, `Qwen3.8-27B` and on `Qwen3.8-Flash-Next` on smaller hosts) and 8-layer grouped evaluation remain active across the model's full `config.json` `max_position_embeddings` (`1,000,000` to `1,048,576+` tokens).
- **Sparse block selection and zero-mirror BF16 QSA scoring**:
  - Both `qsa_singleton` / `flash_batch_qsa` (4-token QSA blocks) and `glm53` / `glm_sparse_nax` (sparse MLA pools) generalize beyond single 64-bit bitmasks to multi-word selection masks (`262,144+` blocks/pools, `>= 1,048,576` tokens) while keeping single-word fast paths when `blocks <= 65,536`.
  - `qsa_block_keys` reads the resident `BF16` index bank directly in a single pass (matching MLX's TF32 NAX / Steel FP32 dot products at `0 ULP`) and emits one ordered `uint32` rank key per block across `W = 1..4` (`1` or `2` rows/lane), eliminating `1.34` to `6.44 GiB` of `FP32` index mirrors and 4-head score sheets. Above `32,768` blocks, `qsa_block_keys` and `flash_batch_qsa` switch to a two-stage `8,192`-block tiled `TG = 512` selection and merge at `0 ULP` up to `2M` tokens (`524,288` blocks).
  - Long-context QSA prefill sizes `FP32` score sheets up to `1024M` entries (`4 GiB`) on `>= 128 GiB` hosts (`0` intra-layer synchronous flushes) and provides standalone inline Metal scoring, top-512 selection, NAX sparse attention on NAX GPUs, and `simdgroup_matrix<float, 8, 8>` sparse attention on non-NAX GPUs without external `.metallib` dependencies. On NAX GPUs with TF32 enabled, prefill scoring uses a relaxed-precision NAX matmul kernel matching stock `FP32` `mx::matmul` and decode scoring at `0 ULP` (falling back to the `simdgroup_matrix` scoring kernel on non-NAX GPUs or when `MLX_ENABLE_TF32=0`). Above `32,768` visible blocks (`>= 3` tiles), `prefill_tiled_picks` seeds each row's exact 512th-best threshold from tile `0` (sink) and the tail tile (recency), scans middle tiles in a single pass writing only strictly winning candidates into a bounded compact buffer, and falls back on-GPU per overflowing row using one reused band-sized scratch tile (`0 ULP` parity across all distributions, controlled by `VESPERFORGE_QSA_PREFILL_THRESHOLD=0`). First-use qualification (`tiled_prefill_qualified`) verifies `FP32` score sheets bit for bit against stock `mx::matmul` and falls back completely to stock scoring if the check fails.
- **Bounded KV allocation**: `kv_capacity(end, limit)` grows by powers of two up to `65,536` rows and then in fixed `65,536`-row pages capped at `limit`, jumping directly to `limit` once `limit <= 2 * end` so short prompts on million-token sessions avoid eager full-context allocation while long fills avoid redundant copies.
- **Slice ownership**: Short tails (`conv_tail`, unfinished index blocks) are materialized into owning buffers before evaluation fences so views never pin transient multi-megabyte prefill buffers.

## 3. Ragged Cohort Prefill and Multi-Stream Batched MTP Decode

### Ragged Cohort Prefill (`vf_text_cohort_prefill_p`)
- **Sorted NAX MoE (`seg_nax`)**: Both `GLM-5.3-Flash` (`BM=64/96/128`, `4/5/6/8-bit` affine with group sizes `32/64/128` across prefill and decode routed and shared experts) and `Qwen4-35B-A3B` / `Qwen3.8-Flash-Next` (`BM=64/96/128` selected by average expert density, `4/5/6/8-bit` affine including block Hadamard rotated routed experts) build a single counting-sort expert tile schedule per layer and reuse it across `gate_up` and `down_proj`. A rotated `GLM-5.3-Flash` bank feeds its rotated input to the kernels. With a rotated `down_proj` it runs the `gate_up` kernel, rotates the activations and runs the stock `down_proj`. Its fused decode kernels bind the rotations in their plan and never fuse the shared expert, which reads the unrotated input.
- **Fused HC and Routers**: Multi-stream hyper-connections fold pre/post mixing across adjacent sites in register-resident chains. MoE routers fuse `logits + top-k + normalization` and counting-sort dispatch maps. On NAX GPUs, prefill hyper-connection up-mix fuses 4-bit, 5-bit, 6-bit, and 8-bit group-32, group-64, and group-128 affine projections where `rank % group_size == 0` with sigmoid gating and four-stream averaging at `0 ULP` (`VESPERFORGE_FLASH_HC_UP_MIX=0` selects the stock path). Narrow one-to-four output row projections on GPU support group-32 and group-64 4-bit and 8-bit affine weights at `0 ULP` (`VESPERFORGE_NARROW_ROW_QMV=0` selects the stock gathered projection).
- **Fused Qwen3.5 full-attention Q/K norm, RoPE, and residual RMSNorm**: Full-attention layers in `native/qwen35.hpp` fuse Q and K RMSNorm, inline position-based partial RoPE (both standard and YaRN modes), and head-major output transpose inside a single `vf_qwen35_qk_norm_rope` dispatch at `0 ULP` across prefill, decode, pair, and batched paths (`VESPERFORGE_QWEN35_FUSED_QK_ROPE=0` selects the stock path). Transformer blocks also fuse post-attention BF16 residual addition and RMSNorm inside `vf_qwen35_residual_rms_norm_bf16` at `0 ULP` for widths up to `8,192`, with a first-use real-`bfloat16` wide-row reduction-order probe above `4,096` (`VESPERFORGE_QWEN35_FUSED_RESIDUAL_NORM=0` selects the stock path).

### Concurrent Decode and `2W`-Row Batched MTP
- **Cross-lane weight sharing (`row_exact_qmv`)**: Ready lanes (`W = 1..4`) evaluate dense, shared-expert, GDN/KDA, QSA/MLA, and readout projections in one weight pass while preserving per-row reduction order (`0 ULP` vs single-lane decode), with register-tiled BF16 kernels for 4-, 6-, and 8-bit projections at 4, 6, 8, 12, and 16 rows.
- **Affine NAX projections and decode SDPA**: `C_VERIFY_NAX_QMV` selects split-K BF16 decode projections on NAX GPUs.
  `AUTO_CERTIFIED` enables it under `--precision auto` for two to four greedy lanes on Qwen3.8-27B or Qwen4-35B-A3B
  at every context length. Sampled or constrained lanes, Qwen4-35B-A3B at `W = 1`, GPUs without NAX and
  `--precision exact` use `Plan::EXACT` for these models. `VESPERFORGE_CANDIDATE_PLAN=C_VERIFY_NAX_QMV` selects the
  projections for one through eight rows for Qwen3.8-27B, Qwen4-35B-A3B and Flash-Next. Flash-Next uses the projections
  only as an explicit candidate. The kernel accumulates integer-code products and applies scales and biases in FP32 after
  each quantization group. FP32 rounding in the group affine terms follows the magnitude of the group products,
  so cancellation can amplify the error relative to the FP64 reference. If a split accumulates a non-finite
  result, it recomputes that split with per-element dequantization. If the final sum of the split results is
  non-finite, it rescales the partials to avoid overflow before cancellation. First use checks that affine scales
  and biases are finite for 4-, 5-, 6-, and 8-bit weights with groups of 64 or 128. Groups of 32 run the same
  kernel only under the explicit `C_VERIFY_NAX_QMV_G32` candidate, which validates and prewarms them separately.
  It prewarms the eligible formats. Decode uses the same projection for plain and speculative rows and keeps the existing projection
  when a tensor is ineligible. In the batch CLI, `--sentinel active` can rewind a lossy request to its prefill
  frontier and replay it with the exact plan, including after a cohort shrinks to one lane. The server and the
  single-prompt CLI replay a non-finite lossy step with the exact plan. For plain decode they roll the lane back to
  its step savepoint through `SessionTransaction` without a copy. MTP verification restores the input frontier before
  returning a failed step. Batch summaries report projection calls by row count in `nax_verify_qmv_calls_by_width`.
  `AUTO_CERTIFIED` also enables `C_VERIFY_NAX_SDPA` under `--precision auto` for one to four greedy lanes on
  Qwen3.8-27B at every context length on NAX GPUs (combined with `C_VERIFY_NAX_QMV` for two to four lanes). It selects
  Metal 4 NAX 4-SG Split-D BF16 decode SDPA across one-row and two-row greedy decode and MTP lanes on NAX GPUs, and
  batch summaries report its launches by total row count in `nax_verify_sdpa_calls_by_width`. With
  `--draft-model`, `AUTO_CERTIFIED` also selects this attention for one to four greedy Qwen3.8-27B
  lanes on NAX GPUs. An eligible single greedy lane also uses `C_VERIFY_NAX_QMV` for eight-row
  verification with a Q4 draft that supplies eight rows and supported affine target projections.
  Shorter verification blocks keep SDPA. Single-row fallback uses the exact plan when both
  bits are set and keeps NAX attention under the SDPA-only plan. Draft proposals stay exact.
  A non-finite readout restores the affected verification step to its previous frontier and replays
  it with the exact plan. Single-prompt JSON with `--draft-model` reports the same launch counts.
  Explicit `0x100000` selects projections and `0x300000` selects both projections and SDPA under
  the same single-lane eligibility rules.
- **Flash external DFlash2**: A noncausal Flash-Next draft reads the FP32 mean of the four HC
  streams after each configured layer and stores the feature in BF16. A causal Qwen4-35B-A3B
  draft reads the learned attention mix at the next layer. If a draft declares
  `dflash_config.target_hidden_reduction`, it must match the target capture.
- **Batched Multi-Token Prediction (`W = 1..4`)**: Checkpoints with native `mtp.*` / NextN heads draft `W` candidate tokens and verify `2W` rows in a single trunk pass:
  - The CLI can attach one standalone Flash-Next or Qwen4 MoE GGUF head with `--mtp-file PATH`. The main GGUF supplies the trunk depth, tokenizer and model configuration. The loader checks the head's layer number, required weights and geometry before planning placement and repacking the combined weights. It checks the shape of any shared embedding, output or output norm copies and loads the shared weights from the main GGUF. The converted weight cache and disk snapshots bind the external head's path and file digest.
  - `flash_batch_qsa` batches both 1-row (`W` rows) and 2-row verify-pair (`2W` rows) sparse block selection (`pair_tokens`), strided indexed attention (`grid.z = heads * rows`, reading packed selector rows in place without padding or slicing), and fused BF16 sigmoid output gating (`vf_flash_batch_qsa_gate`, controlled by `VESPERFORGE_FLASH_BATCH_QSA_GATE=0`).
  - `GLM-5.3-Flash` `W=1` MTP fuses 2-row `hc_decode_v2`, 2-row `kda_decode_v2`, and batched `absorb_key` / `absorb_value` inside `trunk_pair`. `W=2..4` uses `1R+1W` deferred rank-1 KDA `step_pairs`.
  - `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` `W=1` MTP extends the draft pair with copy rows (`flash_mtp::CopyHistory`): when the last five committed inputs, the current input and the head's draft repeat an earlier span of the session (prompt, restored snapshot prefix and committed tokens, 262,144-token window, 6-gram index whose slots chain up to eight earlier spans), the step verifies the tokens that followed it as well, in `4`, `6` or `8` rows. The width starts at `4`, grows after a step keeps every row and drops back to `4` after a rejection. Every row runs the exact one-token route, so the output does not change. `VESPERFORGE_COPY_DRAFT=0` verifies only the pair.
  - On affine `lm_head` projections with 248,320 vocabulary rows across `W=1..4` exact-lane and `C_VERIFY_NAX_QMV` plans, the shared MTP draft head reads row views of a prefix and the final 320 rows (`Qwen3.8-27B` uses a 384-row aligned tail `[247936, 248320)`). The two prefixes contain 98,304 or 148,480 rows. Each session starts from the last 64 ordinary prompt tokens, widens immediately on a committed token outside the current tier and narrows after 24 consecutive ordinary target tokens fit the smaller tier. The verifier still reads the full vocabulary. `VESPERFORGE_MTP_FULL_VOCAB=1` selects the stock draft readout for comparison.
  - Rejected drafts roll back in $O(1)$ via `SessionTransaction` without copying KV caches, and `gdn_multi_step` records compact per-step `(gt, k, delta)` replay vectors (`rs_replay`, `0 ULP`) instead of writing full `FP32` intermediate recurrent state checkpoints on every speculative step.
- **Release of ended lanes (`Retired`)**: The session of a lane that ends while `Qwen4-35B-A3B` or `Qwen3.8-Flash-Next` lanes decode waits on the device thread. The engine frees it before any admission, prefill step, snapshot capture or image step, before a decode step that can grow a cache, under memory pressure or below the stream low watermark, and once no lane decodes. The other families free it before the next decode step. Batch summaries report retired session counts and release milliseconds by reason.

## 4. Transactional State, Precision Plans, and Memory Residency

- **Paged QSA snapshot restore**: Flash-Next and Qwen4 load the anchor and index banks from disk, then fetch verified 64 KiB trunk K/V cells on demand. Each QSA layer starts with a small physical page pool and grows it as attention and appended rows require. Savepoints keep logical cache lengths and drop appended pages on rollback.
- **`SessionTransaction`**: Maintains turn and step savepoints over logical cache lengths, `conv_tail` arrays, and `FP32` recurrent states. DeepSeek turn savepoints retain copy-on-write SWA pages to cover arbitrarily long turns. A one-row decode can open a standalone step savepoint and use SWA ring slack to roll back while keeping the pages available for donation. In-place mutations check `array::is_donatable()` first so retained snapshots remain bitwise immutable.
- **`Plan(u32)` and `VfHealth` Sentinel**: Every lossy approximation is an explicit bit in `Plan(u32)`. `Plan::for_prefill` strips decode-only bits and `Plan::for_decode` strips prefill-only bits. `VfHealth` computes `top1_logit`, `margin`, `lse`, `finite`, and lowest-index `argmax` on GPU in one 32-threadgroup two-stage reduction. Only plans passing both offline `lossy_gate.py` and paired real-session `session_bench_eval.py` non-inferiority gates, or named FP32 reference tolerance exceptions in `AGENTS.md` with an all-green structural rollback and width receipt, speculative verification evidence where applicable, and a paired session benchmark without accuracy loss, enter `AUTO_CERTIFIED`. Neither route relaxes the `lossy_gate.py` thresholds.
- **Unified Memory Residency**:
  - On SafeTensors checkpoints, `Qwen4-35B-A3B` (`11.9 GiB` PLE), `Qwen3.8-Flash-Next` (`29.0 GiB` PLE), multi-layer Engram tables, and `GLM-5.3-Flash` `embed_tokens` (`~0.75 GiB`) stay 100% memory-resident (`0%` overhead) while live macOS `reclaimable_bytes`, XNU `vm_pressure`, and Metal GPU working-set headroom allow. When memory tightens at load time or mid-run, Vesperforge switches or hot-evicts resident tables in place without dropping active sessions into `F_NOCACHE` async lookahead + coalesced `pread` + bounded Clock hot-row cache disk streaming (`0 ULP`, controlled by `VESPERFORGE_ENGRAM_STREAM=auto|always|never` and `VESPERFORGE_STREAM_CACHE_MIB`, with a host-scaled PLE default of `256 MiB` or `1024 MiB` and a `64 MiB` GLM default). A SafeTensors PLE layer streams when all its shards share one MLX affine layout (2, 3, 4, 5, 6 or 8 bits, groups of 32, 64 or 128 that divide the head width) and one scale dtype, BF16 or FP16. Streamed FP16 scales and biases round to BF16 exactly as the resident load does. GGUF PLE tables in BF16, F16, IQ4_NL and the supported 32-weight affine encodings use the same streaming policy and read the original GGUF rows. The CLI reports placement and cache counters in `ple_stream`. On GPU inputs of at least 1 row for `H = 2048` and `H = 2560`, two fused Metal kernels (`vf_ple_prefill_gate_norm` and `vf_ple_prefill_conv_silu_add`) collapse the grouped RMS norms, dot-product gating, causal dilated depthwise convolution, SiLU, history tail shift and residual add at `0 ULP` with first-use qualification and strict 8-byte alignment and lazy-view checks (`VESPERFORGE_PLE_PREFILL_FUSE=0` disables these two fused kernels).
  - Every streamed read checks the open files against the identity the model loaded, once per file and batch: before the read, before cold rows enter the cache and when a finished prefetch is used. An atomic replacement keeps the old open file valid when its bytes still hash to the digest that the source fingerprint read, because an unlink hides the ctime of an earlier write. The check reads the file once, on that first unlink. Any other metadata change latches a failure for the whole model, drops the hot rows and stops reads in flight from filling the cache. Resident tables stay in use when their file changed, and only the switch to streaming fails.
  - Large indexed checkpoints use the family Metal wired budget ladder when it fits the live host. A smaller pool can cover the resident trunk after streaming, with room reserved for the OS. The CLI accepts `--wired-gib` and sizes converted SafeTensors weights with the selected conversion target. Automatic wired admission fails if a host sample shows that no pool can cover the resident trunk after waiting. The loader checks resident weights against the MLX allocation limit. It checks hot-row caches against host memory when loading a streamed table or switching a resident table to streaming.

Ling-3.2 text checkpoints stream native block-FP8 experts into one 3D bank
per projection and layer. Packed affine G64 expert banks can load directly.
Single-launch Metal KDA kernels fuse prework, register-resident `1R+1W` FP32
recurrence, and output gating, while exact block-FP8 and dense decode
projections share one weight pass across up to 16 rows at 0-ULP parity and
512-expert MoE uses GPU-bucketed SIMD/NAX tiles (`0-ULP` for `M = 1..8`). MLA grows a paged
latent cache on demand and pairs double-buffered paged Flash-MLA prefill
(`<= 256 MiB` transient) with 2-pass fused paged decode (`0-ULP` across widths
`1..8` and `W = 1..4`). Prefill uses `4,096`-token chunks on `>= 128 GiB`
hosts (`1,024` below `128 GiB`). Multi-lane cohorts normally advance up to
`1,024` tokens per lane. Eligible offline Air batches use two calls with two
lanes of `2,048` tokens each, keeping the same `4,096` rows per call
(see [Text scheduler](runtime.md#text-scheduler)).
The exact plan shares projections across up to four decode
lanes. NextN drafts and verifies two rows per lane across widths 1 to 4 (up to
eight total rows in one exact trunk pass) and maintains its prefix across
ordinary decode steps. A single NextN lane extends the pair with the same
anchored copy rows as Flash-Next (`flash_mtp::CopyHistory`, `4`, `6` or `8`
rows from the session's committed inputs). A snapshot restore rebuilds the
history from its tokens, a rollback restarts it, and `VESPERFORGE_COPY_DRAFT=0`
verifies only the pair. When the trunk ends in MLA, paged Flash-MLA prefill
runs only the final query tile of each chunk for lanes without NextN when full
logits are not requested. It keeps every latent KV row and preserves the
projection and MoE batch shapes. Each chunk retains its last hidden row for
snapshots, including chunks that skip readout. NextN lanes keep all query
rows because their prefix cache consumes the full sequence of hidden rows.
`VESPERFORGE_BAILING_PRUNE_FINAL_MLA=0` runs all query tiles for comparison.
Fused Metal kernels handle residual RMSNorm, asymmetric ClipSwiGLU, interleaved
YaRN RoPE (including zero-copy strided reads on non-contiguous slices), paged
Flash-MLA output scaling, and the MoE routed-plus-shared epilogue at 0-ULP
parity with the reference path.
`VESPERFORGE_BAILING_FUSED_OPS=0` runs the unfused reference path for comparison.
Streaming disk prompt snapshots cover KDA recurrent state,
paged latent MLA blocks and NextN prefix caches in both BF16 and Q8 modes. Disk
prompt snapshots are also supported on Inkling-2-Mini and remain unavailable only
for ERNIE 5.5 Flash Preview.

ERNIE 5.5 Flash Preview uses four mHC residual streams across 43 layers.
Layer 0 uses a dense SiTU-GLU MLP. The remaining layers use latent MoE with
one resident 3D MXFP4 bank per projection and layer. The checkpoint loader
reads packed words and E8M0 scales into the final MLX buffers. HCA layers keep
a sliding window, an unfinished compressor block, and paged compressed rows.
Layers 7, 14, 21, 28, 35, and 42 use paged MLA latent and Lightning Indexer
caches. The output head contracts the four streams before RMSNorm, vocabulary
projection, and MultiMax. Ragged prefill and decode share the trunk across
up to four independent sessions. Prefill evaluates at chunk boundaries with
up to 1,024 total rows. In-memory savepoints include the optional target
captures used by speculation. Disk prompt snapshots are unavailable for this family. The 3-stage DSpark drafter loads by default and
can be disabled with `--no-mtp` or `VESPERFORGE_MTP=0`. The ERNIE prefill
precision plan also enables matrix routing in the drafter. The target
verifies every proposed token with the exact decode path. While the head is
loaded, a greedy unconstrained lane verifies tokens copied from its committed
history in place of the DSpark proposal, by the match rules of the Inkling-2-Mini
copy path below. One lane copies up to seven tokens, two lanes three each, and
three or four lanes one each. These limits keep a cohort within eight rows,
while the exact block-FP8, grouped output, and dense decode projection kernels
share one weight pass across up to 16 rows at 0-ULP parity. They
do not depend on the position, because the cost of a single-lane step rises evenly
with its rows at every context length. Two to four lanes share one verify pass, and a lane without a copy
decodes one row in it. `VESPERFORGE_COPY_DRAFT=0` turns copying off. Five fused Metal
kernels accelerate coalesced VHA postmix with optional inverse RoPE,
eight-row tiled mHC prefill mixing, HCA query RMSNorm with forward RoPE,
attention output gate sigmoid multiplication, and MoE routed-plus-shared
post-combine at 0-ULP parity with the unfused path.
`VESPERFORGE_ERNIE55_FUSED_OPS=0` disables all five fused kernels for comparison.
Widened `BK=32` Lightning Indexer scoring (`score_pages_simd_bk32`) and
`vec<bfloat, 4>` tile-loaded HCA Split-K, HCA SWA merge, and MLA sparse Split-K
decode attention kernels run by default on aligned GPU buffers at 0-ULP parity
with the stock decode kernels. `VESPERFORGE_ERNIE55_VEC_DECODE=0` disables
those vectorized decode kernels and falls back to the stock kernels for
comparison. Multi-tile MLA-DSA prefill index selection pipelines tile
evaluation with a one-tile lag on GPU to bound peak uint32 score memory at
0-ULP parity with unpipelined tile scheduling.
`VESPERFORGE_ERNIE55_INDEXER_PIPE=0` disables one-tile lag pipelining for
comparison. Chunked HCA and MLA Split-K attention tile loops pipeline tile
submission with one-lag double-buffered `async_eval` backpressure on GPU to
bound transient Split-K accumulator peak memory at 0-ULP parity.
`VESPERFORGE_ERNIE55_SPLITK_PIPE=0` disables that one-lag pipeline for
comparison.

DeepSeek-V4.1-Flash batches decode across up to 32 lanes. Prefill cohorts
take up to four lanes and size their chunks by the lanes in the step:
4,096-token chunks for one lane, 2,048-token chunks for two, and 1,024-token
chunks for three or four (up to 4,096 rows per step). The configured
concurrency sets the snapshot grid with the same widths. Wider chunks still
stop at the snapshot point and at the early anchors of a lane that keeps snapshots.
When a 40-layer, 384-expert DeepSeek-V4.1 checkpoint with `bos_token_id == 0`
matches the known `ffn.gate.bias` BF16 SHA-256 fingerprint, `--precision auto`
and `--precision fast` guard non-BOS text tokens against the 22 known BOS sink
experts across 19 layers via a precomputed `-1e4` bias penalty, while
`--precision exact` preserves the unmodified checkpoint routing graph at `0 ULP`
and uses a separate snapshot identity.
`VESPERFORGE_DSV41_PREFILL_CHUNK_ROWS=1024|2048|4096` overrides that chunk size
and allows up to 16,384 rows per cohort. The device budget counts
each decode lane's KV state and at most four lanes of deferred Cone state.
If another cohort needs that space, prefill replays earlier deferred chunks
to release their midpoint buffers. A lane with at most 2,048 prompt tokens
left never forces that replay. When four lanes already hold deferred chunks,
its step runs the full trunk and defers nothing. The MLX buffer cache limit drops from
`1.5 GiB` during prefill to `1.0 GiB` during decode.
The prefill trunk submits each layer to the GPU without waiting for it.
The native prefill call accepts a `PrefillPause`, which can stop the trunk after
any layer, let other sessions run and resume at `0 ULP`. A paused chunk holds
its hidden states: `160 MiB` for 4,096 rows at a hidden size of 5,120. The
scheduler can hold one short and one long step, so two such chunks can wait at
once. A resumed chunk needs the same sessions, tokens, plan and BOS sink guards,
and it prefetches only the Engram tables that its next layers still read. The
deferred decoder replay cannot stop. `docs/runtime.md` describes when the
scheduler stops a step.
The wide single-lane interface and CLI start with a four-token copy draft
limit. Accepting the full limit advances it to eight and then fifteen drafts.
A partial hit that accepts at least four drafts keeps the accepted count.
A shorter hit or a miss resets it to four. Verification includes the current
input and fits within sixteen rows, the context, the output budget and SWA
ring slack. The `TextEngine` service path uses up to eight rows, including at
most seven drafts. `VESPERFORGE_DSV41_COPY_DRAFT_K` selects a fixed single-lane
draft limit from zero (copy disabled) to four.

Unconstrained single-lane CLI sampling uses the ordinary target sampler on each
verified row with the same seed and absolute position as single-token decode.
A copy draft is deterministic, so its acceptance probability is its target
probability. If the target draws another token, that draw has the conditional
residual distribution and the verifier discards the remaining draft inputs.
This preserves the seeded token sequence with temperature, top-k and top-p.
Neural DSpark drafting remains greedy. When DSpark can draft on one lane, an
unanchored copy needs a 12-token match to take its place, and such a match
raises the adaptive limit to at least eight drafts. Four consecutive
first-draft rejections across these copy attempts suspend unanchored copy for
eight steps. Neural drafting starts with a five-token budget. After each
verified neural proposal, one quarter of the acceptance estimate comes from
that proposal's accepted share. The budget drops to three drafts below 30%
and to two below 15%. It grows as acceptance recovers.
`VESPERFORGE_DSV41_DSPARK_K=0..5` fixes the budget for comparison. The
confidence cutoff keeps at least the first valid neural draft.
Each draft position also tracks its pass rate and its mean confidence over
the proposals that the verifier reached at that position. Their ratio scales
the confidence of the next draft at that position. When every verified draft
passes, each trimmed position moves its pass rate a quarter of the way back
to its mean confidence, so a trimmed tail grows back without verification. Before verification, the
lane keeps the neural prefix that gives the most expected emitted tokens per
verify cost, where each draft row costs 0.04 of a one-row step. A real draft
row costs from under a tenth to about two fifths of a one-row step across GPUs
and weight formats. The trim prices it at the low end of that range, so it
cuts only drafts with a very low calibrated pass chance. A trimmed position
decays back toward its mean confidence and is verified again once later
drafts are confident enough. The trim keeps at least one draft and leaves the block whole when copy extends
it or when `VESPERFORGE_DSV41_DSPARK_K` is set. Verification is `0 ULP` at
every width, so trimming changes only the row count.
Copy can splice history into the neural block up to the 16-row single-lane
verify ceiling (15 drafts). Candidate history positions of the current input
come from the committed suffix and from the current input with the leading
drafts, up to eight per index slot. Each candidate repeats some leading drafts
and some committed inputs before the current input. It qualifies when it
repeats the whole block over at least six tokens, at least two drafts over at
least seven tokens, or at least four drafts. The longest repeated span wins.
The lane keeps the repeated drafts and replaces the rest with the tokens that
followed in history. Accepting a full copy splice widens the adaptive copy
window to that draft count. `VESPERFORGE_DSV41_COPY_EXT_MAX=0` selects the stock
control capped at `min(draft_limit, dspark_limit)` with the stock copy window
reset. Its single-lane copy lookups read only the newest index entry, and it
keeps the adaptive limit for a 12-token match. `1..15` sets an explicit total
draft ceiling.

Greedy decode with two to 32 lanes verifies copy or neural DSpark drafts in
one trunk pass. It can verify up to 128 rows total, including one current
token per lane, at 0 ULP against single-row target decode in `exact` and
`auto`. Exact Trellis cohorts of two to four lanes share up to 16 verify rows.
Each lane first checks a six-token suffix against its history. The scheduler
gives matched lanes one draft each in rotating order before lending unused
rows to longer proposals. Each lane can use rows left after the other anchors within its
output budget, context, SWA slack and the KV slab capacity of the next plain
decode. A lane can grow its copy window after a hit. When neural drafting
finds a prefix in history, the lane can continue it with copy tokens.
Sparse attention on
compression layers packs up to 16 rows and 26 distinct KV buffers per QK
first-pass dispatch, and fuses up to 8 QK chunks per wide PV second-pass
dispatch. QK pads the final 64-slot block with negative infinity scores and
negative zero values. For 64 heads of 512 channels and at least four rows,
each of four independent SIMD groups reads V directly for four heads and
128 channels. Each group keeps the single-row kernel's 64-slot softmax
updates, ordered FP32 denominator and BF16 weights. The remaining operators
see the full set of rows. The verifier commits or rolls back
the target and DSpark state as a cohort. A miss across the whole
cohort uses plain batched decode. Set `VESPERFORGE_DSV41_COPY_BATCH=0` for that
path on every tick or set `VESPERFORGE_DSV41_COPY_BATCH_NGRAM` to check a
prefix of 3 to 16 tokens. Affine copy batches use their fixed per-lane draft
caps by default. An explicit decode candidate such as
`Plan::C_DS41_VERIFY_NAX` keeps the narrow copy policy.
The `auto` plan can combine those chunks in a shared-weight prefill cohort.
For sorted routed prefill with at least 64 rows per lane, qualified NAX
kernels use counting route sort (`glm_prefill_moe::route_maps_weighted`) and
accept 2- and 3-bit affine gate/up banks and 2-, 3-, 4- and 8-bit affine down
banks with group size 64. Gate and up read the original token rows and write
one weighted BF16 activation, with a Hadamard transform for a rotated down
bank. Gate/up and down use double-buffered 32-row tiles (`BM=32, BK=64`) below
16 routes per expert on average, single-buffered pipelined 64-row tiles
(`SCHED=2, BM=64, BK=128`, skipping inactive simdgroups) from 16 to 32 routes
per expert, and single-buffered pipelined 64-row tiles (`SCHED=3, BM=64,
BK=128`) above 32 routes per expert. Down reuses the active tile list up to 64
routes per expert on average and falls back to stock `gather_qmm` above that
density. Below four routes per expert on average, prefill keeps MLX's original
matvec reduction. The final sum reads the sorted down rows in token order
without copying them. Load prewarms all three plans (`BM=32`, `SCHED=2 BM=64`,
and `SCHED=3 BM=64`) and checks the gate/up, down, indexed sum and counting
route sort kernels bit for bit against the stock sorted graph. Set
`VESPERFORGE_DSV41_PREFILL_SEG=0` to select that stock graph.
`exact` runs the chunks of each lane individually. For requests without an external
draft, `auto` and `fast` use `Plan::C_DS41_PREFILL` by default. Compatible sparse
attention uses Metal 4 NAX for prefill chunks of at least 16 rows on NAX GPUs.
Shorter chunks and `--precision exact` use exact kernels. Deferred Cone chunks replay
with the prefill route that created them. Decode and DSpark keep their exact
attention paths under these defaults. Trellis dense projections and routed MoE banks
use the same pairwise per-segment reduction order on scalar and NAX kernels by default
with no candidate flag, across all legal input rotations (`128` to `8,192`) without a
threadgroup floor. On NAX GPUs, dense Trellis runs `half x uchar -> float` tensor-unit
row kernels (`nax_rows`) up to 16 rows when alignment and threadgroup SRAM bounds pass
(`nax_rows_supported`) and `dense_prefill_nax` above 16 rows when tile-aligned
(`N % 128 == 0`, `K % 64 == 0`), falling back to scalar kernels otherwise. On NAX GPUs,
routed MoE runs NAX `decode_union` for narrow batches and `trellis_moe_prefill_nax`
for prefill above 32 rows (or from 5 rows on small expert banks where
`rows * topk >= 4 * experts`). Above 256 routes each expert takes 64-row tiles while
more than 32 rows remain and one 32-row tile for the rest. At `<= 256` routes every
expert takes 32-row tiles. For at most 16 rows, with or without the compact route table,
`decode_union` can split K in whole rotation segments so each expert spans about 128
threadgroups (`PARTS > 1`). Only then a separate finish kernel adds the segment partials
in segment order before the output transform, which keeps the reduction order. When a
layer pairs a tile-aligned Trellis routed bank with ungrouped `T6` shared experts
(`N % 128 == 0`) at `topk <= 16` and up to 16 rows on NAX GPUs, with up rotations in
`{128, 256, 512, 1024}` (matching on `w1` and `w3`) and down rotations in
`{128, 256, 512}`, `TrellisFoldedMoEPrimitive`
folds the three shared projections, the routed projections, the routed and shared sum,
and optional four-stream `hc_post` into one five-wave Metal pipeline at `0 ULP`. Waves 2
and 4 overlap concurrent multi-part routed (`decode_union_parts`, four gate and up parts
and three down parts on the `5120` by `2304` DeepSeek-V4.1 geometry) and shared
projections on GPUs above 32 cores and up to eight rows on smaller GPUs, while nine to
sixteen rows on smaller GPUs use single-part unified projections. Set
`VESPERFORGE_DSV41_FOLD_MOE=0` to select the separate routed and shared decode path. GPUs without NAX run scalar `dense_decode` /
`dense_prefill_exact` and `trellis_moe_decode` / `trellis_moe_prefill_exact` with
bit-identical reduction order.
The explicit
`Plan::C_DS41_VERIFY_NAX` candidate (`VESPERFORGE_CANDIDATE_PLAN=C_DS41_VERIFY_NAX`, never
enabled by default `--precision auto` without an explicit candidate override, and never
enabled by `--precision exact`) uses MLX's narrow NAX projection on NAX GPUs for compatible
group-64 affine weights (`wq_a`, `wq_b`, `wkv`, `wo_b` and `shared_experts`) at four to
fifteen Q4 rows or six to fifteen Q8 rows on the measured projection shapes in greedy decode,
copy and DSpark verification. Unqualified narrow projections and sparse attention below 16
target rows keep their exact paths. At 16 or more target rows the candidate enables Metal 4
NAX single-pass sparse attention (`H = 64, D = 512`), the wider set of matrix projections
(`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`, `shared_experts` and admitted `WOA8` layers) and
segmented NAX routed MoE (`gate_up`, optional down rotation, `seg_down` and `indexed_sum`
for eligible 2- and 3-bit group-64 banks).
Set `VESPERFORGE_CANDIDATE_PLAN=C_DS41_SPARSE_DECODE_NAX` to use only the
single-pass attention kernel on supported NAX GPUs from one target row, including
single-token decode, decode cohorts and copy or DSpark target verification. This
candidate leaves projection, routed MoE and readout dispatch to their existing
plans. Installing it prewarms sparse attention variants for cohorts of up to six
lanes. Default `auto`, default `fast` and `--precision exact` keep their
existing routes.
The decode kernel prewarm uses synthetic ranks and a few packed candidate blocks
to compile the long-context cohort selectors and compact candidate scorer on
supported NAX checkpoints. These arrays are freed before load runs one scratch
single-lane request.
It prefills 1,040 tokens on the model's chunk grid, proposes every DSpark block
size with confidence and row-exact projections where used, decodes one row and
verifies 1 to 16 rows. It also warms DSpark context injection for each accepted
row count. Load uses small synthetic Engram inputs for the prefill projection,
decode and verification only when the Engram reader is configured for FP8
tables (`deepseek_engram_bits == 0`). Load then frees the scratch session
and restores its dispatch counters. Other multi-lane cohort variants can still
compile on first use. Set
`VESPERFORGE_DSV41_DECODE_PREWARM=0` to skip both load-time prewarms.
DSpark drafting, sampled lanes and zero-copy
`SessionTransaction` rollback to `Plan::EXACT` keep their existing bit-exact paths. By default, prefill skips
expired upper decoder layers outside the trailing replay window and replays the
midpoint ring before a canonical anchor, decode or a savepoint. Each retained
chunk replays a suffix per layer based on the final position of each lane.
Replay keeps the SWA rollback slots and DSpark taps. It aligns each suffix to
64 rows, or to the original wide Indexer grid on layers that use it.
Stock projections keep their original row counts so MLX uses the same reduction
order. A layer masks any gap before its first replayed chunk. Set
`VESPERFORGE_DSV41_CONE=0` to evaluate the full trunk on every chunk for A/B
comparison. DeepSeek anchors store the SWA rings, unfinished ratio-2 rows,
Engram history and RNG state. Global attention blocks and anchors both carry a
version and checkpoint identity. The identity covers the Engram token
compression map and row hash.

On NAX, wide tiles in the full DeepSeek prefill Indexer write 16-bit score ranks
for up to 512 query rows at a time. The row count drops as the visible key range
grows, down to a 64-row tile. Each row's histogram finds the cutoff rank, then
prefix sums write selected token IDs in ascending order. Tied scores keep the
lowest token IDs. The candidate source also emits the rank of each eight-key
block's maximum score, then writes the candidate mask and ordered block IDs.
On GPU, multi-tile prefill selection submits each tile asynchronously and waits
on older tiles once more than one tile is in flight at the candidate source or
with more than 65,536 visible keys, or more than two tiles on shorter index
layers, so intermediate rank buffers recycle before later tiles allocate. Set
`VESPERFORGE_DSV41_INDEXER_PIPE=0` to keep all query tiles in one lazy graph
with tile dependencies for comparison. Other full
selectors with more than 65,536 visible keys keep the best keys in each shard
and merge them before sorting the selected positions.
Set `VESPERFORGE_DSV41_STOCK_INDEXER=1` to measure the full selector in an A/B
run, or `VESPERFORGE_DSV41_INDEXER_BLOCK_MAX=0` to measure candidate selection
with full score arrays while retaining NAX scoring.

On NAX GPUs the DeepSeek Indexer scores the FP4 key cache in one kernel. It
unpacks each 32-key tile in threadgroup memory, follows the MLX matmul
accumulation order and reduces the heads in place, so it writes no BF16 key copy
and no dots buffer. Prefill tiles of 64 rows stream four query rows per
simdgroup through the same key bank at every prefix length and reduce eight
heads at a time. They keep the original key shard boundaries
for the split-K tail. Scores and keys match the stock dequantize, matmul and
reduce graph at 0 ULP. Set `VESPERFORGE_DSV41_INDEXER_BM64=0` to measure
16-row NAX tiles, or `VESPERFORGE_DSV41_INDEXER_NAX=0` to measure the stock
graph.

On NAX GPUs, a single session verifying two to eight consecutive rows keeps
those rows in one dense scorer chunk. Each threadgroup unpacks a 32-key FP4 tile
once and scores every row against it in the single-row accumulation order.
The chunk keeps each row's own causal limit and emits the same 16-bit ranks,
including block maxima at the candidate source. Long contexts can share a tile
because these rows need only a few padding entries.

On NAX GPUs, prefill with at least 16 query rows and 65,536 visible keys lets
candidate consumers reuse the source layer's sorted blocks and gather only
those keys for each query row. The consumers keep the full selector's
accumulation order and use full scoring for tiles where the orders differ.
Set `VESPERFORGE_DSV41_INDEXER_NAX=0` or `VESPERFORGE_DSV41_STOCK_INDEXER=1`
to disable this prefill path.

Set `VESPERFORGE_DSV41_PROFILE=1` before creating sessions to print
`[dsv41-profile]` JSON to stderr at the end of prefill and generation.
Sessions that share a dispatch report together. Prefill counts evaluated
prompt rows, chunks, and deferred decoder replay rows. `cone_replay_rows` counts
the rows entering the first decoder layer after any trimming.
`cone_replay_layer_rows` sums the actual replay rows across all layers. Set
`VESPERFORGE_DSV41_FULL_CONE_REPLAY=1` to
replay retained chunks on their original grids for comparison. Generation counts target
steps, target rows, proposed drafts, and committed output from those steps.
Its expert mean counts distinct selected experts across all rows of each target
layer and averages over those layers and steps. DSpark draft work is timed
separately. The operator timings measure host elapsed time at synchronous MLX
phase boundaries, including submission and fence overhead. Use these timings
to compare runs of the same binary. The fences give asynchronous Engram reads
more time to complete, which lowers reported `engram_wait_ms`. Use the default
asynchronous route to measure end-to-end throughput.

The checkpoint manifest selects one copy of each Engram projection.
Engram tables stream directly from two SafeTensors extents per FP8 table in
sidecar or main shards, or three extents per affine main-shard table. Cohort and
single-session
prefill start each table's next chunk independently after consuming its current
rows. Reads coalesce byte ranges and share an evictable Clock cache. Local
CLI and batch loads can also keep the FP8 scale extents in an evictable host
cache when memory permits.
`VESPERFORGE_DSV41_ENGRAM_CACHE_MIB` sets its budget, which defaults to
1024 MiB (scaling down to 256 MiB only when less than 16 GiB of the Metal
recommended working set remains above resident weights). `VESPERFORGE_DSV41_WOA8=0` keeps the BF16 output
weights for comparison. Prefill normally combines inverse RoPE and FP8 quantization
in one dispatch that writes group-major output. For Trellis prefill cohorts
where every active lane has at least 16 rows, 64 heads of 512 channels and eight
output groups, NAX sparse prefill can write that layout directly. It reuses the final KV tile and preserves both BF16
rounding steps before quantization. Set `VESPERFORGE_DSV41_WOA_INPUT_FUSED=0` to use separate inverse RoPE
and quantization before the transpose. Each packed replacement must preserve the original BF16
values and the stock output probe bit for bit. When a checkpoint includes the
3-layer DSpark drafter (`mtp.0..2.*`) and the host keeps at least `16 GiB` of
working-set headroom above trunk plus drafter weights, Vesperforge injects
trailing `256`-token context KV rings during prefill and decode and adapts the
neural draft budget up to `5` on `W = 1` steps at any context length (default
cutoff `0.15` on the cumulative confidence product of the drafts so far)
after checking the `0 ms` n-gram copy cache (`0 ULP` verification, controlled by
`VESPERFORGE_DSV41_DSPARK=0`, `VESPERFORGE_DSV41_DSPARK_K`,
`VESPERFORGE_DSV41_DSPARK_CONF`, `VESPERFORGE_DSV41_COPY_EXT_MAX`, and
`VESPERFORGE_DSV41_DSPARK_BATCH_K`). For cohorts of two to four lanes,
Trellis checkpoints default to three drafts per lane when Metal reports more
than 32 GPU cores, at least `192 GiB` of physical memory and a recommended
Metal working set of at least `160 GiB`. The loader still checks live wired capacity and
reserves headroom for the trunk and draft weights. The batch cap defaults to
zero for other widths, layouts and devices. Set
`VESPERFORGE_DSV41_DSPARK_BATCH_K=0` to disable batched neural drafting or
`1..5` to set an explicit cap for two to 32 lanes within the 128-row exact
cohort verification ceiling.

Inkling-2-Mini runs 48 visits across 24 physical layers using fused
`BlockAttnRes` and rank 64 `MessageController` projections. On Metal, multi-query
`BlockAttnRes` shares block reads across up to four queries with 4-simdgroup
vectorized transpose loads and writes independent contiguous outputs directly,
`MessageController` fuses unweighted input `RMSNorm`,
concatenation, and `BF16` conversion in one pass across prefill and decode (`rows >= 1`)
and fuses post-projection gating with weighted `RMSNorm` and `BF16` conversion
in one pass (matching standalone FP32-to-BF16 `rms_norm_v2`),
decode/verify MoE (`!use_sorted`, `2 <= K <= 8`) fuses `w2_alpha` lookup, weighted
reduction, and `BF16` conversion in one pass (`VESPERFORGE_INKLING2_MOE_WSUM_DECODE=0`
selects the stock unfused reduction),
prefill `SConv` (`rows >= 64`) uses an 8-row sliding register window with
4-channel vector loads, and attention gating uses 4-channel vector ops. Set
`VESPERFORGE_INKLING2_FUSED_MIXING=0` to select the stock unfused kernels in A/B
runs. The loader maps
NVFP4 experts in layers 0 through 19 and MXFP8 experts in layers 20 through 23
directly, packs contiguous attention and controller projection banks in place
with strided SConv/QKVR/gate consumers, and crops the readout to 200,058 tokens.
Relative attention runs without RoPE across 40 sliding windows in 1,040 row
rings and eight global caches in 4,096 row pages using tiled FlashAttention
prefill (Metal 4 NAX and Metal 3 SIMD fallback, pairing two remote pages per
launch) and 1-simdgroup Split-K GQA decode/verify, including batched multi-lane
SWA and global decode.
On the default SIMT path, single-stream global decode and multi-token verify
bind up to eight pages per first-pass dispatch when `active_pages > 2` and
`page_rows % 256 == 0`, with groups split at the relative-bias boundary, and
merge their packed 256-row partials directly without concatenation. Calls with
two or fewer pages or unaligned page sizes stay on the per-page concatenation
route, and the optional NAX remote candidate dispatches ahead of SIMT when
enabled. Single-stream, verify and batched global merges fold 256-row partials
in ascending order. For 128-wide heads they prefetch eight partials at a time.
Bound merges keep that order when they carry the running state across launches. Distant
global pages skip relative logits. The exact path uses per-row projections
through 32 rows. Wider prefill uses `matmul`, sorted expert gathers, linear-time fused route reduction, final-visit double-FIR-4
light-cone pruning, and intermediate chunk unembed skipping. The optional three
layer DSpark head uses Split-K non-causal BF16 attention with a fixed
16,384-token Pre-RoPE L1 sliding-window ring, a zero-sync rank 256 Markov RNN,
and a 2-pass monotonic fused argmax readout. Batched DSpark proposes for `W=2..4` active streams together. The target
verifies the retained neural and history drafts in one exact decode cohort. From position 262,144 the exact plan
verifies at most two DSpark drafts per lane at `W=1..2` and one at `W=3..4`.

A lane first looks in its committed tokens (`flash_mtp::CopyHistory`, 3-gram
index, 262,144-token window, 4 MiB of host memory) for an earlier span that
repeats its newest tokens. A match that confirms 12 tokens replaces the DSpark
proposal of that lane with the tokens that followed the span. While the moving
share of accepted DSpark drafts is at least 0.7, a match must confirm 20 tokens,
because a short match then often displaces a better draft. Four copies in a row
whose first token fails pause copying for eight steps. A lane copies up to seven
tokens at `W=1..2`, four at `W=3` and three at `W=4`, which keeps its rows within
one eight-row attention pass and the cohort within 16 rows. From position 262,144
the limit is three at every width, because each later row costs more there. A
snapshot restore rebuilds the history from its tokens, and a rollback restarts
it. A session with image input does not copy. `VESPERFORGE_COPY_DRAFT=0` selects
DSpark alone.

Memory savepoints retain ring handles, and speculative rejection truncates KV
and rebuilds convolution state from the accepted prefix. Disk prompt snapshots
stream 256-token global KV blocks (`VFB5`) directly into target pages and store
the 40 SWA rings, 48 SConv states, DSpark MTP KV rings, target hiddens, and
prefill DSpark state in the anchor (`VFA5`), relying on outer `ContextStore`
SHA-256 verification with `0-ULP` parity across `W=1..4` and `vesperforge serve`.

## 5. Image Generation Subsystems

- **MOSS-Image (`native/moss*.cpp`, `native/moss_fp16.hpp`, `native/moss_sampler.hpp`, `src/moss*.rs`)**: Dual-stream paired CFG flow-matching denoiser defaulting (`--precision auto`) to native `BF16` block projections with an `FP32` residual trunk (`--precision exact` keeps full `TF32`/`FP32` weights, rare nonfinite replay restores pristine weights from disk, and `VESPERFORGE_MOSS_FP16_PROJ=1` / `VESPERFORGE_MOSS_FP16_SDPA=1` select the explicit opt-in prescaled `FP16` NAX projection and strided-V SDPA paths, with `VESPERFORGE_MOSS_FP16_TILE=64` overriding the `128x64` / `64x64` tile choice), host-adaptive MLX cache limits (`512 MiB` on `<= 16 GiB` hosts, `1 GiB` on `<= 32 GiB` hosts, otherwise `4 GiB` up to `4,096` latent tokens and `4 / 8 / 12 GiB` above `4,096` latent tokens) with sequential CFG above `4,096` image tokens on `<= 64 GiB` hosts, fused stride-aware `QK-RMSNorm + 3-axis RoPE` (`head_dim = 128`), standalone DiT release before `FP32` FLUX.2 VAE decoding with 1-lag pipelined GPU evaluation across residual blocks, upsamples, and `>= 512x512` `conv1` splits (`VESPERFORGE_MOSS_VAE_PIPE=0` reverts to per-block synchronous evaluation) and direct Diffusers compact VAE loading (`VAE/flux2-vae.safetensors`, `VAE/flux2-vae_small.safetensors` or `vae/diffusion_pytorch_model.safetensors`), `Qwen3.5-9B` text conditioning encoded and cleared before DiT loading (switching automatically on low-memory hosts where full-resident weights plus 1 GiB headroom exceed 88% of Metal working set or 13/16 of host RAM to `PinnedFdReader` `F_NOCACHE` row-only embedding reads and layer-by-layer release sharing each loaded layer across positive and negative prompts at `0-ULP`), `FP32` static LoRA fusion with `0-ULP` pristine restoration, `--sampler euler` (default) and `--sampler unipc` (UniPC-style second-order predictor-corrector), 4-stage 1-lag pipelined GPU evaluation inside DiT blocks to cut peak activation memory (set `VESPERFORGE_MOSS_PIPE_STAGE=0` to revert to 7-block async flushing), and cooperative block-group yielding with bounded prompt conditioning reuse (`crates/vf-serve/src/moss_cond_cache.rs`, 4 entries / 64 MiB cap) for `vesperforge serve`.
  At the stock FFN width of 8,192, the compiled GPU SiTU reads the activation and gate as
  strided BF16 views into the packed projection. It casts each view to FP32 inside the compiled
  graph and rounds the result to BF16. This avoids a separate packed FP32 buffer.
  For `int8_convrot` checkpoints, MOSS routes quantized DiT projections through `vf::image_proj`
  W8A8 NAX kernels while preserving the FP32 residual trunk and rejecting static LoRA fusion on
  non-float base weights fail-closed.
- **MiniMax-H3-Image (`native/h3_*.{hpp,cpp}`, `native/image_text_encoder.{hpp,cpp}`, `src/h3_{cond,image}.rs`)**: Staged sequential memory lifecycle in `vesperforge image` (unloading each stage and clearing the MLX cache before loading the next): (1) truncated 50-layer `Qwen3-VL-32B` bare-token text encoder via shared `image_text_encoder` skipping `layers.50..63`, `visual.*`, `lm_head` and final norm via `model.safetensors.index.json`, with 1-lag pipelined GPU evaluation across encoder layers (`VESPERFORGE_IMAGE_TEXT_PIPE=0` reverts to per-layer synchronous evaluation), (2) 50-layer single-stream `BF16` DiT with `TokenRefiner`, `Partial-96` 3D MM-RoPE, precomputed and immediately unloaded `AdaLN` projections, fused `0-ULP` dual-stream `RMSNorm + AdaLN`, gated residual, `QK-Norm + Partial-96 RoPE + BHLD` pack kernels, and compiled `SwiGLU` (`VESPERFORGE_H3_DIT_FUSED=0` selects the stock unfused path), and 6-step PDD positive-velocity Euler readout heads (`pdd_proj_out.0..5`), and (3) 24-layer `FP32` 2D ViT-VAE with 256px Round-Robin tiled decoding, 4-block 1-lag pipelined GPU evaluation across tile boundaries (`VESPERFORGE_H3_VAE_PIPE_STAGE=0` reverts to per-layer synchronous evaluation), and ImageNet denormalization.
- **Anima (`native/anima.{hpp,cpp}`, `native/image_projection.{hpp,cpp}`, `native/image_text_encoder.{hpp,cpp}`, `native/image_vae_qwen16.{hpp,cpp}`, `src/anima.rs`, `src/image_{flow,manifest}.rs`)**: Staged sequential memory lifecycle supporting Diffusers 6-directory and single-file (`net.*` / `model.diffusion_model.*`) `BF16` and Conference-4 `W8A8` `int8_convrot` checkpoints with dynamic layer inference (28-layer Base/Turbo and 40-layer 2.9B): (1) shared 28-layer `Qwen3-0.6B` text tower via `image_text_encoder` (with 1-lag pipelined GPU evaluation across encoder layers unless `VESPERFORGE_IMAGE_TEXT_PIPE=0`) + 6-layer `FP32` `AnimaTextConditioner` with dual-side 1D RoPE and zero-dependency `tokenizers 0.22` Qwen3 + T5 `tokenizer.json` encoding, (2) `CosmosTransformer3DModel` with 68-to-64 patchify slicing, asymmetric `(p_h, p_w, p_t, c)` unpatchify, compiled exact GELU, 3D NTK RoPE (`T=1` temporal identity skip), and AdaLN/residual graphs, eagerly evaluated precomputed Cross-Attention KV using native MLX softmax sinks (`VESPERFORGE_ANIMA_NO_SINK=1` toggle), dual-domain (`DiT` + `llm_adapter`) static `FP32` LoRA fusion (unrotated bypass on quantized weights), and static-shift `simple`/`linspace` Euler and ER-SDE-3 samplers, and (3) 16-channel `T=1` 2D-collapsed `AutoencoderKLQwenImage` VAE (`<= 1024px` untiled with per-stage evaluation to bound peak activations, `> 1024px` 256px tiled with `isfinite` fail-closed guard, and 1-lag pipelined GPU evaluation for `BF16` decoding across untiled residual blocks, upsamples, `>= 512x512` `conv1` splits, and tile boundaries while keeping `FP32` and CPU synchronous, with `VESPERFORGE_QWEN16_VAE_PIPE=0` reverting `BF16` to synchronous evaluation).
- **Krea 2 and Shared Conference-4 `W8A8 INT8` / `W8A8 FP8` / `MXFP4` / `NVFP4` Projection Engine (`native/image_projection.{hpp,cpp}`, `native/metal41_nax.hpp`, `native/krea2.{hpp,cpp}`, `src/krea2.rs`, `src/image_{flow,manifest}.rs`)**: Reusable `vf::image_proj` projection engine supporting dense `BF16`/`FP16`/`FP32`, `int8_convrot` (`I8` weight + `F32 [N,1]` output scale + Conference-4 $H_{256}$ metadata), scaled `F8_E4M3` DiT weights (`StorageKind::Fp8Scaled` scalar scale, `StorageKind::Fp8PerRow` `[N]`/`[N,1]` scale, and `StorageKind::Fp8Block128` `[ceil(N/128), ceil(K/128)]` `weight_scale_inv`), packed `MXFP4` DiT weights (`StorageKind::Mxfp4` `G=32` `E8M0` scales), and ComfyUI `NVFP4` DiT weights (`StorageKind::Nvfp4` `G=16` `hi_first` packed `U8` weights, cuBLAS blocked `F8_E4M3` `[roundup(N,128), roundup(K/16,4)]` `weight_scale` in `0x00..0x7E`, positive finite `F32` scalar `weight_scale_2`, and header `__metadata__["_quantization_metadata"]` or per-layer `.comfy_quant`, with `image_manifest.rs` admitting scaled `F8_E4M3`, `MXFP4`, and `NVFP4` for the DiT only while keeping text encoder and VAE FP8/FP4, `MXFP8`, `F8_E5M2`, unscaled FP8, and unknown `U8` tensors fail-closed). For `int8_convrot`, it runs fused 512-thread Radix-4 $H_{256}$ activation rotation + per-row symmetric INT8 quantization (plus fused `RMSNorm + AdaLN + H256` for modulated blocks and fused `SwiGLU + H256` / `mul_gate + H256` for un-LoRAed `attn.wo` and `mlp.down` layers with `VESPERFORGE_KREA2_FUSED_QUANT=0` to select the unfused control, `K <= 8192` single-pass register kernel and `K > 8192` two-pass cache kernel, propagating `NaN`/`Inf` fail-closed), Metal 4 NAX single-`int32`-accumulator projections across full `K <= 130,816` (`execution_simdgroups<4>` `128x64x128/256` with unpadded 8-row swizzle for `M = 4096..4608` and `64x64x128` for `M, N >= 64`, switching on `Apple11` GPUs with up to 20 cores to `64x128x128` with `swz = 0/1` and `BN = 64` fallback for `N < 128`, with `VESPERFORGE_W8A8_TILE_MODE=stock|64x128` for A/B selection, and `execution_simdgroup` `32x32x64` for `32 <= M < 64` or `32 <= N < 64`), Metal 3 SIMD fallback (`M < 32 || N < 32` or non-NAX GPUs, or `VESPERFORGE_W8A8_REF=1` to force the exact dequantized FP32 reference path for A/B comparison), shared-input QKV/GateUp activation reuse, inverse-$H_{256}$ embedding gather, and unrotated LoRA bypass. For scaled `F8_E4M3`, it dynamically quantizes activations per row (`absmax / 448.0f`, RNE) or per 128-element K block (0 KB TG-SRAM simdgroup reduction) and dispatches on `Apple11` Metal 4.1 GPUs to 0 KB TG-SRAM `tensor_inline` NAX kernels requiring 128-byte base and row-stride alignment (`K % 128 == 0`): single-accumulator `64x128x128` (`BN = 64` when `N < 128`, `swz = 0/1`) for `Fp8Scaled`/`Fp8PerRow` and dual-accumulator `64x64x128` (`swz = 0/1`, `mode::multiply`, `<= 64` accumulator VGPRs per thread) for `Fp8Block128` with `MTL::MathModeSafe` enabled, falling back on `Apple10`/non-`Apple11` GPUs and unaligned shapes to high-precision activations against dequantized FP8 weights (or `VESPERFORGE_FP8_REF=1` for quantized-activation FP32 A/B parity) while keeping LoRA on the high-precision unquantized bypass. For `MXFP4 (G=32)`, it dynamically quantizes activations per 32-element K block (0 KB TG-SRAM single-simdgroup reduction) and dispatches on `Apple11` Metal 4.1 GPUs to a 0 KB TG-SRAM `tensor_inline` dual-accumulator `64x64x32` NAX kernel (`K % 256 == 0`, 128-byte aligned base and row stride, `mode::multiply`, `MTL::MathModeSafe`), falling back on non-`Apple11` GPUs and unaligned shapes to high-precision activations with compressed `mxfp4` matmul without lossy activation quantization (or `VESPERFORGE_FP4_REF=1` for exact decoded FP32 parity) while keeping LoRA on the high-precision unquantized bypass. For `NVFP4 (G=16)`, it unswizzles cuBLAS-blocked `F8_E4M3` scales to logical `[N, K/16]` without forcing eager loads on packed weights, swaps nibbles from ComfyUI `hi_first` order to MLX `lo_first` order across both resident and streamed blocks, runs zero-copy `uint32` view `nvfp4` quantized matmul (`float16` activations promoted to `bfloat16` before unscaled matmul) followed by FP32 `weight_scale_2` scaling when `K % 32 == 0`, falls back to exact GPU decoded FP32 matmul when `K % 32 == 16` or `VESPERFORGE_FP4_REF=1`, and keeps LoRA on the high-precision unquantized bypass. `Krea 2` runs in staged sequential lifecycle across Diffusers and single-file Raw/Turbo checkpoints: (1) 12-tap `Qwen3-VL-4B` (`32Q/8KV`, `rope_theta = 5,000,000`, interleaved 3D M-RoPE `[24, 20, 20]`) via shared `image_text_encoder` (with 1-lag pipelined GPU evaluation across encoder layers unless `VESPERFORGE_IMAGE_TEXT_PIPE=0`) on compact pad-free `[34 sys | user <= 473 | 5 suffix]` tokens, (2) 28-layer single-stream DiT with hoisted `TextFusion` + `txt_in`, precomputed timestep modulations with unloaded timestep MLP, pre-materialized static modulation biases, adaptive resident layer budgeting (`krea2_resident_budget_bytes` reserves extra OS and allocator headroom on low-memory `<= 16 GiB` Metal working sets around `7.8 to 8.4 GiB` for 16 GB hosts and ramps monotonically to `88%` at `>= 21 GiB` for 32 GB+ hosts) with two-block lookahead tail-layer streaming (`VESPERFORGE_KREA2_RESIDENT_LAYERS` overrides the count), 4-stage 1-lag pipelined GPU evaluation for resident `int8_convrot` and resident dense `bfloat16` DiT blocks (paired with a fused `ZeroCenter-RMSNorm + AdaLN + BF16` Metal kernel controlled by `VESPERFORGE_KREA2_FUSED_ACTIVATIONS=0`) to cut peak activation memory and improve throughput (`VESPERFORGE_KREA2_PIPE_STAGE=0` reverts to 4-block async flushing), compiled GELU/RoPE graphs, fused `ZeroCenter-QKNorm + 3D Interleaved RoPE + BHLD` pack Metal kernel (`VESPERFORGE_KREA2_FUSED_ROPE=0` selects the stock unfused path), 4:1 GQA (`48Q/12KV`, `head_dim=128`), interleaved 3-axis RoPE `[32, 48, 48]` (`theta=1000`), 3-dialect LoRA + `*.diff_b` bias support, Raw dynamic exponential `mu` (`max_seq_len=6400`) and Turbo `mu=1.15` schedules with Euler and ER-SDE-3 samplers, and (3) shared 16-channel `AutoencoderKLQwenImage` VAE.

- **Super-Resolution (`native/upscale.{hpp,cpp}`, `src/upscale/`)**: Native `Real-ESRGAN` (`RRDBNet` and `SRVGGNetCompact`) and `Real-CUGAN` upscalers with exact halo and global SE-barrier tiling, compiled activation fusions, and 1-lag pipelined GPU evaluation across RRDB blocks, per-stage tiles and upsample head stages (`VESPERFORGE_UPSCALE_PIPE=0` reverts RRDB to synchronous evaluation).

## 6. Apple M5 Roofline Reference

| Chip | CPU / GPU Cores | Rated Bandwidth | Sustained MLX `1R+1W` | BF16 / Q4 NAX Peak | FP32 (TF32) NAX Peak | Sync Fence Penalty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Apple M5 Max | 18C / 40C | 614 GB/s | 526 GB/s | 62.9 TFLOP/s | 48.4 TFLOP/s | ~128 µs |
| Apple M5 Ultra | 30C / 64C | 1.2 TB/s | 980 GB/s | 98.8–99.5 TFLOP/s | 74.0 TFLOP/s | ~172 µs |

## 7. Production Daemon and Subsystem Specifications

Detailed contracts and wire invariants for the serving daemon and media/context pipelines live alongside this overview:

- [`text-api.md`](./text-api.md) — HTTP/SSE + WebSocket `Responses API`, `/v1/chat/completions`, native multi-dialect tool injection, byte-level streaming parser, parallel tool calls, JSON Schema bitmask constraints, and stateless Philox Gumbel-max sampling readout.
- [`context-store.md`](./context-store.md) describes the `F_NOCACHE` segment cache, including version 2 hot regions and independently verified cold cells, the write-behind ring and singleflight restore.
- [`images.md`](./images.md) — GPU-resident `ImageFrame`, Python-free native `Real-ESRGAN` / `Real-CUGAN` super-resolution with exact halo/SE-barrier tiling, multi-dialect `MOSS-Image` `.safetensors` `FP32` static LoRA fusion (`0-ULP` pristine restoration), and block-group cooperative GPU yielding.
- [`runtime.md`](./runtime.md) — Single-owner GPU `Coordinator`, priority scheduling, preemptive `response.interrupt` rollback, and SQLite WAL persistence.
- [`operations.md`](./operations.md) — `vesperforge serve` TOML configuration, unified-memory admission caps, endpoints, and deployment runbook.
- [`harness/architecture.md`](./harness/architecture.md) describes the decoupled native harness architecture, tree-native session storage, bounded declarative UI protocol, and extension microkernel.
- [`harness/design-system.md`](./harness/design-system.md) specifies the visual tokens, theme override contrast rules, slot matrix, and Web client screens.
