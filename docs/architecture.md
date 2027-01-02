# Vesperforge System Architecture and Numerical Invariants

## 1. Execution Split and FFI Boundary

Rust owns request admission, tokenization, chat templates, multimodal patch coordinates, precision plan selection, memory budgets, continuous-batch scheduling, transactional savepoints, and online sentinel checks. C++20 and Metal own numerical execution on Apple MLX and Metal 4 NAX tensor operations.

The runtime crosses the FFI boundary once per prefill cohort step, decode tick, or diffusion step group:

- Stateless point-wise projections, RMSNorm, hyper-connections (HC), and sorted MoE projections run once across all active rows in a ragged cohort (`[sum(rows_i), D]`) without padding.
- Stateful sequence operators (GDN, KDA, QSA, sparse MLA, full SDPA, and per-layer embeddings) step per request segment while preserving independent KV caches, unfinished sparse-index blocks, convolution tails, and FP32 recurrent state.
- Fused operators require stock-graph parity or a named [tolerance exception](#4-transactional-state-precision-plans-and-memory-residency).
- Every custom kernel uses `vf::metal_kernel` (`native/metal_kernel.hpp`).
  On GPUs without NAX it requests the smallest supported threadgroup bound
  for launches above 256 threads. The attribute changes register allocation
  only. Indexed QSA and GLM sparse MLA decode check large launches once and
  use stock MLX if that check fails.

## 2. Full `max_position_embeddings` Context Support (1M+ Tokens)

No artificial context ceilings (such as 200K or 256K cliffs) are hardcoded in either the scheduler or Metal kernels:

- **Prefill chunking**: Full chunks (`4,096` tokens on `Qwen4-35B-A3B`, `1,024` tokens on `GLM-5.3-Flash`, `Qwen3.8-27B` and on `Qwen3.8-Flash-Next` on smaller hosts) and 8-layer grouped evaluation remain active across the model's full `config.json` `max_position_embeddings` (`1,000,000` to `1,048,576+` tokens).
- **Sparse block selection and zero-mirror BF16 QSA scoring**:
  - Both `qsa_singleton` / `flash_batch_qsa` (4-token QSA blocks) and `glm53` (sparse MLA pools) generalize beyond single 64-bit bitmasks to multi-word selection masks (`262,144+` blocks/pools, `>= 1,048,576` tokens) while keeping single-word fast paths when `blocks <= 65,536`.
  - `qsa_block_keys` reads the resident `BF16` index bank directly in a single pass (matching MLX's TF32 NAX / Steel FP32 dot products at `0 ULP`) and emits one ordered `uint32` rank key per block across `W = 1..4` (`1` or `2` rows/lane), eliminating `1.34` to `6.44 GiB` of `FP32` index mirrors and 4-head score sheets. Above `32,768` blocks, `qsa_block_keys` and `flash_batch_qsa` switch to a two-stage `8,192`-block tiled `TG = 512` selection and merge at `0 ULP` up to `2M` tokens (`524,288` blocks).
  - Long-context QSA bounds prefill scoring by tiles. NAX with TF32 enabled
    and the SIMD-group fallback use the same rank ordering.
  - Tiled selection seeds each row's threshold from the sink and tail tiles
    and scans the middle tiles into bounded scratch. A row that overflows
    uses a reused band-sized scratch tile. First-use qualification checks
    scores against stock MLX before enabling the route.
- **Bounded KV allocation**: `kv_capacity(end, limit)` grows by powers of two up to `65,536` rows and then in fixed `65,536`-row pages capped at `limit`, jumping directly to `limit` once `limit <= 2 * end` so short prompts on million-token sessions avoid eager full-context allocation while long fills avoid redundant copies.
- **Slice ownership**: Short tails (`conv_tail`, unfinished index blocks) are materialized into owning buffers before evaluation fences so views never pin transient multi-megabyte prefill buffers.

## 3. Ragged Cohort Prefill and Multi-Stream Batched MTP Decode

### Ragged Cohort Prefill
The cohort entry point sends each segment with its own positions and state.
Whole-cohort stateless operators share weights across all rows. Stateful
operators preserve the same within-segment ordering as a standalone run.

- **Sorted MoE** uses one counting-sort expert schedule per layer for gate,
  up and down projections. The tile size follows the expert density.
  Rotated routed weights receive matching input rotations. The shared expert
  reads the unrotated input.
- **Hyper-connections and routers** fold adjacent stream mixes and fuse top-k
  normalization and dispatch-map construction. NAX can fuse affine prefill
  up-mixes when the quantization group divides the projection rank. Narrow
  one-to-four output row projections on GPU support group-32, group-64, and
  group-128 4-bit, 5-bit, 6-bit, and 8-bit affine weights at `0 ULP`.
- **Qwen full attention** fuses Q and K RMSNorm, position-based partial RoPE
  and head-major layout conversion at `0 ULP` across prefill and decode.
- **Qwen3.5 residual normalization** fuses post-attention BF16 addition and
  RMSNorm at `0 ULP` up to width 8,192.
  Above width 4,096 a first-use BF16 probe checks reduction order.

### Concurrent Decode and `2W`-Row Batched MTP
- **Cross-lane weight sharing (`row_exact_qmv`)**: Ready lanes (`W = 1..4`) evaluate dense, shared-expert, GDN/KDA, QSA/MLA, and readout projections in one weight pass while preserving per-row reduction order (`0 ULP` vs single-lane decode), with register-tiled BF16 kernels for 4-, 6-, and 8-bit projections at 4, 6, 8, 12, and 16 rows.
- The scheduler groups rows by precision plan. See [quantitative eligibility
  and parity rules](#4-transactional-state-precision-plans-and-memory-residency)
  for affine NAX projections and decode SDPA.
- **Flash external DFlash2**: A noncausal Flash-Next draft reads the FP32 mean of the four HC
  streams after each configured layer and stores the feature in BF16. A causal Qwen4-35B-A3B
  draft reads the learned attention mix at the next layer. If a draft declares
  `dflash_config.target_hidden_reduction`, it must match the target capture. On GPU, the
  five-layer DFlash2 block proposal fuses Q and K RMSNorm with precise NeoX RoPE
  and fuses FP32-compute BF16 SwiGLU at `0 ULP`.
- **Batched Multi-Token Prediction (`W = 1..4`)**: Checkpoints with native `mtp.*` / NextN heads draft `W` candidate tokens and verify `2W` rows in a single trunk pass. On GPU, Qwen3.8-27B MTP fuses embedding and hidden RMSNorm concatenation and reuses fused residual RMSNorm and SwiGLU at `0 ULP`, while Flash-Next, Qwen4-35B-A3B, and Qwen3.8-27B shortlist drafting share a two-pass GPU argmax kernel at `0 ULP`:
  - Flash-Next and Qwen4 can load a standalone GGUF MTP head. Its layer,
    required weights and geometry must match the trunk. The converted weight
    cache and disk snapshots bind the external head's path and file digest.
  - `flash_batch_qsa` shares block selection and indexed attention for both
    plain and speculative rows. GLM batches hyper-connection, KDA and MLA
    work while keeping recurrent state per lane.
  - A lone Flash-Next or Qwen4 lane may extend its draft pair with copy rows
    from committed history. It verifies all rows against the same target path.
  - The affine Qwen draft readout can limit its vocabulary using a per-session
    tier. Its verifier always reads the full vocabulary.
  - Rejected drafts roll back without copying KV caches. GDN keeps compact
    per-step replay vectors in place of full FP32 recurrent checkpoints.
- **Release of ended lanes** can defer freeing Qwen4 and Flash-Next sessions
  on the device thread during decode. The engine frees them before admission,
  prefill, snapshot capture, image work, cache growth or memory pressure.
  Other families free ended lanes before the next decode step.

## 4. Transactional State, Precision Plans, and Memory Residency

### Transactional state

`SessionTransaction` records turn and step savepoints over logical cache
lengths, convolution tails and FP32 recurrent state. Restore truncates
appended KV and index state and drops newly appended pages. A rejected
draft leaves the accepted frontier available for the next step.

DeepSeek turn savepoints retain copy-on-write sliding-window pages so
they can span a long turn. A standalone single-row decode savepoint can
use ring slack for rollback. Before mutating an array in place the runtime
checks `array::is_donatable()` to preserve retained snapshots.

### Plans and qualification

Rust selects a `Plan(u32)` for each call. `Plan::for_prefill` strips
decode-only bits and `Plan::for_decode` strips prefill-only bits.
`VfHealth` computes top logit, margin, log-sum-exp, finiteness and
lowest-index argmax on the GPU.

Fused kernels must match the stock MLX graph at `0 ULP` in the
native parity suite unless a named tolerance exception applies. A lossy
plan uses an explicit bit. Promotion to `AUTO_CERTIFIED` requires the
offline lossy gate and the paired untruncated session benchmark blind
holdout, or the exception evidence below. Promotion to
`VERYFAST_CERTIFIED` requires the four-suite objective benchmark gate
with verified speed gain and zero new regressions. The lossy-gate
thresholds stay fixed.

Tolerance exceptions require structural rollback and width parity,
native MTP parity or external draft verification where applicable, and a
paired session benchmark without accuracy loss. The table describes the
approved scope.

| Exception | Qualified route | Reference and exact boundaries |
| --- | --- | --- |
| QSA sparse prefill | Sparse attention on NAX and non-NAX Metal. | Attention output matches stock within tolerance. Block selection and chunk and cohort self-consistency remain bit-exact. |
| GLM-5.3 sparse MLA prefill (`native/glm_mla_prefill.hpp`) | Gather-free 1-pass FP32 sparse MLA attention and 2D tiled BF16 pool scoring on Metal under `exact`, `auto` and `fast`. | Pool scores and top-512 indices remain bit-exact `0 ULP` against stock `select`. Attention accumulates in FP32 with `reassociate(off)` and `contract(off)`, matching the FP32 reference within `2e-3 + |x|/128` while keeping bit-exact chunk and cohort self-consistency. |
| MOSS-Image BF16 and online `int8_convrot` block projections | Native BF16 activations with an FP32 residual trunk in `auto`, `fast` and `veryfast`. On NAX GPUs, pure BF16 checkpoints quantize DiT block weights online to `int8_convrot` W8A8 by default (`VESPERFORGE_MOSS_W8A8=0` keeps native BF16 weights). | `exact` and non-finite replays restore floating-point block weights and keep the TF32/FP32 projection path. |
| Ling-3.2 fused Metal kernels (`C_BAILING_PREFILL` for prefill) | Paged Flash-MLA and block-FP8 matrix MoE in `auto` and `fast` prefill. Two-pass paged MLA decode. | Long `exact` prefills use the reference. Decode matches FP32 within tolerance and keeps bit-exact single-row, batched and NextN verification parity. |
| ERNIE-5.5 prefill (`C_ERNIE55_PREFILL`) | Metal 4 NAX 4-SG Split-D prefill attention and absorbed BF16 MLA matmul in `auto` and `fast`. | Prefill matches FP32 within tolerance. The `exact` plan, decode and DSpark verification use FP32/reference paths. |
| DeepSeek-V4.1 sparse prefill (`C_DS41_PREFILL`) | Compatible sparse attention with at least 16 prefill rows on NAX. | Matches FP32 within tolerance. Shorter chunks, decode and `exact` keep exact kernels. |
| DeepSeek-V4.1 INT8 prefill (`K_DS41_PREFILL_INT8`, `0x400400`) | Certified under `VERYFAST_CERTIFIED` (`--precision veryfast`) for Trellis G128 NAX prefill projections on DeepSeek-V4.1. | Other models inherit `fast` and `auto`. `exact`, `auto`, `fast` and decode keep exact or FP16 paths. |
| Affine NAX decode projections (`C_VERIFY_NAX_QMV`) | Split-K BF16 projections on Qwen3.8-27B and Qwen4-35B-A3B for two to four greedy lanes at any context on NAX. Also applies to eight-row verification in one greedy Qwen3.8-27B lane with a Q4 DFlash2 draft and supported affine projections. | Matches FP32 within tolerance. The certified path covers eligible group-64 and group-128 weights. Qwen4 at width one and shorter external verify blocks omit the projection bit. |
| NAX BF16 decode SDPA (`C_VERIFY_NAX_SDPA`) | Metal 4 4-SG Split-D attention on Qwen3.8-27B and Inkling-2 at any context for one to four greedy lanes on NAX. It covers plain decode and native speculative verification on both models. Qwen3.8-27B also uses it for external DFlash2 verification. | Matches FP32 within tolerance. Where both bits qualify, the scheduler can combine NAX attention and projections. |
| Fused hyperconnection decode projections (`native/flash_hc_v2.hpp`) | Two-pass Metal decode projections for affine and dense BF16 hyperconnection weights across widths 1 to 8, fusing residual write, RMSNorm, down/up projections and stream mixing in FP32. | Keeps bit-exact `0 ULP` parity across widths 1 to 8 and for residual updates against `hc_write`, while matching stock BF16 `hc_block` within BF16 tolerance due to FP32 epilogue fusion. |

Sampled and constrained decode lanes on these models, GPUs without NAX and
the `exact` plan keep the exact decode routes. External draft proposals remain
exact. A non-finite lossy step restores the affected lane to its previous
frontier and replays it on the exact plan.

### Unified memory

The resident trunk, per-lane state and transient workspace fit within the
wired and peak budgets. Admission also checks live reclaimable memory.
A lane grows within its current lease. The coordinator reserves the next
growth step before raising the native limit.

PLE, Engram and embedding tables stay resident when the budget permits.
When a supported table must stream, the runtime reads its source rows
with uncached coalesced I/O, asynchronous lookahead and a bounded Clock
cache. A qualified resident table can switch to streaming without
dropping active sessions or changing their numerical results.

Streamed reads validate the identity of open weight files at read and
cache boundaries. An atomically replaced pathname can leave a valid
open file if its bytes still match the loaded fingerprint. A modified
source invalidates the stream and prevents in-flight reads from
repopulating its cache.

Paged QSA restores keep the anchor and index banks while loading verified
K/V cells on demand. Physical page pools grow with attention selection and
append needs. See [ContextStore](context-store.md) for retention and paging
and [operations](operations.md#admission) for deployable budgets.

## 5. Text Model Families

### Qwen3.8-27B

The dense trunk alternates Gated DeltaNet recurrence with full attention.
Each lane keeps convolution and recurrent state for the linear layers and
growing per-layer KV for attention. The checkpoint's native MTP head can
draft one token for pair verification.

### Qwen4-35B-A3B and Qwen3.8-Flash-Next

These MoE trunks use sparse QSA with index blocks over trunk KV. Gated
recurrent state and unfinished sparse-index blocks belong to the lane.
Both can stream per-layer embedding tables and use a native MTP head when
present. A lone lane can extend its pair with a history match.

### GLM-5.3-Flash

The MoE trunk uses hyper-connections, Kimi Delta Attention recurrence and
sparse MLA. The session keeps recurrent state and a latent KV bank with
sparse index pools. Its checkpoint NextN head uses paired or batched
verification on the target trunk.

### Ling-3.2

The MoE trunk uses block-FP8 expert banks with Kimi Delta Attention and
paged MLA. Snapshots store recurrent state, the latent KV and rotary keys,
and any NextN prefix cache. The optional checkpoint NextN head supports
batched verification and single-lane copy extensions. Fused YaRN RoPE reads
strided slices directly at `0 ULP`.

### ERNIE-5.5-Flash-Preview

Four mHC streams feed a dense first layer and a latent MoE trunk.
Compressed-attention layers keep a sliding window, unfinished compressor
blocks and paged compressed rows. Other attention layers use paged MLA
latents and Lightning Indexer caches. The three-stage DSpark drafter loads
by default. Disk prompt snapshots store the attention caches and DSpark
rings so a restored prefill can resume from the saved boundary.

### DeepSeek-V4.1-Flash

The MoE trunk mixes sliding-window attention, compressed sparse attention
and Engram lookup tables. It keeps per-lane window rings, global attention
pages and sparse index state. Copy drafts use committed history. The
checkpoint's three-layer DSpark head can load when working-set headroom
permits and maintains its own trailing KV.

On 40-layer, 384-expert checkpoints with `bos_token_id == 0`, a known BF16
`ffn.gate.bias` fingerprint activates the BOS sink guard. For non-BOS text
tokens, `auto` and `fast` subtract `1e4` from the routing biases of 22 sink
experts across 19 layers and use a separate snapshot domain. The `exact`
plan keeps the checkpoint routing unchanged.

### Inkling-2-Mini

The looped MoE trunk visits 24 physical layers twice with BlockAttnRes,
MessageController and per-visit convolution state. Relative attention uses
sliding-window rings and paged global KV, without RoPE. The optional
three-layer DSpark head keeps a separate sliding-window KV ring and can
combine neural and history drafts. Target verification follows the lane's
decode precision plan.

## 6. Image Generation Subsystems

- **MOSS-Image** uses a dual-stream flow-matching denoiser with paired
  conditional and unconditional inputs. Its resident server backend
  keeps a bounded text-conditioning cache. Adapter variants retain the
  pristine weights and switch only after active readers reach a fence.

- **MiniMax-H3-Image** stages the Qwen3-VL text encoder, PDD denoiser and
  tiled ViT VAE. Each stage releases its weights and cache before the next
  stage loads. Intermediate device buffers carry conditioning and latents.

- **Anima** runs staged text encoding and conditioning, a diffusion
  transformer, and a Qwen-style VAE. Its loader supports a split Diffusers
  layout and single-file checkpoints. LoRA can target the transformer
  blocks and the text-conditioning adapter.

- **Krea 2** stages text encoding, Raw or Turbo denoising and VAE decoding.
  Anima and Krea 2 share image projection infrastructure for dense and
  quantized checkpoint layouts. Quantized projection kernels keep FP32
  accumulation where the weight format requires it.

- **Super-resolution** uses native Real-ESRGAN and Real-CUGAN models.
  Exact tiling supplies each tile with its full receptive-field halo and
  runs global squeeze-and-excitation reductions across tiles when needed.

The scheduler yields at completed image groups or tiles. See the [image API
and CLI reference](images.md) for model inputs, capabilities and pipeline limits.

## 7. Apple M5 Roofline Reference

| Chip | CPU / GPU Cores | Rated Bandwidth | Sustained MLX `1R+1W` | BF16 / Q4 NAX Peak | FP32 (TF32) NAX Peak | Sync Fence Penalty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Apple M5 Max | 18C / 40C | 614 GB/s | 526 GB/s | 62.9 TFLOP/s | 48.4 TFLOP/s | ~128 µs |
| Apple M5 Ultra | 30C / 64C | 1.2 TB/s | 980 GB/s | 98.8 to 99.5 TFLOP/s | 74.0 TFLOP/s | ~172 µs |
