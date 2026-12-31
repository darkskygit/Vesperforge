# Command line

`vesperforge` answers one prompt, runs a batch of requests from a file or starts one of its subcommands. This page
covers prompts and batches. Run `vesperforge --help` for every option and its default.

The subcommands have their own guides: [`serve`](operations.md), [`image` and `upscale`](images.md),
[`quantize`](models.md#convert-a-checkpoint) and [`probe`](probe.md).

## One prompt

```sh
vesperforge --model ~/models/Qwen4-35B-A3B --prompt 'What is 17 plus 25?'
vesperforge --model ~/models/GLM-5.3-Flash --image first.png --image second.png \
  --prompt 'Give the main color of each photo in input order.'
git diff | vesperforge --model ~/models/Qwen3.8-27B --system 'Review this change.'
```

- **Input:** use `--prompt`, `--prompt-file PATH` or piped stdin. `--prompt-file -` also reads stdin. Repeat `--image`
  to attach pictures in order.
- **Length:** output runs until the model stops or the context ends. Set a cap with `--max-tokens`. `--context-length`
  sets the context budget.
- **Template:** `--system` adds a system message and `--thinking` turns on reasoning. `--hide-thinking` hides
  reasoning on stdout. `--raw` skips the chat template.
- **Sampling:** the default is greedy. Use `--temperature`, `--top-p`, `--top-k`, `--presence-penalty` (from -2 to 2)
  and `--seed N|random`. `--stop` takes up to four strings, one per flag.
- **Checks:** `--dry-run` renders and tokenizes the prompt without loading weights. `--quiet` hides notes on stderr.

`--json` prints one object with `text`, `prompt_tokens`, `cached_tokens`, `generated_tokens`, `stop_reason`,
`prefill_seconds` and `generation_seconds`. It adds `reasoning`, `seed` and speculative decoding counters when they
apply. Text runs without an external draft also report `output_tokens_sha256`, so you can compare the tokens of two
runs.

### Prompt cache

`--context-cache DIR` restores the longest stored prefix of a text prompt and then stores the new prefix. A repeated
or longer prompt skips the cached part and gives the same output. It works with `--prompt` and `--requests`, except on
ERNIE-5.5-Flash-Preview. `--context-cache-max-gib N` removes old segments above `N` GiB after the run. If another
process holds the directory, the run prints a note and continues without the cache.

## Batches

`--requests PATH` reads one JSON object per line, and `--requests -` reads stdin. `--streams` sets how many requests
run at once: `1`, `2` (default) or `4`, and any count from 1 to 32 on DeepSeek-V4.1-Flash. Batches accept text only.

```sh
printf '%s\n' \
  '{"id":"a","prompt":"Name the capital of Japan.","max_tokens":32}' \
  '{"id":"b","prompt":"What is 17 plus 25?","max_tokens":64}' |
  vesperforge --model ~/models/Qwen4-35B-A3B --requests - --streams 4
```

### Request fields

| Field | Meaning |
| --- | --- |
| `id` | Required and unique |
| `prompt` or `prompt_ids` | Exactly one. `prompt_ids` excludes `system`, `thinking` and `tools` |
| `system`, `thinking` | System message and reasoning mode |
| `max_tokens`, `ignore_eos` | Output cap (default 128, or `--max-tokens`) and whether to run past the end token |
| `sampling` | `temperature`, `top_p`, `top_k`, `presence_penalty`, `seed`, `stop_token_ids` |
| `output` | `{"type": "json_object"}`, or `{"type": "json_schema", "name": ..., "canonical_schema_json": ...}` with the schema as a string |
| `tools`, `parallel_tool_calls`, `strict_tools` | Function tools. `strict_tools` needs `tools` |
| `precision` | Overrides `--precision` for this request |
| `contract` | Output check for `--sentinel`: `"json"` or `{"json_schema": ...}` |
| `stream` | Emits events as tokens arrive. `--stream` sets it for every request |
| `return_token_ids` | Adds `token_ids` to the result |
| `warmup` | Keeps the request out of the `timed_*` summary fields |

### Batch output

Results are JSON lines in completion order. A failed line has `"status": "error"`, a `stop_reason` and an
`error_detail` with the input line number.

- **Each request** reports `input_tokens`, `output_tokens`, `first_token_s`, `last_token_s` and `prefill_seconds`.
  `prefill_chunk_seconds` follows the order of `prefill_chunks`. Chunks that ran together share one wall time, so use
  `prefill_seconds` for the time of one request.
- **The last line** is the summary. `native_tg_active` is the decode rate over active steps, and
  `timed_native_tg_active` leaves out warm-up. It also reports process memory, `swap_increase_bytes` and `sentinel`
  counts.
- **Memory pressure:** `gpu_cores` is zero when Metal does not report it. `ple_evict_stage` names when embedding
  tables first moved to disk: `none`, `load`, `session_open`, `prefill_step_N` or `decode`. Steps count from one.
  `reclaim_clear_cache_calls` and `reclaim_clear_cache_ms` count and time cache clears, in total and with `prefill_`
  and `decode_` prefixes.
- **`ple_stream`** appears for models with such tables, here and in prompt `--json`. See
  [table streaming and memory](operations.md#table-streaming-and-memory).

## Precision

| `--precision` | Behavior |
| --- | --- |
| `auto` (default) | Exact kernels plus the certified faster paths |
| `exact` | Reference results. The same input gives the same tokens at every batch width |
| `fast` | Uses the same text precision plan as `auto` |

While an `exact` request is active, new `auto` requests also run exact. Section 4 of the
[architecture guide](architecture.md) describes the certified paths.

Under `--precision auto` and `fast`, GLM defaults to `Plan::EXACT`. Pass `--glm-sparse-nax`, set
`VESPERFORGE_GLM_SPARSE_NAX=1`, or set `VESPERFORGE_CANDIDATE_PLAN=C_GLM_SPARSE_NAX` (or `0x10`) to enable
`C_GLM_SPARSE_NAX` on non-exact runs. `--glm-sparse-nax` overrides `VESPERFORGE_GLM_SPARSE_NAX=0`, requires a 1024 or
2048 prefill chunk, and cannot be combined with `--precision exact`. Per-request `"precision": "exact"` stays on
`Plan::EXACT`.

`--sentinel` watches batch requests for invalid numbers, repeated tokens and broken output contracts. `shadow`
(default) only counts them. `active` can replay a request once with exact kernels if nothing was streamed yet, and
`off` disables it.

## Speculative decoding

A speculative head proposes tokens and the model verifies them. `--mtp` turns it on, and `--no-mtp` turns it off for
every model. Heads work with greedy decoding.

| Model | One prompt | Batch |
| --- | --- | --- |
| Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B, GLM-5.3-Flash | With `--mtp` | On, except with `--precision exact` |
| Ling-3.2-air | With `--mtp` | On |
| DeepSeek-V4.1-Flash | On when memory allows | On at one stream. On at two to four with Trellis weights on Macs with at least 192 GiB of memory, a recommended Metal working set of at least 160 GiB and more than 32 GPU cores |
| Inkling-2-Mini, ERNIE-5.5-Flash-Preview | On when memory allows | On when memory allows. The ERNIE head drafts at one stream only |

- Supported models also verify tokens copied from earlier in the session. `VESPERFORGE_COPY_DRAFT=0` turns this off,
  except on DeepSeek-V4.1-Flash.
- `--mtp-file PATH` adds a GGUF head to a Qwen4-35B-A3B or Qwen3.8-Flash-Next GGUF that has none and turns it on. It
  needs greedy decoding and excludes `--no-mtp` and `--draft-model`.
- `--mtp-probe` reports how often the head is right without using it. It works with one prompt on Qwen3.8-27B,
  Qwen3.8-Flash-Next and GLM-5.3-Flash.
- `--draft-model DIR` loads an external DFlash2 draft for Qwen3.8-27B, Qwen4-35B-A3B, Qwen3.8-Flash-Next and
  Inkling-2-Mini at up to four streams (greedy exact decoding on Qwen4-35B-A3B, Qwen3.8-Flash-Next and Inkling-2-Mini).
  It excludes `--mtp`, `--mtp-probe`, `--mtp-file` and `--image`. `--draft-quant` sets its layout: `q4` (default), `q8`
  or `bf16`.

## Loading and memory

- `--convert-target auto|bf16|q8|oq4` sets the layout of converted `FP8` and activation-order `GPTQ` weights. `auto`
  takes the widest one that fits in half of the memory. `oq4` packs routed experts at 4 bits and the rest at 8 bits.
- `--quant-cache DIR` keeps converted weights for the next run. `VESPERFORGE_QUANT_CACHE_DIR` sets a default, and the
  flag takes precedence.
- `--wired-gib N` overrides the memory that Metal keeps resident.
- `VESPERFORGE_ENGRAM_STREAM=auto|always|never` controls whether large tables stream from disk.
- To replace a checkpoint while it is in use, rename the new file over the old one. Writing into the open file makes
  later requests fail until a restart.
