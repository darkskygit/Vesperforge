# Vesperforge Native Harness Architecture

## 1. Kernel and Extension Boundaries

The harness owns session history, tool execution and approvals. The configured model backend executes inference and manages its caches.
The browser, native desktop and ACP front ends translate between their protocols and kernel commands and events.

1. The registry gives built-in contributions the `Origin::Core` identity. Core supplies the default driver, tools, approval guard and
   static `core.instructions` system prompt section. The kernel owns the executor and checks every requested action, including actions
   from the Core driver.
2. A plugin process answers host requests on stdio. The host owns SQLite, locks, identities, approvals and the commit of accepted text,
   state or display effects. ACP MCP session tools are host contributions with a separate transport and lifecycle.
3. Hooks run at decision and commit boundaries. Token streaming, keyboard input and rendering do not call plugin processes. The client
   evaluates declarative view interactions locally.

## 2. Workspace Layout and Process Topology

The harness builds independently of the inference engine. The excluded `web/` workspace keeps its build profile and lockfile separate
from server builds.

```text
Vesperforge/
├── Cargo.toml                  # members = [".", "crates/vf-cli", "crates/vf-serve", "crates/vf-harness-proto", "crates/vf-harness"]
│                               # default-members = [".", "crates/vf-cli"], exclude = ["web"]
├── crates/
│   ├── vf-cli/                 # Inference binary `vesperforge` (includes serve by default)
│   ├── vf-serve/               # Inference daemon library (uses bundled rusqlite 0.39)
│   ├── vf-harness-proto/       # Zero-IO shared DTOs, commands, JSON-RPC frames, ViewSpec validator, bounded evaluator, embedded theme-tokens.json
│   └── vf-harness/             # One binary `vesperforge-harness` (serve, acp, run, js-worker), zero dependency on root `vesperforge`
│       └── src/
│           ├── kernel/         # Ring 0: SQLite/assetpack, causal node tree, run fencing, steer queue, approvals, rollback, instance locks
│           ├── ext/            # Registry, session overlays, plugin carriers, guards, hooks and drivers
│           ├── builtin/        # Core tools, approval guard, driver, model adapter, mcp.rs, memory.rs, search.rs, team.rs
│           ├── sandbox/        # SandboxPolicy and SandboxBackend seam
│           └── front/          # cli.rs, daemon.rs, web/ (HTTP, SSE, /blob/{hash}, /recovery), acp/ (stdio JSON-RPC 2.0)
└── web/                        # Excluded client workspace: `vf-gpui`, `vf-web` (Wasm), `vf-desktop` (native macOS)
```

The harness connects to `vesperforge serve` or another endpoint using a fixed protocol (`responses`, `chat`, `anthropic` or `gemini`)
and credentials set at startup. Defaults: `--base-url http://127.0.0.1:8080/v1`, `--data-dir $VESPERFORGE_HOME/state/harness` (or
`~/.vesperforge/state/harness`), `--default-workspace $VESPERFORGE_HOME/workspace` (or `~/.vesperforge/workspace`).

Passing `--model` pins selectable IDs in input order (first is default, duplicates removed). Omitting `--model` enables dynamic catalog
mode (`responses` and `chat` only), reading public chat models from `GET {base_url}/models` and returning HTTP `409 no_model_available`
if empty.

The model adapter uses `llm_adapter` for request encoding and stream decoding, owns the provider HTTP client and credentials, and reads
positive integer `max_position_embeddings` and residency metadata from `GET {base_url}/models` without loading models. Missing or
invalid metadata leaves the context window unknown. Plugin processes receive only their documented point inputs.

## 3. Tree-Native Session Model and Run Fencing

Conversation history lives in one WAL-mode SQLite database (`STRICT`, `foreign_keys = ON`) shared with `assetpack::RusqliteStore`. After
schema initialization, the kernel opens 4 to 8 read-only connections for snapshots, search and replay while one dedicated thread runs
the write queue. Shutdown requests a passive WAL checkpoint on the writer and keeps reads available until drop.

Streaming text and reasoning stay in memory during a model step. Every 2 seconds the writer checkpoints changed drafts in one
transaction for crash recovery. Step completion clears the checkpoint when committing nodes, and cancellation or graceful shutdown seals
the latest draft into interrupted nodes.

Session and team subscriptions each use their own channel and release it on last disconnect. Branch streams replay committed changes
before sending the local draft (reasoning before text). Each subscriber tracks accepted bytes and resumes on backpressure. Reconnecting
clients clear draft buffers before replay. Runs owned by another process stream only committed changes. An in-place parse retry or human
steer preemption raises `epoch`, signaling clients to clear volatile drafts and deduplication buffers for that `run_id`.

### Core Tables

| Table | Role | Key Invariants |
| --- | --- | --- |
| `session` | Session identity and active branch | `uid` (UUIDv7), `workspace_root`, `source_workspace` (for isolated copies), `title`, `title_source` (`empty`/`generated`/`agent`/`user`), `title_attempted`, `active_branch`, `created_ms`, `archived`, `meta_rev`. User titles are never overwritten. |
| `node` | Append-only immutable causal entries | `CHECK (parent_id IS NULL OR parent_id < id)` and `CHECK (call_node_id IS NULL OR call_node_id < id)`. Never updated in place. |
| `branch` | Named branch heads (`(session_id, id)`) | `head_node_id` moves in O(1) via optimistic CAS `rev`. Forks create pointers. Head moves can fence active work. |
| `generation` | Per-generation model and cache provenance | `registry_rev`, `provider`, `protocol`, `model`, `effort`, `response_id`, uncached `tokens_in`, output and cache counts, and timing (`ttft_ms`, `prefill_tokens`, `prefill_ms`, `decode_ms`, `duration_ms`). |
| `node_label` | Mutable bookmarks for immutable nodes | Keyed by `(session_id, node_id)`, `label` up to 64 chars, `updated_ms`. Never mutates `node` rows or KV prefixes. |
| `provider_opaque` | Provider continuation signatures | Keyed by `(node_id, provider_family)`. |
| `run` | Active run fencing and crash drafts | `owner` process, monotonic `epoch`, fixed `started_ms`, `draft_json`, `reason`. Partial unique index allows at most one `running` or `parked` run per `(session_id, branch_id)`. A `fenced` run releases the slot and can append receipts to its own tail. |
| `steer_queue` | Durable mid-turn user input and cross-session delivery | Deduplicated by `(session_id, op_id)`. Human steer (`source_node IS NULL`) preempts streaming, bumps `epoch`, auto-denies parked approvals, and settles unstarted calls as `skipped_tool_result`. Cross-session `session_send` (`meta.from_session`) lands as `inject` at the next step boundary without preemption. |
| `exec` | Tool intent, approval and file image ledger | Records `awaiting`, `approved` or `intent` before external side effects, freezes `final_args_json` with approval fingerprint, and stores `before_recipe`, `after_recipe` and `receipt_recipe`. |
| `plugin_state_patch` | Branch-scoped `asOf` plugin state | Attached only to freshly appended `node_id` rows (`NULL` value is a tombstone). Never upserted onto shared ancestors. |
| `session_kv` | Session-scoped mutable KV | Keyed by `(session_id, plugin_id, state_key)` across branches. `core` stores pending `context:<branch>` limits. `core.memory` stores the write-once first-turn project memory `snapshot`. `team.models` stores the write-once lead model catalog snapshot. |
| `node_blob` | Content-addressed blob bindings | Links `(node_id, slot)` to `assetpack` `recipe_hash`, raw SHA3-256 `content_hash`, `mime` and `byte_len`. |
| `node_blob_meta` | Attachment metadata | Keyed by `(node_id, slot)` with short `summary_json` for lists and full `meta_json`. Immutable and deleted with `node_blob`. |
| `plugin_task` | Global plugin tasks without a session | `seq` queue order, public `task_id`, `UNIQUE (plugin_id, op_id)` idempotency, partial unique index for one `running` task per plugin, `owner` process. |
| `plugin_task_slot` | Per-item slot of a global task | Keyed by `(task, slot_id)` with status, cancel flag, remote job ID, preview and input image type. View `plugin_task_input` protects unconfirmed inputs from GC. |
| `plugin_task_blob` | Output image of a finished slot | Immutable ordinal, blob binding, `summary_json` and `meta_json`. Retained by GC until row deletion. |
| `blob_image_size` | Display dimensions of stored images | Keyed by content hash with post-EXIF `width` and `height` in pixels. Written and GC'd with content. |
| `upload_pin` | Short-lived upload GC leases | Protects uploaded blobs (`expires_ms`) before attachment to a committed node or post. |
| `change_log` | Ordered event cursor and idempotency | Deduplicates commands via `UNIQUE (session_id, op_id)` and backs SSE cursor replay. |
| `team` | Team identity and limits | `lead_session_id` names the sole lead (deferred FK makes lead a member of the same team). `seq` orders team events. |
| `member` | Immutable team member identity | Keyed by session. Team, starter and source call never change and rows are never deleted. Only `status` and `wait_for` mutate. |
| `message` | Committed team post | `UNIQUE (sender_scope, op)` makes retries return the first post. Immutable. |
| `message_blob` | Attachments on team posts | Links `(message_id, slot)` like `node_blob`. Retained by GC and served via `/blob/{hash}`. Immutable. |
| `delivery` | Per-member post delivery | Links post to recipient session and adopted node. Posts to a person create no delivery row. |
| `writer_protocol` | Active write transaction protocol marker | Inserted by `write_tx` at start and deleted before commit to guard protocol compatibility. |

Additional `harness.sqlite` tables (44 total): file/rollback/job/review (`fs_write_file`, `file_rollback_file`, `background_job`,
`branch_review`, `branch_review_finding`), blob/receipt/idempotency (`blob_meta`, `blob_pin`, `blob_variant`, `op_receipt`,
`host_action_pending`, `plugin_receipt_index`, `backend_task`), UI/plugin state (`stage_layout`, `session_plugin_disabled`), and team
metadata (`team_creation`, `team_member_profile`, `team_question`, `team_retirement`, `team_start_receipt`).

`plugin_store.sqlite` holds
7 tables: `plugin_doc`, `plugin_image_ordinal`, `plugin_live_state`, `plugin_live_state_seq`, `plugin_record`, `plugin_setting`,
`plugin_ui_audit`.

### Deterministic Boundary Contracts

1. **Moving a head mid-batch**. Moving a branch pointer can adopt a completed receipt from another branch. A new prompt settles
   unresolved calls as `skipped_tool_result` before appending input. Late receipts from a fenced run extend its own tail.
2. **History edits**. Text overrides are immutable nodes targeting an ancestor. Projection applies them on that path, and moving the
   head back restores earlier history.
3. **Crash recovery across processes**. Each process holds an OS lock on `<data-dir>/locks/proc-<owner>.lock` (`ProcLock` v4). A
   protocol handoff lock, `v4` lock marker and SQLite triggers enforce `WRITE_LOCK_PROTOCOL = 4`. Older live processes block startup,
   and triggers check `writer_protocol` so older builds cannot modify member rows. Recovery takes dead-owner locks, seals drafts into
   interrupted nodes, drops unfinished tool drafts and marks unresolved intents `unknown` and queued steer `unapplied(crashed)`. Writes
   use WAL, `busy_timeout = 5000` and `BEGIN IMMEDIATE`.
4. **Provider continuation**. Opaque assistant content and tool-call thought signatures replay only when all nodes of that generation
   remain on the projected path and session, provider, protocol and model match. Endpoint identity uses a versioned hash, private model
   IDs are hashed before storage, and multi-model cache keys partition by provider, protocol and model.
5. **Model selection**. `SelectModel {addr, op, expected_head, model, effort}` appends a `config` node (`source: "model_selection"`) on
   an idle branch. Omitting `effort` resets it to `auto`. It fails with `stale`, `busy`, `invalid` or `member_session` (retired,
   archived or off-main member). A new run freezes the path's selection across all steps and subtasks even across compaction. Snapshots
   expose `models` (including server residency fields and `input_modalities`), `wired_limit_bytes` and `selection`.
6. **Context lines**. Path snapshots report `context` (`used`, `window`, `soft` = min(`cap`, `ratio`% default 60), `hard` = `window -
   reserve`, `effective` = min(`soft`, `hard`), limits and `source`). Unknown windows leave dependent fields `null`. Limits merge
   defaults, `context-limits.json` (errors reported in `limits_error`) and branch `config` nodes. Active-run updates wait in
   `session_kv` (`context:<branch>`). `context.used` and the driver share `kernel::path_input` over `kernel::context::measure`: latest
   generation tokens since the last checkpoint plus `ceil(bytes / 4)` for newer nodes.

### Controlled File Rollback

Branch moves change conversation history only. Restoring tracked `fs_write` (`edit`, `write`) files uses a separate three-stage protocol
(`rollback.rs`). Arbitrary shell, plugin and MCP side effects have no restoration image.

- **Stage 1: Preflight (read-only)**. `GET /v1/sessions/{session}/branches/{branch}/rollback/preflight?anchor=&tip=` (and
  `rollback/undo-preflight?record=`) caches a 10-minute plan with `plan_fp` binding session, branch, range, `head_node_id` and per-file
  `before`/`after`/`current` hashes and permission bits.
- **Stage 1 diff and blockers**. `GET .../rollback/diff?plan=&path=&from=&to=` serves unified diff lines (or `{"too_large": true}`).
  `blocked` is `null`, `run_active` (with `blockers[]` listing `{addr, run_id, epoch}`), `background_job_running` (with separate
  `running_jobs` for this session and `other_session_running_jobs` for overlapping sessions, where only `running_jobs` can be stopped
  via `Stop them`) or `no_tracked_files`.
- **Stage 2: Atomic commit (`KernelCommand::FileRollback`)**. Submits `{addr, op, plan_id, plan_fp, choices: [{path, choice}]}`
  (`keep_current` or `restore_before`). The kernel consumes `plan_fp` (`plan_expired`/`plan_mismatch`), verifies disk hashes and
  permissions (marking mismatches `stale` and saving matching current bytes for undo), rechecks overlapping runs (`run_active`) in one
  `BEGIN IMMEDIATE` transaction, inserts `file_rollback` via `cas_head` and writes `file_rollback_file` rows (`intent`/`kept`/`stale`).
  Active `intent` rows return `409 rollback_active`.
- **Stage 3: Locked disk settle**. Outside SQLite, each `intent` takes per-file POSIX `flock` locks (`file-locks/`) in canonical key
  order (macOS decomposed Unicode and case-insensitive folding) plus device/inode locks, opens parent and target with `O_NOFOLLOW`, and
  rechecks the live image.
- **Atomic renames and crash recovery**. Creation uses `RENAME_EXCL`/`RENAME_NOREPLACE`, overwrite uses `RENAME_SWAP`/`RENAME_EXCHANGE`,
  and delete uses a no-replace rename to staging. Restored files apply saved permissions (or `0600` when older images lack them). Parent
  paths verify via no-follow opens before and after each rename. Displaced versions differing from the reviewed image save to `preserved` (if capture fails, the entry stays at its staging name and is reported). Outcomes emit
  `FileRollbackSettled`, and `recover_dead_runs` marks dead-owner `intent` rows `unknown`.

## 4. Content-Addressed Blob Storage

Binary attachments and tool file snapshots share `harness.sqlite` with `assetpack::RusqliteStore`.

- Content hashing and FastCDC chunk compression run before SQLite writes. Garbage collection gathers live recipes in one transaction
  from `node_blob`, `message_blob`, tool receipts, file write and rollback images, persistent plugin pins, live variants,
  `plugin_task_blob`, `plugin_task_input` and unexpired `upload_pin` rows.
- `GET /blob/{hash}` serves private immutable bytes with `X-Content-Type-Options: nosniff` and a sandboxing CSP. PNG, JPEG, WebP and GIF
  render inline, and other types download as attachments. `?max_edge=512` prefers a stored variant and falls back to original bytes with
  `X-Vf-Blob-Variant: original` without host rescaling. Attachment metadata is capped at 1 MiB per `(node_id, slot)`.
- On store, the kernel sniffs PNG, JPEG, WebP and GIF headers within the first 512 KiB outside locks and saves `blob_image_size`
  (applying EXIF quarter-turn swaps for JPEG/PNG and keeping encoded size for WebP). `BlobRef.image_size` exposes `[width, height]`.
- Tool attachments carry an audience: `user_only` (default, zero bytes to model), `model_only` (hidden from user snapshots, must include
  fallback text) or `both`. Image-capable models receive up to 4 recent `model_only`/`both` images from the active path. Text-only
  models receive no image bytes and get a note such as `[1 image omitted: model reads text only]`. Failed tool results retain valid
  attachments unless an attachment fails validation (which drops all attachments of that result). Copies and archives preserve
  audiences.

## 5. Plugin Declarations and Publication

The harness discovers `plugin.toml` in `.vf/` and immediate subdirectories of `.vf/` or `.vf/plugins/`. Manifests supply `id`, `version`
and `[capabilities]`. Execution requires separate host trust.

| Field | Declaration |
| --- | --- |
| `commands` | Names in `[[command]]`, without leading slash. |
| `tools` | Tool names or `[[capabilities.tools]]` tables with `name`, `class`, optional `confirm_domains` and `costly`. Bare names default to `write`. |
| `points` | Guard points in `[[rule]]`, executable hooks or exclusive `driver`. |
| `slots` | `["page"]` only for `[[view]]` declarations. |
| `state` | Private branch and session storage for eligible calls. See [plugin data](#7-plugin-data). |
| `service` | Background service settings (mirrors top-level `[service]`). |
| `network` | Explicit `endpoints` with ports and optional `tls = true`. Native commands may request `raw_sockets`. |
| `docs` | Declared `user` and `workspace` document collections. |
| `records` | Allowed `streams`, `retention_days` and `max_mb`. |
| `sandbox` | Requested worker sandbox mode, subject to host policy. |

Declarative guard rules declare `point = "pre_tool"` or `"tool_guard"`, a bounded `when` expression over frozen arguments `$doc`, and
`decision` (`allow`, `ask_human` or `deny`). False abstains and evaluation failure denies.

### Ring 0, Commands and CLI Tools

See the [design system](design-system.md) and [keyboard map](design-system.md#11-keyboard-map) for UI specifications. SQLite recovery
and the HTTP/SSE front end start before project plugins load. `/recovery` works without Wasm or scripts. Ring 0 host islands and
security dialogs sit on the top layer, hiding plugin iframes and suspending plugin input while open. Plugin environments and RPC
payloads strip provider keys, OAuth tokens and host bearer tokens. Project rules only tighten host policy.

Declarative `[[command]]` entries expand `${$doc.args}` locally into the draft on first submit and send on second submit (built-in
commands take precedence).

`[[cli_tool]]` derives an object schema from named placeholders, forbids `run` and `entry` in the same manifest, and restricts `argv[0]`
to a host-allowed protected system executable (rejecting project binaries, interpreters, dispatchers and set-ID binaries). `argv` is
capped at 64 entries, 8 KiB per argument (no NUL) and 64 KiB total, running in a read-only, no-network sandbox with cleared environment
and `PATH=/usr/bin:/bin`. Guards and approvals see `{input, argv, hash}` frozen before launch.

### Process and JavaScript Carriers

Command carriers declare `run = ["./worker", ...]` inside the plugin directory (optional `sandbox = "workspace-write"` within host
policy). JavaScript carriers declare `entry = "plugin.js"` or ordered `entries = [...]` evaluated against staged approved bytes under a
read-only, no-network policy. Ordinary one-shot RPCs start a fresh QuickJS child per call, while a JS `[service]` reuses one persistent
QuickJS VM, exports `service(frame)` and replies with `host.send(JSON.stringify(frame))`. Probe, guard, hook and driver calls always use
read-only, no-network isolation.

Process exchanges use newline-delimited JSON-RPC 2.0 on stdio with a 2 MiB frame budget (8 MiB for persistent service frames), a
2-second default deadline and a 30-second tool deadline. QuickJS runs a classic script with `module.exports`/`exports`, a 64 MiB heap, 1
MiB stack, deadline interrupt, stderr console logging, and no filesystem, network, module loader or dynamic code generation.

| RPC | Parameters | JavaScript export | Result |
| --- | --- | --- | --- |
| `initialize` | `{}` | `capabilities`, `tools` | `{capabilities, tools}` (`name`, `description`, object `parameters`). |
| `tool.invoke` | `{name, input, state?}` | `invoke(name, input, state?)` | `{content, is_error?, state_patch?}`. |
| `guard.decide` | `{point, principal, tool, class, args}` | `guard(input)` | `{decision, reason?}` (`allow`/`ask_human`/`deny`). |
| `hook.invoke` | `{point, input, state?}` | `hook(point, input, state?)` | Point-allowed fields and eligible `state_patch`. |
| `driver.next` | `DriverInput` | `driver(input)` | Checked directive object. |

### Trust, Reload and `ViewSpec` Security Boundary

Command carriers, JS workers, CLI tools, services and surfaces require workspace trust pinned to `(workspace, plugin_id, content_hash)`.
Reload validates manifests with JSON Pointer diagnostics, prepares carriers, runs handshakes and declared fixtures in isolation, and
atomically swaps snapshots (failed reloads keep the prior snapshot). Three consecutive plugin execution failures quarantine that content
hash (a successful exchange clears prior strikes, cancellation, revocation and runner setup failures do not count).

- **Declarative `ViewSpec` boundary**: The host draws regular plugin pages directly from `ViewSpec` using the bounded expression
  evaluator (max 6 nesting levels, 2,000 nodes, capped operation and collection budgets). See
  [design-system.md](design-system.md#62-plugin-pages) and `crates/vf-harness-proto/src/view.rs` for widget layout and icon definitions.
- **Query and invocation routing**: `CollectionQuerySpec` runs declared read tools without confirmation via cursor pagination. Ordinary
  view actions call `POST /v1/sessions/{session}/plugins/{plugin}/ui-call` (or `/v1/plugins/{plugin}/ui-call` for global plugins), which
  rejects `costly` tools with `422`. Costly workspace actions dispatch `RunPluginTool` on the active branch, while costly global page
  actions submit a session-free `plugin_task` (section 7).
- **Canvas surfaces**: Free-canvas pages declare a relative `surfaces/*.html` entry verified against the trusted content snapshot and
  load inside an opaque-origin iframe via a session-and-plugin-scoped asset ticket.
- **State ordering**: `live_state_seq` orders `view-state`, patches and non-task UI replies so stale patches cannot overwrite newer
  writes. Host actions validate view revision (`stale_view`) after checking prior `op_id` receipts.

| `ViewSpec` construct | Data binding and interaction contract |
| --- | --- |
| `list` (`key`, `group_by`, `flat_map`) | `key` preserves row actions across reordering (skips missing/duplicate keys). `group_by` preserves first-seen order. `flat_map(list, expr)` expands arrays one level within expression budgets. |
| `CollectionQuerySpec` | Cursor-paged read tool without confirmation. Auto-advances through at most 8 consecutive empty pages with `next_cursor`, then shows `Load more`. Arg changes reset rows and selection. Live-source refreshes pass `anchor_item_key`, and the tool returns a first page reaching that row within its own cap (200 rows for the bundled media query). The list keeps its scroll reserve across overlapping refreshes and shrinks it as the user scrolls up. Selected rows on unloaded pages keep their last data until an uncollapsed final page settles and drops missing keys. |
| `picker` | Queries only while open (`q`, `limit: 50`, `group?`, `cursor?`), returning `items`, `total`, optional `pinned_selected`, `groups` and `next_cursor`. `on_select` binds `$item` and `$local.value`. |
| `segmented_text`, `scroll_to` | Segments carry IDs, text, optional source labels, actions and UTF-8 cut offsets. `scroll_to` jumps to `anchor_id` and restores offset on toggle-off within 2 px. |
| `stage`, `aspect_box` | `stage` binds `images_expr` (<= 4 images) or `selection_list` (2-4 selected rows). `aspect_box` binds `width_expr`, `height_expr` and normalized `boxes_expr` (`id`, `x`, `y`, `w`, `h`, `tone?`). |
| `choice`, `invoke`, `compose`, `run` | `choice` binds static `options` or `options_source` (`value`, `label`, `badge?`). `invoke` supports `then_open`. `compose` attaches up to 4 blob hashes. `kind = "run"` runs a `costly` tool (`confirm = false`). |

## 6. Hooks, Tool Execution and Drivers

### Lifecycle Hooks

Hooks run in registry order by origin, order and plugin ID. Every input includes `run_id` except `compact`. Reply text effects must be
non-whitespace UTF-8 within 32 KiB. The host verifies provider and trust before calling and before accepting replies.

| Point | Input fields | Reply fields and effect |
| --- | --- | --- |
| `on_input` | `text`, `steered` | `text` appends an `override` targeting the user node. |
| `pre_request` | `step` (1-based) | `inject` appends an `inject` node before projection. |
| `prepare_tool_args` | `tool`, `args` | `args` replaces arguments for the next rewrite or schema check. |
| `post_tool` | `tool`, `args`, `content`, `is_error` | `ui_details` merges under `ui_details.plugins[plugin_id]`. |
| `on_yield` | `text` | `flow` (`continue`/`park`/`finish`) and `inject` after a call-free generation. |
| `after_tools` | `results` (`[{tool, call_id, content, is_error}]`) | `flow` and `inject` after a tool batch settles. |
| `park` | `turn_key` | `{}`. Notifies after a driver park commits. |
| `after_run` | `status` (`done`/`failed`/`interrupted`/`aborted`) | `{}`. Terminal notification once per driven run. |
| `compact` | `messages` (`[{kind, text}]`) | `summary` proposes compaction checkpoint text. |

On `on_yield` and `after_tools`, the first eligible `flow` wins and obeys phase and budget rules. A failed or revoked argument rewrite
refuses the tool call. Hooks and tools refresh at step boundaries while pending calls keep their pinned bindings.

### Tool Gates and Receipts

The executor runs rewrites, validates schema constraints and freezes `final_args_json`. Declarative and executable guard votes merge as
`deny > ask_human > allow` (failures deny). Approvals bind principal, tool, frozen arguments, run, epoch and effective policy.

Before recording `exec(intent)` and launching side effects, the kernel rechecks ownership, branch head and authorization. Local file
writers hold their path lock from intent through file-image capture. Concurrent tool results commit as each call settles, and
`project()` orders each consecutive `ToolResult` group by its owning generation's call order (metadata nodes do not split groups, and
rule reminders stay with their result).

### Driver Decisions and Subtasks

An alternate driver pins at run start and falls back to Core on failure, illegal directive or lost trust. `DriverInput` provides `phase`
(`ready`, `tools_pending`, `model_complete`), `pending_tools`, `model_calls_left`, `tool_calls_left`, `subtasks_left` and `depth` (0 for
root).

| Kind | Additional field | Effect |
| --- | --- | --- |
| `call_model` | | Project branch and call the model. |
| `run_tools` | | Settle the committed pending tool batch (required when pending). |
| `park` | | Hold an interactive root run for more input (`resume_turn_key`). |
| `await_user` | `question` (<= 4 KiB) | Append question and finish run. |
| `spawn_subtask` | `prompt` (<= 16 KiB) | Run a child on a fresh branch in the same session. |
| `finish` | | End turn after settling queued steer. |

A run tree shares a budget of 32 subtasks and max depth 4. Model and tool calls are unbounded unless `--max-model-calls` or
`--max-tool-calls` is set (tool batches charge as a unit, on exhaustion, pending calls deny and the root gets one tool-free handoff
step). Driver parks expose `resume_turn_key` for `Steer`. Subtasks inherit lineage principals, strictest guard votes, session guards and
cancellation, cannot use session mounts or sandbox elevation, forward pending approvals to the parent, and join via an `inject` node
carrying `subtask_branch` and `status`.

### Handoff Checkpoints and Side Requests

- **Manual `Compact` and `handoff_member`**: Writes a handoff checkpoint on an idle branch with settled tools. A `compact` hook answers
  first (up to 256 messages / 32 KiB). Otherwise the current model writes a seven-heading note (`disable_tool_calls`, `ephemeral_store`,
  <= 32 KiB). `handoff_member` atomically commits model switch, checkpoint and optional follow-up prompt on an idle member. Checkpoints
  record `covered_through`, `author`, `gen_id`, `before`, `after` and `refs.last_user`.
- **Overflow fallback and team state**: On overflow during team `Compact`, in-run overflow recovery or `handoff_member` (or format
  rejection on `handoff_member`), the kernel builds a deterministic seven-section fallback (`author: { "fallback": kind }`). Transient
  `503`, network and quota errors return unchanged. Team checkpoints append a read-only `## Team state` block.
- **Automatic handoff**: Root runs check context at safe step boundaries before adopting steer or posts. At the effective line, the run
  writes a checkpoint (keeping tool results whole below the hard line, or capping each at 16 KiB at/above it or with unknown windows).
  Failed handoffs emit `Error(code: "handoff")`. Exceeding the hard line fails with `context_full`. Explicit `context_overflow` triggers
  one bounded handoff with fallback and retries once. Closed runs persist `run.reason`.
- **Side requests**: Handoff notes and generated titles run through `side_request`, which holds and settles team token budgets, takes a
  stream (never a lane), writes a `generation` row and emits no `UsageUpdated`. Team title generation runs only when a stream is free
  and uncontested.

## 7. Plugin Data

Live state, records, user documents and UI audits live in `<data-dir>/plugin_store.sqlite` (separate WAL database, one writer, read-only
readers), bound to the registered plugin ID and scoped to `user` or the SHA-256 of the canonical workspace path.

- **Live state and records**: `live_state` upserts by `(scope, entity)` up to 512 KiB with monotonic `live_state_seq`. Records append in
  batches up to 64 KiB per value, prune oldest entries per plugin (default 50,000 rows, 64 MiB, 30 days) and page up to 500 entries per
  cursor.
- **Documents**: Workspace documents live at `<workspace>/.vf/plugins/<id>/<collection>/<key>.json` (symlinks and credentials rejected,
  collection locked, atomic replace). User documents live in `plugin_doc` (up to 256 KiB each, revision CAS starting at 1, tombstones on
  delete). Services must declare collections in `capabilities.docs` before calling `docs.get`, `docs.list`, `docs.put` or `docs.delete`.
  `docs.list` pages by primary-key range with a byte cap. `docs.batch` applies 1 to 64 distinct user-scope keys (up to 1 MiB) in one
  immediate transaction, rolling back on stale revisions.
- **Branch and session state**: With `state = true`, tools and eligible hooks (`on_input`, `pre_request`, `prepare_tool_args`,
  `post_tool`, `on_yield`, `after_tools`) receive `{branch, session}` and may return `state_patch` (`set`/`delete`, keys 1-128 UTF-8
  bytes, 32 KiB max per plugin per scope). Commits merge disjoint keys in one SQLite write transaction and reject conflicts
  (`state_conflict`) or oversize (`state_limit`).
- **Session `backend_task`**: Process plugins declaring `tasks = ["vf.image"]` return a `backend_task` with 1 to 16 items (`display` <=
  1 KiB exposed verbatim as pending `meta.provenance`, provenance <= 256 KiB/item, task <= 4 MiB, service result <= 256 KiB). Items run
  sequentially with 53-bit seeds, checkpointed job IDs for crash resume, `user_only` blob storage and `summary.task = {total, done,
  cancelled, error?}`. The capability also enables `vf.image.catalog` (with `loras_complete` flag), `vf.image.plan` and `blobs.pin`.
- **Global `plugin_task`**: Global pages start `costly` tools without a session via `POST /v1/plugins/{plugin}/tasks` (`{op_id, tool,
  args}`) and cancel via `POST /v1/plugins/{plugin}/tasks/{task_id}/cancel` (`{}` or `{"slot_id"}`). Each plugin allows 1 running and 8
  queued tasks across processes (`429` when full), coordinated by `plugin-tasks/{plugin}.lock`. Unconfirmed submits retain input hashes
  until a job ID or terminal state arrives, remote jobs time out after 12 missed polls, and dead-owner recovery keeps `job_id` only on the same image endpoint (clearing it on endpoint switch).

## 8. Plugin Services

Global plugins load from `$VESPERFORGE_HOME/plugins/<id>/plugin.toml` as `UserGlobal` and take precedence over workspace plugins of the
same ID. Workspace plugins cannot declare `user` collections or bind `docs.user.*`. `Mod+,` is reserved for Settings.

- **Lifecycle**: `[service]` shares one persistent process per `(plugin_id, content_hash, scope)` (JS services reuse one QuickJS VM via
  `service(frame)` and `host.send(JSON.stringify(frame))`). `autostart = true` launches at startup or workspace open, else on first use
  (`health_interval_ms = 15000`, `graceful_stop_ms = 3000`, 5 crashes in 60 s isolate). Messages: `service.init`, `service.ping`
  (`{"ok": true}`), `tool.call` (`{name, args, caller, session_uid}`) and `service.shutdown`. Page calls send `caller: "ui"`
  (`session_uid: null`) and model calls send `caller: "agent"`.
- **Device actuation**: Tools declaring `actuate` and `confirm_domains` are hidden from all team presets (direct calls return `Denied by
  policy (a team run cannot control devices)`). Solo `ask` and `sandbox-auto` require approval, `full-access` runs ordinary calls
  directly, and listed domains, conflicting targets or missing targets require approval in every mode.
- **Views, patches and settings**: Open views receive volatile patches up to 20 Hz (`user_docs`, `media_receipts`, `task_receipts`,
  `receipt_appended`) and in-memory `active_tasks` coalesced at 50 ms. `ui-call` records an audit `op_id`, returns `409` on
  confirmation, returns `422` for `costly` tools, supports `ui_only = true` and returns up to 64 KiB `undo` descriptors. `GET/POST
  /v1/settings` manages defaults, global plugins and redacted MCP status, and `POST /v1/plugins/{plugin}/reload` reloads packages.
- **Receipts and hot/cold metadata**: Attachment summaries (<= 1 KiB) live in `summary_json` apart from full `meta_json`. Workers use
  `receipts.list` (2 MiB page cap, `next = {before_ms, before_node_id, after_slot}` or `before_task_id`, optional `summary: true`,
  `include_global: true`, `with_attachments=true` filtered before pagination, and `pinned_only=true` matching caller-pinned slots),
  `receipts.lookup` (8 MiB service frame) and `receipts.delete_attachments` (1-64 atomic selectors, rejecting caller-pinned slots).
- **Network broker**: Accepts `net.http`, `net.ws_open`, `net.ws_send` and `net.ws_close`, emits `net.ws_event`, verifies declared
  endpoint and port, pins the resolved DNS address and disables redirects.
- **Built-in reference packages**: Reference plugin packages under `plugins/` exercise global tasks, user document batches, persistent
  services and device confirmation flows through these host APIs.

## 9. Sandbox Backends, Permissions and Worktrees

### OS Sandbox and Policy Tightening

Core owns `SandboxPolicy` (`ReadOnly`, `WorkspaceWrite`, `DangerFullAccess`, writable roots, denied reads, `allow_network`) and its
monotonic `tighten()`. `effective_run_policy` narrows the host ceiling by the run preset or mode and binds built-in tools, CLI tools,
services and plugin processes. Published plugins record their build boundary so approvals never carry across wider boundaries.

Shipped binaries use macOS Seatbelt or Linux Landlock/seccomp. Embedding Rust hosts can register `ProviderBackend::new(kind, provider)`
(`container`, `ssh`, `vm`). Providers map paths, enforce policy and reap all helpers before exit. Exit `125` is reserved for runner
failures and never retries or falls back. Core kills process groups only while owning the group leader.

**Shared workspace writes**. Across harness processes, writable tool calls (every class except built-in reads) take an exclusive OS lock
on the workspace root plus shared locks on each ancestor top-down after approval and before intent. A batch holds the lease across
consecutive writes and releases it before approvals, sandbox exceptions, subtasks or model steps.

**Built-in file tools**. `read`, `glob` and `grep` reject paths escaping the workspace through `..` or symlinks and skip denied paths.
`read` returns at most 500 lines / 32 KiB without `limit` (64 KiB with `limit`). `glob`/`grep` use tracked and unignored Git files when
in Git, return UTF-8 byte order and cap pages at 32 KiB (64 KiB with limit). Built-in `write`/`edit` record `meta.ui_details` (reusing
rollback before-images in-workspace, or `O_NOFOLLOW`/`O_NONBLOCK` 64 KiB reads outside).

### Permission Modes and Session Approvals

Launch flag `--permission-mode` (`plan`, `ask`, `sandbox-auto`, `full-access`, default `sandbox-auto`) sets the default mode. `POST
/v1/sessions/{session}/permissions` switches a fine-grained session persistently and broadcasts a `session_meta` `DocPatch`. Hosts
without an OS sandbox (`sandbox_available: false`) report and run `sandbox-auto` as `ask`.

- **`plan`**: Read-only, no-network boundary (`GIT_OPTIONAL_LOCKS=0`), denies writes, plugins, MCP and team tools, rejects
  `allow_session`, saves prior mode in `session.pre_plan_mode` and records `meta.policy_blocked = "plan"` on denials.
- **`ask`**: Prompts on writes, commands, MCP and plugin calls.
- **`sandbox-auto`**: Workspace-write, no-network boundary. Core guard allows `bash`, `core.jobs` and workspace `edit`/`write` outside
  control directories (`.git`, `.vf`, `.agents`, `.claude`, `.github`, `.husky`, `.vesperforge`) and outside any `.mcp.json` path
  (checked lexically and canonically). Writes to control directories, external paths, team tools, cross-session tools, plugins and MCP
  ask a person.
- **`full-access`**: Allows non-restricted calls without prompting (listed device confirmation domains still ask).
- **Session approvals (`allow_session`)**: In-memory per `(session_uid, canonical workspace, sandbox policy)`. `bash` rules require
  `parse_safe_simple_argv` in `builtin/guard.rs` (bare program, literal args, no shell syntax, config/build flags, interpreters or
  destructive tools). `edit`/`write` remembers the real parent dir below root (or the exact root file) and never control paths. MCP
  remembers exact `mcp:<name>`, while `memory_write`, cross-session tools and workspace plugins never grant rules. `DELETE
  /v1/sessions/{session}/approvals/{id}` and `POST .../restore` manage rules.

### Sandbox Denial and Single-Use Elevation Rules

The kernel reports structured denials in `ui_details.sandbox` (`policy_denied` with `policy`, `denials[]` and optional `grant`, or
`sandbox_failure` with `unavailable`/`policy_invalid`/`runner_crashed`). Clients never classify stderr text.

1. `protected` and every grant path are evaluated against both lexical and canonical forms (`resolve_existing_or_lexical`). A target
   under `denied_read_paths` (`~/.ssh`, `~/.aws`, `~/.gnupg` plus additions) is `protected`.
2. File exceptions (`read`, `write`, `edit`) require the target path to match the call's frozen `path` argument (`target == hinted`), so
   untrusted child diagnostics cannot grant access. A write grant covers the parent directory of the refused file and is refused for
   `/`, system roots, `$HOME`, the workspace root or any ancestor, or any path overlapping `denied_read_paths`. Filesystem denials
   without fixed `access` (such as advisory `bash` stderr) never yield a write grant.
3. `grant.fingerprint` binds principal, call node, frozen arguments, grant, `run_id`, `epoch` and policy revision. Grants are
   single-use, never mutate `SandboxPolicy`, and still pass `prepare_tool_args` and `tool_guard`.
4. `read-only` sessions never offer a write grant.

### Session Worktrees and Workspace Diffs

`POST /v1/sessions` with `worktree: true` creates an isolated copy under `worktrees/<session>` via `kernel/workspace_git.rs`.
`GET/DELETE /v1/sessions/{session}/worktree` inspects or removes it (`409 run_active` while live), and `POST .../worktree/apply` merges
its patch into `source_workspace` with strict header path checks, clean-target checks and `git apply --check` (`409` on conflict,
`dry_run: true` supported). Archiving removes a clean worktree and keeps a dirty one.

`GET /v1/sessions/{session}/diff` returns read-only `GitDiffView` (no index lock, <= 400 lines/file, <= 512 KiB total, `file_hashes`
SHA-256 per path, `can_revert`, `workspace_busy`).

`POST .../diff/revert-hunk` (`scope: "file" | "hunk"`) runs under the workspace write lease and file lock, refuses `409
rollback_active`, rejects traversal and `.git` paths, checks `git apply --reverse --check`, requires `confirm_irreversible` above 4 MiB,
and keeps a 60 s undo snapshot (`POST .../diff/undo-revert`, `409 file_changed`/`undo_expired`). Under
`WorkspaceWrite`, macOS Seatbelt protects `.git` from unlink/rename and blocks writes to `.git/{config,config.lock,hooks,info}`, while
host Git commands neutralize `filter.*`/`diff.*` via `GIT_CONFIG_COUNT` and pin `GIT_WORK_TREE`.

## 10. Agent Teams

### Team Presets, Admission and Member Line

A team fixes one immutable `team.preset` (`read-only`, `workspace-write` default, or host-enabled `full-access`) for all members
including the lead, narrowing the host ceiling. Team runs never wait for human approvals or sandbox elevation (`ask` counts as `deny`),
and plugins built under a wider boundary stay hidden.

- **`admit_write` vs `admit_member_context_write`**: Every direct person or host mutation (prompts, steer, cancel, non-context config,
  approvals, forks, head moves, rollbacks, retries) checks `team::admit_write` and rejects team members with `409 member_session`. Three
  branch-local controls pass `team::admit_member_context_write` on `main` of an active member in an unarchived team:
  `SetConfig(context)`, `SelectModel` (emits `member_model`) and manual `Compact` (emits `team_handoff`).
- **Member line**: Members keep a single `main` branch, reject subtask spawns and rollbacks, and fall back to the Core driver if an
  alternate driver asks to park. Team members share the lead's project memory and system prompt prefix, receiving their identity in a
  first-turn system reminder.

### Isolated Member Copies and Patch Merge

`start_member(copy: true)` calls `prepare_copy` under the shared root's write lease before the member DB transaction. In Git repos it
creates a detached `git worktree` committing uncommitted and untracked files (<= 256 MiB untracked) as its base without touching the
main worktree, outside Git it clones via APFS `clonefile(2)` or copies trees <= 256 MiB (`copy_too_large`). Failures clean up without
falling back to the shared root, and removal never runs `git worktree prune`.

`export_patch` diffs against the base using a scratch index (`git read-tree`, no stat cache). The lead inspects patches via
`member_diff` (paged, no write lease) or HTTP `GET /v1/teams/{team}/members/{session}/patch`. `POST .../apply-patch` applies the patch
to the shared workspace under its write lease with header validation, clean-target checks and `git apply --check` (`409` on conflict,
zero partial writes, optional `dry_run: true`).

### Budgets, Mail Delivery and Lifecycle

- **Budgets (`team.budget`)**: Optional `concurrency` (lanes held during model steps and leased tool execution), `tokens` (estimated
  hold settled against `generation` rows) and `wakes` (member-to-member wakes since last human post, human posts and system replies
  reset/skip the count). `--streams N` fairly shares concurrent model steps across teams.
- **Two-phase mail delivery**: Core `send` writes `message`, per-member `delivery` rows (`everyone` freezes active unarchived roster),
  `team.seq` and `team_mail` in the receipt transaction. Recipients adopt waiting posts in a second transaction as `inject` (or `user`
  for human posts), flipping `delivery` to `picked_up` exactly once. Idle recipients wake automatically, busy ones adopt before their
  next step, and runs never finish with waiting mail.
- **Waits and anti-loop guards**: `wait_for(message)` parks until a reply arrives. If an awaited recipient finishes without replying, or
  a sender fails/stops/hits budget before waiting, the kernel commits a system reply. Duplicate sends to the same target since the last
  inbound message and consecutive user reports without `needs_reply` are rejected, two consecutive failed `send` batches end the run as
  `done`.
- **Views and commands**: `GET /v1/teams/{team}` and `GET /v1/teams/{team}/events?after=seq` (250 ms pulses, `wave_started_ms`, cached
  diff counts, grouped `speed` totals) expose the main feed (human posts, stops, failures, retirements) and activity feed (inter-member
  posts, handoffs). `CreateTeam` (`POST /v1/teams`), `Post` (`message_blob` attachments), `StopMembers`, `POST
  .../members/{member}/retire` and `retire_member(apply_first)` manage runs.
- **Atomic team archive**: Archiving or restoring the lead atomically updates the whole team (`409` if live runs or unapplied patches
  exist unless `force`), stops jobs, removes copies on archive and rebuilds clean copies on restore.
- **Cross-team posts**: Only another team's lead may be targeted. Model cross-team `send` enforces authority tier and same-workspace
  rules first (`ReadOnly` denied, `WorkspaceWrite` requires same canonical workspace and target <= `WorkspaceWrite`), checks
  `SetExternalInbox {team, enabled}`, enforces `MAX_SESSION_SEND_HOPS = 1` anchored on the last human turn, and charges target
  `team.wakes`.

## 11. Session Kernel, Front Ends and Desktop Shell

### Portable Archives and `copy_path`

`kernel.export_session` and `kernel.import_session` (Rust API only) export an idle session to `.vfsess` v1 (`VFSESS\0\x01`,
little-endian `u64` manifest length, <= 16 MiB JSON manifest, sorted SHA3-256 blobs, 32-byte SHA3-256 checksum, limits: 512 MiB total,
100,000 rows). Exports convert execution, rollback and model selection records to inert history, imports validate graph and hashes in
one transaction without creating workspace files or live grants.

`copy_path` (`CopyPath {addr, op, node, cwd}`) copies a committed path (including a member's) from root to `node` into a new
fine-grained session in one transaction while the source may still run. The copy shares blobs by hash and carries history only (no runs,
approvals, grants, rollbacks, team membership, inbox, session state or model selection).

### Kernel Surface, Modes and Local Daemon

`SessionKernel` holds no transport handle. `crates/vf-harness/tests/architecture.rs` enforces that `src/kernel/` and `src/ext/` never
reference `src/front/` or HTTP crates, `vf-harness-proto` has no transport words, children never inherit stdio, `Secret` is
non-printable/non-serializable and zeroizes on drop, and tests use deterministic virtual clocks.

| Kernel surface | Contract |
| --- | --- |
| `open(cwd, host)` | Publishes host overlay (`Origin::Session`), then creates session and `main`. Failed injection leaves no row. |
| `attach(addr, host)` | Republishes overlay and records changed injection as a `config` node when idle. |
| `dispatch(KernelCommand)` | Applies branch, recovery, plugin, layout, `Compact` and `FileRollback` commands with `op_id` idempotency. |
| `subscribe(addr, cursor)` | Replays durable `change_log` events after `cursor`, then streams live volatile events (`seq = None`). |
| `snapshot(addr)` | Committed path, active run, `wait_for` edges (`user`/`approval`/`question`/`join`), `branch_map`, `failure`, `turn_summaries`, `permissions`, `usage`, `session_speed`. |

- **One binary, four modes**: `serve` (HTTP/SSE, `/blob/{hash}`, `/recovery`), `acp` (stdio JSON-RPC 2.0), `run [PROMPT]` (headless
  single prompt, `--resume`/`--continue`, `--format json`, `--max-turns`, `--timeout`, exit codes `0` done, `1` failed, `2` bad input,
  `3` approval denied, `4` max turns, `5` stopped/head moved, `124` timeout, `130`/`143` signals) and `js-worker`.
- **Local daemon**: Compatible `run` and `acp` clients forward to an active `serve` over `$DATA_DIR/locks/daemon.sock` (mode `0600`,
  falling back to `daemon.sock.path` under `/tmp` if path length requires), sharing the kernel and `--streams` budget. Mismatched
  options, version, `VF_HARNESS_API_KEY` or > 512 KiB/non-UTF-8 env run in-process with a stderr note. Disconnecting cancels the turn
  (`daemon_disconnected` exits `1`).
- **Peer recovery and shutdown**: Active subscriptions poll peer locks every 500 ms to recover crashed peer runs (`reason: "crashed"`).
  Graceful shutdown rejects new runs, seals active runs as `interrupted`, cancels chat image tasks (keeping global tasks), sends
  `SIGTERM` then `SIGKILL` after 250 ms to job/plugin groups, closes MCP stdin, saves the search index and checkpoints WAL.
- **Host interaction matrix**:

| Entry | Approvals | Questions | Sandbox elevation | Background jobs | Full-access teams |
| --- | --- | --- | --- | --- | --- |
| Web prompt, steer or job wake | Yes | Yes | Yes | Yes | Yes |
| ACP prompt | Yes | No | No | No | No |
| Headless `run` | No | No | No | No | No |
| Team member or mail wake | No | No | No | Writable preset | No |
| Subtask | Inherits parent | No | No | No | No |
| Tool retry or plugin UI action | Retry inherits host | No | Retry inherits host | No | No |

### Background Jobs, Memory and Search

- **`core.jobs` execution**: `job_start`, `job_wait`, `job_stop` and `job_list` run in interactive solo sessions and writable team runs
  (`process_group(0)`, `stdin = null`, max 4 running/session, refused in `plan`, read-only, subtasks and external providers). Foreground
  `bash` and background jobs stream volatile `ExecOutputDelta` (80 ms coalesce, 4 KiB/32-line flush, 8 KiB max chunk).
- **Job persistence, cleanup and wakes**: Active jobs keep a 200-line/32 KiB ring and persist 50 lines/8 KiB to `background_job` on exit
  (`JobUpdated`). Stop routes are `POST /v1/sessions/{session}/jobs/{job_id}/stop` and `POST /v1/sessions/{session}/jobs/stop`. Startup
  marks dead-owner rows `lost` and verifies `pgid > 1`, UID and start identity before `SIGTERM`/250 ms/`SIGKILL`. Solo exits commit a
  `User` wake (`meta.job_wake`, 10-line/2 KiB tail) when idle, not in `plan`, call still on branch, and under 3 consecutive wakes
  without human input.
- **Rules and project memory**: Requests include workspace root `AGENTS.md` (or `CLAUDE.md`) as a system message, and subdirectory rule
  files join the first matching `read`/`edit`/`write` result in `<system-reminder>` (<= 32 KiB each, preserved across compaction).
  `<project-memory>` snapshots write-once into `session_kv` (`core.memory`) before the first model step so mid-session memory edits
  never invalidate the prompt KV cache.
- **Search (`memory-indexer`)**: `GET /v1/search?q=&limit=&session=&include_archived=` queries an in-memory hybrid index (exact, pinyin,
  prefix, substring, fuzzy) over titles (1.6x weight) and `user`/`assistant`/`summary`/`compaction` text (<= 64 KiB/node). Searches rank
  under the index lock, verify branch reachability on the read pool, and highlight under the index lock. Checkpoints (`search.idx`,
  `search.watermark.json`) flush every 64 changes or 30 s and rebuild automatically on mismatch.

### Core HTTP and SSE Subsystems

`crates/vf-harness/tests/web_contract.rs` verifies every route/method in both directions and checks `405 Allow` and `404` responses.
`turn_key = "branch_summary"` is reserved (`400`).

| Subsystem / Route | Contract & Key Invariants |
| --- | --- |
| `GET /v1/sessions`, `PATCH /v1/sessions/{s}` | Paginated `{sessions, archived_count, next?}` sorted by branch activity (teams appear once as lead). `PATCH` checks `expected_meta_rev` (`session_meta_stale`), `run_active` and `member_session`, `cwd` updates require an empty unarchived solo single-branch session. |
| `validate_workspace`, `GET /v1/fs/dirs` | Rejects `/`, `$HOME`, `data_dir` overlap, `$VESPERFORGE_HOME` and `{state,models,cache,logs}` (`409 workspace_overlap`). `/fs/dirs` lists direct subdirs (`selectable: false` for ancestors, no `stat`/`realpath` on children, `1..=50` cap). |
| `GET .../skills`, `GET .../files?q=` | Lists `SKILL.md` under `.agents`, `.claude`, `.vf`. `/files` uses `git ls-files` in Git or bounded walk, excludes symlinks leaving workspace, returns up to 100 ranked paths. |
| `POST .../context/probe` | Estimates prompt cache reuse (`head?`, `handoff?`, 16 KiB body, max 8 concurrent/`429`) via upstream `/vf/v1/cache/probe`. Degrades to `status: "unknown"`. |
| `POST .../btw`, `KeepBtw` | Side question stream (`BtwFrame`, 64 KiB body, max 4 concurrent/`429`, `disable_tool_calls`, `ephemeral_store`, anchored at nearest complete turn boundary, zero DB writes). `KeepBtw` forks a `btw-*` branch without moving any head. |
| `POST .../review`, `GET .../review`, `POST .../cancel`, `PATCH .../findings/{id}` | Clean-context diff review (16 KiB body, max 2 concurrent/`429`, `409` if running/rollback/review active, 192 KiB diff budget, max 6 steps, read-only `read`/`bash` 15s + `report_finding` <= 64 findings, `review_updated` SSE, stored in `branch_review*`). |
| `GET /v1/models`, `POST /v1/models/{id}/{warm,evict}` | Refreshes upstream `/models` (`reachable`, `wired_limit_bytes`, `models_dir`, `endpoint`, loopback `config_path`). `warm`/`evict` call upstream `/vf/v1/models/{id}/{load,unload?drain=true}` (`200 unsupported` or `502 failed`). |
| `GET .../tree`, `.../tree/preview`, `POST .../tree/navigate` | Solo-only (`409 member_session`). Returns causal `SessionTreeView` (<= 500 turns), read-only LCA/conflict preview, and `rewind_in_place`/`fork_branch` with optional `rollback.rs` file restore and async `branch_summary` run. |
| `PUT .../nodes/{n}/label` | Sets/clears 64-char bookmark in `node_label`, emitting `DocPatch` and `TreeUpdated` (`409 member_session`). |
| `GET .../turns/{id}`, `GET .../nodes/{n}/raw` | `TurnDetailView` (<= 2 MiB inline output, reconstructed historical file diffs from `assetpack`, read-only on members). `/raw` streams untruncated UTF-8 `text/plain` `node.body`. Snapshots truncate inline `ToolResult` > 4 KiB (`PayloadMode::Full` for `acp`/`run`). |
| `update_plan`, `ask_user`, `set_title`, `history`, `core.session` | `update_plan` (<= 24 items, `PlanUpdated`). `ask_user` (2-4 options, solo interactive only, `AnswerUser`, returns `ASK_USER_UNAVAILABLE` without question cards). `set_title` + 3-turn `TitleGenerator` (<= 80 chars, never overwrites user titles). `history` (path-only, 8 KiB). `session_{list,read,send,archive}` (`24 KiB` read, `32 KiB` send, `MAX_SESSION_SEND_HOPS = 1`, `serve`-only). |
| `RunProgress` & timing | Volatile stages (`loading_weights`, `prefilling`, `decoding`, `running_tool`), `X-Vesperforge-Progress: 1`, 250 ms `/models/{id}` load poll. Persists `ttft_ms`, `prefill_*`, `decode_*` and `SpeedTotals` (`session_speed`), preferring backend `vf_timings`. Assistant nodes record `meta.finish_reason`. |

### ACP and MCP Integration

- **ACP**: `configOptions` lists pinned `--model` IDs and exact model efforts (changing model resets `thought_level` to `auto`, `auto`
  leaves effort unset, `model_config_unavailable` if saved selection is no longer valid). `promptCapabilities.image` is true
  (PNG/JPEG/WebP/GIF base64 stored as blobs). Turn usage sums root and subtasks while context usage tracks root's last step.
- **MCP**: `serve` and `acp` read `$VESPERFORGE_HOME/mcp.json` (or `--mcp-config`, exiting `2` if invalid) and never read workspace
  `.mcp.json`. Global `mcpServers` merge with workspace overrides (`disabled: true` disables). Stdio servers run in their own process
  group with credentials stripped, 16 MiB line cap, 4 KiB scrubbed stderr tail and 15 s discovery timeout. HTTP servers have 30 s
  discovery (ACP Streamable HTTP: 30 s init/list, 5 s initialized, 60 s discovery, 900 s call). Tools register as
  `mcp__<server>__<tool>` and scrub credentials and session IDs.

### Native Desktop Shell (`vf-desktop`)

On Apple silicon, `vf-desktop` drives `vf-gpui` and `vf-web` directly via `winit`, `CAMetalLayer`, `objc2-metal` and `CoreText` with
zero WebView and zero `wgpu`. It embeds bundle ID `dev.vesperforge.desktop` to isolate its Metal shader cache from the inference engine,
suspends its event loop when `next_timer_ms` is absent, and builds with `--profile desktop-release`.

For local coexistence, `vf-desktop` probes `<data_dir>/locks/daemon.lock` and reads `0600` `locks/serve.json` (or spawns
`vesperforge-harness serve --service`) so desktop and Web clients share one `SessionKernel` over HTTP/1.1 and SSE (resuming via
`Last-Event-ID`) without concurrent SQLite writers. Native input uses pure Rust `TextEditState` with CJK IME `NSTextInputClient` and
two-plane Metal `DomAnchor` compositing.

Media, files, tokens and notifications use `ImageIO`, `NSPasteboard`, native panels, `Security.framework` Keychain and `.app`-guarded
`UNUserNotificationCenter`. Multiple windows share one `MetalContext` while isolating per-window `CAMetalLayer`, glyph atlas, `VfWebApp`
and SSE streams. `vesperforge://` deep links (`session`, `team`, `open`, `new`, no `worktree` key) enforce default-deny validation with
zero desktop FS I/O and require a 15 s in-window confirmation toast before opening unmatched paths or creating sessions.

## 12. Distribution and Source Builds

Starting with v0.0.56, `brew install vesperforge` installs the harness and inference binaries together on Apple silicon with macOS 26.2
or newer. You can also download `vesperforge-<version>-aarch64-apple-darwin.tar.gz` and its `.tar.gz.sha256` from the GitHub release,
verify with `shasum -a 256 -c`, unpack and run `bin/vesperforge-harness`. The executable embeds the Web client and runs independently of
the MLX libraries.

```sh
bin/vesperforge-harness --version
bin/vesperforge-harness serve --base-url http://127.0.0.1:8080/v1 --model default
```

The default listen address is `127.0.0.1:7878`. Set `VF_HARNESS_TOKEN` for a non-loopback listener (`Authorization: Bearer <token>`).
The browser sign-in form sets an `HttpOnly`, `SameSite=Strict` cookie (up to 128 sessions, 1-hour TTL, cleared on restart). Without a
token, `serve` accepts loopback connections only.

Snapshots set `can_sign_out: true` for cookie sessions. `POST /auth/logout?app=true` revokes the current session and closes its streams.
On `/recovery`, **Sign out** revokes the current session and **Revoke all sessions** revokes every browser session while keeping
workspaces, history, Bearer access and surface asset tickets.

`--web-dir DIR` serves client assets live from disk. Without it, `embed-web` builds serve bundled assets with content ETags. Every build
serves `/recovery` behind the same auth guard without Wasm.

### Source Development and Standalone Builds

```sh
cargo build -p vf-harness --release --locked
rustup target add wasm32-unknown-unknown
cargo build --manifest-path web/Cargo.toml -p vf-web --target wasm32-unknown-unknown --release --locked
wasm-bindgen --target web --out-dir web/pkg web/target/wasm32-unknown-unknown/release/vf_web.wasm
target/release/vesperforge-harness serve --base-url http://127.0.0.1:8080/v1 --model default --web-dir web
```

To build a standalone `embed-web` executable, stage the allowlisted browser files with `tools/release.sh stage-harness-web`:

```sh
assets=$(mktemp -d)
wasm-bindgen --target web --remove-name-section --remove-producers-section --out-dir "$assets/bindgen" \
  web/target/wasm32-unknown-unknown/release/vf_web.wasm
tools/release.sh stage-harness-web "$assets/bindgen" "$assets/stage"
MACOSX_DEPLOYMENT_TARGET=26.2 VF_HARNESS_EMBED_WEB_DIR="$assets/stage" \
  cargo build -p vf-harness --bin vesperforge-harness --features embed-web --release --locked
```

Run the browser E2E checks with Node 24 and headless Chromium (add `--web-dir web` to test from checkout):

```sh
node tools/harness_web_e2e.mjs --harness-bin target/release/vesperforge-harness
node web/harness_slash_e2e.mjs --harness-bin target/release/vesperforge-harness
node tools/harness_interaction_e2e.mjs --harness-bin target/release/vesperforge-harness
```
