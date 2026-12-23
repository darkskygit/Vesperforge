# Vesperforge Native Harness Architecture

## 1. Kernel and Extension Boundaries

The harness owns session history, tool execution and approvals. The configured model backend
executes inference and manages its caches. The browser and ACP front ends translate between their
protocols and kernel commands and events.

1. The registry gives built-in contributions the `Origin::Core` identity. Core supplies the default
   driver, tools, approval guard and static `core.instructions` system prompt section. The kernel
   owns the executor and checks every requested action, including actions from the Core driver.
2. A plugin process answers host requests on stdio. The host owns SQLite, locks, identities,
   approvals and the commit of accepted text, state or display effects. ACP MCP session tools
   are host contributions with a separate transport and lifecycle.
3. Hooks run at decision and commit boundaries. Token streaming, keyboard input and rendering do
   not call plugin processes. The browser evaluates declarative view interactions locally.

## 2. Workspace Layout and Process Topology

The harness builds independently of the inference engine. The excluded browser Wasm workspace
keeps its build profile and lockfile separate from server builds.

```text
Vesperforge/
├── Cargo.toml                  # members = [".", "crates/vf-cli", "crates/vf-serve", "crates/vf-harness-proto", "crates/vf-harness"]
│                               # default-members = [".", "crates/vf-cli"]
│                               # exclude = ["web"]
├── crates/
│   ├── vf-cli/                 # Inference binary `vesperforge` (includes serve by default)
│   ├── vf-serve/               # Inference daemon library (uses bundled rusqlite 0.39)
│   ├── vf-harness-proto/       # Zero-IO shared DTOs, commands, JSON-RPC frames, ViewSpec validator, bounded evaluator, declarative theme evaluation with web/assets/theme-tokens.json embedded at compile time
│   └── vf-harness/             # One binary `vesperforge-harness` (serve, acp, run, js-worker), zero dependency on root `vesperforge`
│       └── src/
│           ├── kernel/         # Ring 0: SQLite/assetpack, immutable node tree, run fencing, steer queue, approvals, instance locks
│           ├── ext/            # Registry, session overlays, plugin carriers, guards, hooks and drivers
│           ├── builtin/        # Core tools, approval guard, driver and model adapter
│           ├── sandbox/        # SandboxPolicy and SandboxBackend seam
│           └── front/
│               ├── web/        # HTTP POST commands, Server-Sent Events, /blob/{hash}, static /recovery
│               └── acp/        # Agent Client Protocol over stdio JSON-RPC 2.0
└── web/                        # Excluded Wasm sub-workspace (`vf-gpui`, `vf-web`)
```

The harness can use a running `vesperforge serve` over loopback HTTP `/v1/responses`, keeping
model weights and inference scheduling in the daemon. A host fixes the endpoint, credentials and
protocol (`responses`, `chat`, `anthropic` or `gemini`) at startup. `--base-url` defaults to
`http://127.0.0.1:8080/v1`, `--data-dir` defaults to `$VESPERFORGE_HOME/state/harness` (or
`~/.vesperforge/state/harness`), and `--default-workspace` defaults to `$VESPERFORGE_HOME/workspace`
(or `~/.vesperforge/workspace`). Both `serve` and `acp` accept zero or more `--model` flags on the
same endpoint. Passing `--model` pins the selectable IDs in input order, with the first ID as the
default and duplicates removed. Omitting `--model` starts in dynamic catalog mode, where
`GET {base_url}/models` populates public chat model IDs and selects the first `loaded` chat model
(or the first chat entry) as default. Starting a run while the dynamic catalog is empty returns HTTP 409
with `no_model_available`. The kernel projects history and tool definitions into a model request,
stores continuation state and records usage. The host adapter uses `llm_adapter` to encode requests
and decode streams, and owns the provider HTTP client and credentials. Plugin processes receive
only their documented point inputs.

For Responses and Chat Completions endpoints, the model adapter reads context windows and runtime
status from `GET {base_url}/models`. It uses the configured endpoint credentials and associates
each positive integer `max_position_embeddings` with the matching public catalog ID. In pinned
mode, the configured catalog determines which models the harness can select. The metadata request
does not load a model. A catalog entry has an unknown window when its metadata is missing, invalid
or unavailable.

## 3. Tree-Native Session Model and Run Fencing

Conversation history is stored as an append-only causal tree (`node`) indexed by named branch pointers (`branch`), paired with an intent ledger (`exec`) and fenced runs (`run`) in a single WAL-mode SQLite database (`STRICT`, `foreign_keys = ON`) shared with `assetpack::RusqliteStore`.
Each kernel opens four to eight read only connections after it initializes the schema.
Snapshots, searches and event replay use this pool while one dedicated thread runs the
write queue. WAL lets readers make progress while a write waits to commit. Shutdown
requests a passive checkpoint on the same writer and keeps the pool available for reads
until the kernel is dropped.

Streaming text and reasoning stay in memory while a model step runs. Every two seconds
the writer checkpoints changed drafts in one transaction for crash recovery. A completed
step clears its checkpoint in the transaction that commits the nodes. Cancellation and
graceful shutdown seal the latest in memory draft into interrupted nodes.

Session and team subscriptions each listen on their own channel. A last disconnect
releases its channel. Branch streams replay committed changes before sending the current
local draft, with reasoning before text. Each subscriber tracks the bytes it accepted
and resumes from that position when space becomes available. Reconnecting clients clear
their draft buffers before replay. A run owned by a different process streams only its
committed changes.

An in-place parse retry or streaming human steer preemption can raise an active run's `epoch`, so clients should clear its previous streaming drafts and deduplication buffers when they receive a `running` state with the same `run_id` and a higher `epoch`.

### Core Tables

| Table | Role | Key Invariants |
| --- | --- | --- |
| `session` | Session identity and active branch | Stores `uid` (UUIDv7), `workspace_root`, `title`, `active_branch`, `created_ms`, and `archived`. `source_workspace` stores the original workspace of a session opened in isolation. `meta_rev` versions the title and the archive flag. `title_source` is `empty`, `generated`, `agent` or `user`. A title a person sets is `user` and nothing generated replaces it. Titles from a build before these columns count as `user`. `title_attempted` is set once the session claimed its one generated title. Sessions with a title from an older build count as claimed |
| `node` | Append-only immutable causal entries | `CHECK (parent_id IS NULL OR parent_id < id)` and `CHECK (call_node_id IS NULL OR call_node_id < id)`. Never updated in place |
| `branch` | Named branch heads (`(session_id, id)`) | `head_node_id` moves in $O(1)$ with optimistic CAS `rev`. A fork creates a branch pointer. Moving a head can also interrupt active work. |
| `generation` | Per-generation model and cache provenance | Records `registry_rev`, `provider`, `protocol`, `model`, `effort`, `response_id`, token usage (`tokens_in` is uncached prompt tokens), and per-step timing (`ttft_ms`, `prefill_tokens`, `prefill_ms`, `decode_ms`, `duration_ms`) |
| `node_label` | Mutable bookmarks for immutable nodes | Keyed by `(session_id, node_id)` with `label` (up to 64 characters) and `updated_ms`. Labels never mutate `node` rows and keep KV prompt prefixes intact |
| `provider_opaque` | Provider continuation signatures | Stores provider continuation data keyed by `(node_id, provider_family)` |
| `run` | Active run fencing and crash drafts | Names its `owner` process and carries a monotonic `epoch`. `started_ms` records when the run opened and stays fixed as the run progresses. A partial unique index allows at most one `running` or `parked` run per `(session_id, branch_id)`. A `fenced` run releases the active slot and can still append receipts for admitted calls to its own tail. Stale outputs never advance a moved branch head. Buffers `draft_json` without mutating `node` |
| `steer_queue` | Durable mid-turn user input and cross-session delivery | Deduplicates by `(session_id, op_id)`. During active streaming, a human steer or human team post (`source_node IS NULL`) preempts the in-flight model call, raises the run `epoch`, clears the volatile draft, and returns to `Ready` to append `User(steered)` nodes (keeping committed KV prefixes intact). Unstarted tool calls from a just-finished stream settle as `skipped_tool_result`, and a human steer arriving while parked on an approval auto-denies the approval and unparks to consume the steer. A cross-session `session_send` entry carries `meta.from_session`, never preempts streaming or auto-denies pending approvals, and lands as an `inject` node at the next step boundary. Unconsumed entries end `unapplied` with a reason |
| `exec` | Tool intent, approval and file image ledger | Records `awaiting`, `approved` or `intent` before external side effects, freezes `final_args_json` with its approval fingerprint, and tracks `before_recipe`, `after_recipe`, and `receipt_recipe` |
| `plugin_state_patch` | Branch-scoped `asOf` plugin state | Attached only to newly appended `node_id` rows (`NULL` value represents tombstone). Never upserted onto shared ancestors |
| `session_kv` | Session-scoped mutable plugin KV | Keyed by `(session_id, plugin_id, state_key)` shared by all branches of the session. The owner `core` keeps context limits that wait for a running branch, keyed `context:<branch>`. The owner `core.memory` stores the write-once `snapshot` frozen before a session's first model step so mid-session memory edits never invalidate the prompt KV cache. The owner `team.models` stores the write-once `snapshot` of the team model catalog and wired memory budget injected into the lead's `user_prefix` on its first turn. |
| `node_blob` | Content-addressed blob bindings | Links `(node_id, slot)` to `assetpack` `recipe_hash`, raw SHA3-256 `content_hash`, `mime`, and `byte_len` |
| `node_blob_meta` | Metadata of one bound attachment | Keyed by `(node_id, slot)` with a short `summary_json` for lists and the full `meta_json`. It is written once and leaves with its `node_blob` row. |
| `plugin_task` | Image tasks that a page of a global plugin submitted without a session | `seq` is the queue order and `task_id` the public handle. `UNIQUE (plugin_id, op_id)` makes a retry return the first task. A partial unique index allows one `running` task per plugin. `owner` names the process that runs it |
| `plugin_task_slot` | One image of a task | Keyed by `(task, slot_id)` with its own status, cancel flag, remote job ID, pending preview and input image type. The view `plugin_task_input` lists the inputs of submits without an answer, which garbage collection keeps |
| `plugin_task_blob` | The image of a finished slot | Holds the ordinal, the blob binding, a short `summary_json` for lists and the full `meta_json`. A row never changes. Garbage collection keeps its blob until the row is deleted |
| `blob_image_size` | Display size of a stored image | Keyed by content hash with `width` and `height` in pixels after the EXIF orientation. It is written with the content and dropped with it by garbage collection. Content stored before the table has no row until it is stored again |
| `upload_pin` | Short-lived upload GC leases | Protects uploaded blobs (`expires_ms`) before attachment to a committed node or post |
| `change_log` | Ordered event cursor and idempotency | Deduplicates client commands via `UNIQUE (session_id, op_id)` and backs SSE cursor replay |
| `team` | One team and its run limits | `lead_session_id` names the only lead. A deferred key makes the lead a member of the same team. `seq` orders team events |
| `member` | Identity of one member session | Its key is the session. The team, starter and source call never change and the row is never deleted. Only `status` and `wait_for` change. A session without a row is a fine-grained session |
| `message` | One committed post | `UNIQUE (sender_scope, op)` makes a retry return the first post. A post never changes |
| `message_blob` | Blobs a person attached to a post | Links `(message_id, slot)` like `node_blob` links a node. Garbage collection keeps its blobs and `GET /blob/{hash}` reads their MIME type, so a post that waits for a busy or idle recipient keeps its attachments. A row never changes |
| `delivery` | One post for one member recipient | The adopted node belongs to the recipient session. A post to a person has no delivery |
| `writer_protocol` | Write protocol of the open write transaction | `write_tx` inserts it at the start and deletes it before commit |

### Deterministic Boundary Contracts

1. **Moving a head mid-batch**. A head move changes the branch pointer. An
   explicit action can adopt a completed receipt from another branch. A new prompt settles
   unresolved calls with `skipped_tool_result` nodes before appending the user input. Late
   receipts from a fenced run extend its own tail.
2. **History edits**. A text override is an immutable node that targets an ancestor. Projection
   applies the override on that path. Moving the head back restores the earlier view of history.
3. **Crash recovery across processes**. Each process holds an OS lock on
   `<data-dir>/locks/proc-<owner>.lock` for its lifetime. At startup the kernel recovers runs
   whose owner lock it can take. A protocol handoff lock, the instance lock mark (`v3`) and
   insert triggers enforce the current write protocol (`4`). A live process of an older build
   blocks the start, and an older build refuses to start beside a live current process. Rows
   from an older build cannot start runs, tool intents or rollback intents. Every write
   transaction records the write protocol in `writer_protocol`, and triggers refuse any change
   to a member session from a transaction that does not, so an older build can still use
   fine-grained sessions but never changes a member. Recovery seals uncommitted text
   and reasoning into interrupted nodes, drops unfinished tool call drafts and records unresolved
   intents as `unknown` for inspection. It marks queued steering `unapplied(crashed)`. The kernel
   uses WAL, `busy_timeout = 5000`, foreign keys and `BEGIN IMMEDIATE` for writes. It keeps model
   streams and tool calls outside the write transaction.
4. **Provider continuation**. A generation can replay opaque assistant content and tool-call
   thought signatures only when all its nodes are on the projected path and its session, provider,
   protocol and model match the current request. The adapter records a versioned hash of the
   configured endpoint as provider identity and hashes private model IDs before storing them.
   Other generations use reconstructed messages with text, tool calls and results. Requests
   carry prompt cache breakpoints and a session cache key. A multi-model endpoint partitions
   the cache key by provider, protocol and model.
5. **Model selection**. An idle branch can append a `config` node with source `model_selection`
   and the complete model ID and effort. Forking or moving the head restores the selection at that
   point. A new run reads the full ancestor path before committing the prompt and freezes the
   selection for every step and subtask, even when compaction trims the projected history.
   Paths without a selection use the current launch default and automatic effort.
   The web client changes the selection with `SelectModel {addr, op, expected_head, model, effort}`.
   `effort` names one of the model's efforts or `auto`, and a model change without it resets the
   effort to `auto`. The command fails with `stale` when the head moved, `busy` when a run is
   active or parked, `invalid` for a model or effort outside the launch catalog and
   `member_session` for a retired, archived or off-main team member. ACP hosts and the web command share one transaction. The
   path snapshot lists the launch catalog in `models`, with the named efforts of each model, and
   the next run's choice in `selection`. Each model also carries what the inference server last
   reported for it (`state`, `residency_tier`, `pinned`, `resident_wired_bytes`, `estimated_wired_bytes`, `active_lanes`,
   `load_progress_pct` and `input_modalities`), and the snapshot carries the server's
   `wired_limit_bytes`. A field the server did not report is left out, so an endpoint without a
   model lifecycle shows bare models.
6. **Context lines**. The path snapshot reports `context` for the selected model: `used`, `window`, the soft line
   (`soft`, the smaller of `cap` and `ratio` percent of the window, 60 by default), the hard line (`hard`, the window
   minus `reserve`), `effective` (the smaller of the two), the limits and their `source`. A value that depends on an
   unknown window stays `null`. Limits come from the defaults, then from `context-limits.json` in the data directory
   keyed by model ID, then from the latest `context` setting on the branch path, field by field. `SetConfig` with key
   `context` records the merged branch limits as a `config` node. While a run works, the setting waits in
   `pending`, and the run records it at its next safe step or when it ends. When the saved file cannot be read or is invalid, the
   snapshot still returns, `limits_error` names the file and the reason without its contents, and the lines leave the
   file out. `context.used` in a path snapshot and the run driver's step gauge share the same model-path measurement
   (`kernel::path_input` over `kernel::context::measure`). Starting from the latest compaction checkpoint on the path,
   it takes the token total reported by the latest model step generation on that path and adds a byte estimate
   (`ceil(bytes / 4)`) for nodes committed after that step. Before any model step has run on the path, or right after
   a compaction checkpoint, `context.used` reports the byte estimate of the path nodes (zero on an empty branch). Once
   a step completes, its `UsageUpdated.used` event and the snapshot's `context.used` report the same count.
7. **Member admission**. A session is a team member when the `member` table names it. The row
   is written with the session and never changes, so the kernel reads the identity from the
   database and never from a request. Every change a person or a host asks for passes
   `team::admit_write` in its write transaction: prompts, steering, cancel, non-context configuration,
   approvals (looked up from the call's own session), forks, head moves, stage
   layouts, file rollbacks, attach and every host action, including tool
   retries, adopted receipts and sandbox decisions. A member, the lead included, rejects all of
   them with `member_session` (HTTP 409). Three branch-local controls pass `team::admit_member_context_write` instead: `SetConfig` with key `context`, `SelectModel` and manual `Compact` on branch `main` of an active member in an unarchived team. `SelectModel` emits a `member_model` event when the selection changes. Manual `Compact` settles dangling tool calls on an idle branch, leaves pending delivered mail queued for adoption after the checkpoint, preserves `member.wait_for`, uses the team stream budget, and emits a `team_handoff` event. Cross-session agent tools never bypass this rule for direct host writes. They allow only a team `lead` as the team entry point: `session_send` writes a team `message` with the caller's `source_node`, respects `receive_external`, and charges `team.wakes`, while `session_archive` archives a team only when every member is idle and has no unapplied copy. Subordinate members refuse every cross-session read and write tool. Reads such as snapshots, subscriptions and exports stay
   open. Safe mode without an explicit session picks the newest session outside a team.
8. **Member line**. A member session keeps one line of work. Each path that could leave it reads
   the member identity again from the database: a subtask spawn fails with
   `member_session`, a non-context configuration append and every rollback plan or rollback refuse a member,
   and a driver that asks to park a member's run falls back to the core driver, because a member
   never waits for a person. Crash recovery seals the draft of a member's run on `main` like any
   other run, and since only that run moves the head, the sealed nodes extend the same line.
9. **Team posts**. A member posts with the core `send` tool. The kernel never runs a tool body
   for it: once the guards allow the call, the transaction that records the receipt also writes
   the `message`, one `delivery` per member recipient, the next `team.seq` and a `team_mail`
   event in each recipient's log, so a post exists exactly when its receipt does. The kernel
   takes the author, the team and the source call from the run itself, and the call node must
   belong to the sending session. `everyone` freezes the roster at the send: every other active,
   unarchived member, idle or not. A named member who left or whose session is archived gets a
   refused delivery with a short reason, and a post that reaches nobody shows an error receipt.
   A call posts once: a replay returns its first receipt and a changed payload fails. Sessions
   outside a team never see the tool. `team.preset` cannot change once the team exists. Cross-team
   `send` calls to another team's lead also check the human-anchored hop limit (`MAX_SESSION_SEND_HOPS = 1`)
   and mark the adopted `inject` node with `hop = 1`.

A branch move changes conversation history. File restoration is a separate preflight and commit.
The browser can request a rollback plan and diff for tracked writes, choose `keep_current` or
`restore_before`, then submit `FileRollback` with the plan ID and fingerprint. The kernel checks the branch
range, file fingerprints and conflicts against the captured images, and records per-file outcomes.
Undo uses its own preflight and checks. A preflight that a run blocks names each blocking run by
session address, run ID and epoch. A run blocks when its workspace is the same as, inside or around
the rollback workspace, or when it is writing one of the files the rollback would restore.
Preflight, undo preflight and apply share this check. Apply checks again in its write transaction
and never cancels a run. Arbitrary shell and other untracked side effects have no restoration image.

## 4. Content-Addressed Blob Storage

Binary attachments and tool file snapshots share `harness.sqlite` with `assetpack::RusqliteStore`.

- Content hashing and FastCDC chunk compression for uploads run before the SQLite write. Asset
  recipes and their references use the same database.
- Garbage collection gathers live recipes from node attachments, post attachments
  (`message_blob`), tool receipts, file write and rollback images, persistent plugin pins, live
  variants and unexpired upload pins in one transaction.
- Tree nodes and SSE events carry blob handles. `GET /blob/{hash}` uses private immutable caching,
  `nosniff` and a sandboxing content security policy. PNG, JPEG, WebP and GIF can render inline.
  Other types are served as attachments. With `?max_edge=512`, a stored variant takes priority.
  A miss returns the original bytes with `X-Vf-Blob-Variant: original`. The host does not rescale
  images. Attachment metadata is limited to 1 MiB and belongs to its `(node_id, slot)`, so equal
  images from different requests keep their own. Metadata of an older build is read by content hash.
- The projector reads live image bytes from the blob store and the model adapter serializes them
  for the configured protocol. A model whose status says it reads text only gets no image bytes,
  and its user message ends with a note such as `[1 image omitted: model reads text only]`.
  Compaction can replace a covered prefix in the model projection
  while preserving its attachments in the session tree. A tool can return `attachments` alongside
  its text. `user_only` is the default and sends zero image bytes to the model. `model_only` stays
  out of user snapshots. When the selected model reports image input support, the model receives up
  to four recent `model_only` and `both` images from the active path. Older results retain their text.
  Tool results with `model_only` images must carry enough text for models that only read text.
  A failed tool result keeps its valid attachments, and the conversation shows its `user_only` images.
  An attachment that fails its own checks drops every attachment of that result.
  Session copies and archives preserve attachment audiences.

## 5. Plugin Declarations and Publication

The harness discovers `plugin.toml` in `.vf/` and in immediate subdirectories of `.vf/` or
`.vf/plugins/`. Every manifest supplies `id` and `version`. The `[capabilities]` table declares
the interfaces the plugin uses. Lists default to empty, `state` defaults to false, and the
sandbox is optional. The host grants execution separately.

| Field | Declaration |
| --- | --- |
| `commands` | Names in `[[command]]`, without the leading slash. |
| `tools` | Tool names or `[[capabilities.tools]]` tables with `name`, `class` and optional `confirm_domains` and `costly`. A costly tool cannot be invoked by a view. A bare name defaults to `write`. |
| `points` | Guard points in `[[rule]]`, executable hooks or the exclusive `driver` point. |
| `slots` | Use `["page"]` for `[[view]]` declarations. |
| `state` | Private branch and session storage for eligible worker calls. See [plugin state](#7-plugin-state). |
| `service` | Optional background service settings. The top level `[service]` table has the same meaning. |
| `network` | Explicit `endpoints` with ports and optional `tls`. Set `tls = true` to allow `https` requests. A native command may request `raw_sockets`. |
| `docs` | Declared document collections under `user` and `workspace`. |
| `records` | Allowed `streams`, `retention_days` and `max_mb`. |
| `sandbox` | The requested worker sandbox mode, subject to host policy. |

A declarative guard rule uses `point = "pre_tool"` or `point = "tool_guard"`, a bounded
`when` expression and `decision = "allow"`, `"ask_human"` or `"deny"`. An optional `tool`
scopes the match and `reason` supplies a display explanation. The evaluator takes the frozen
arguments as `$doc`. A false predicate abstains. A failing predicate denies the call.

### Design and Ring 0

See the [design system](design-system.md) for the specification requirements for new interfaces.

- SQLite recovery and the HTTP/SSE front end initialize before project plugins load.
  The plain HTML `/recovery` page works with scripts and Wasm disabled. The host keeps
  Recovery and Safe Mode reachable and handles reserved shortcuts before plugin bindings.
  See the [keyboard map](design-system.md#11-keyboard-map).
- The Ring 0 host islands and security dialogs occupy the top layer. With a security dialog
  open, the host hides plugin iframes and suspends plugin input. The host owns the failure,
  denial and interruption indicators and keeps them visible and authoritative on custom cards.
- Plugin environments and RPC payloads exclude provider API keys, OAuth tokens and host
  bearer tokens.
- Historical `node` rows and `plugin_state_patch` entries on shared ancestors are append-only.
  The kernel records plugin changes to model prompts in `config`, `inject` or `override` nodes.
  Core records `exec(intent)` before tool side effects. Custom drivers use the same argument
  rewriting, guard checks and sandbox as Core. Project rules can only tighten host policy.

### Declarative commands and CLI tools

Save this example as `.vf/plugin.toml` to declare the browser command `/audit` and the
model tool `print_text`. Write command names and shortcut targets without the leading slash.

```toml
id = "example.audit"
version = "1"

[capabilities]
commands = ["audit"]
tools = ["print_text"]

[[command]]
name = "audit"
description = "Audit a topic"
template = 'Audit ${$doc.args}'

[[keybinding]]
chord = "Mod+Alt+J"
command = "audit"

[[cli_tool]]
name = "print_text"
description = "Print exactly one text argument"
argv = ["/usr/bin/printf", "%s", { param = "text" }]
```

The browser evaluates the template with the command's argument text in `$doc.args`.
For example, `/audit error handling` expands to `Audit error handling`. The first
Enter, click or Send expands it into the current draft, preserving attachments. A second submit
sends the draft as a normal prompt. A command with no template provides completion. Built-in
commands take precedence. A plugin shortcut expands from an empty draft.

A CLI template derives an object schema from the named placeholders. Each value is a required
string and unknown keys are rejected. A literal or placeholder occupies one whole argument.
The first argument is a fixed, protected system executable from the host's supported set. The host
rejects project executables, interpreters, command dispatchers and set-ID binaries for this carrier.
An `argv` has at most 64 entries. Each argument is at most 8 KiB with no NUL, and the expanded
array fits in 64 KiB including each argument's terminator. The tool uses an argument vector in
a read-only, network-disabled sandbox. It clears the inherited environment and sets
`PATH=/usr/bin:/bin`.

For input `{"text":"hello"}`, the guard and approval see this frozen value. `hash` is the published
plugin content hash.

```json
{
  "input": {"text": "hello"},
  "argv": ["/usr/bin/printf", "%s", "hello"],
  "hash": "<plugin content hash>"
}
```

The intent ledger and result metadata retain the final arguments. Execution uses the approved
vector directly after checking source and trust at launch. CLI templates are exclusive with
`run` and `entry` in the same manifest.

### Process and JavaScript carriers

A command carrier declares `run = ["./worker", "fixed-argument"]` with an executable inside the
plugin directory. A JavaScript carrier declares `entry = "plugin.js"` or an ordered static list
`entries = ["src/01_core.js", "src/02_service.js"]` evaluated sequentially in one QuickJS context. The host starts a fresh
child per RPC against a staged copy of the approved entry bytes. A command tool can request
`sandbox = "workspace-write"` within host policy. JavaScript and probe, guard, hook and driver
requests use a read-only, network-disabled policy.

Each process exchange is JSON-RPC 2.0 on stdio with one newline-delimited JSON request and reply,
a 2 MiB frame budget and a default two-second host deadline. Stdout carries the RPC reply. The
JavaScript worker sends console output to stderr and evaluates a classic script with synchronous exports from `module.exports` or `exports`.
It exposes computation and JSON, with a 64 MiB heap, a 1 MiB stack and a deadline interrupt.
The VM has no filesystem, network or module loader APIs, and disables dynamic code generation.

| RPC | Parameters | JavaScript export | Result |
| --- | --- | --- | --- |
| `initialize` | `{}` | `capabilities` and `tools` data | `{capabilities, tools}`. Each advertised tool supplies `name`, `description` and an object schema in `parameters`. |
| `tool.invoke` | `{name, input, state?}` | `invoke(name, input, state?)` | `{content, is_error?, state_patch?}`, where `content` is a string. |
| `guard.decide` | `{point, principal, tool, class, args}` | `guard(input)` | `{decision, reason?}`. The decision is `allow`, `ask_human` or `deny`. |
| `hook.invoke` | `{point, input, state?}` | `hook(point, input, state?)` | The fields allowed for that point and an eligible `state_patch`. |
| `driver.next` | `DriverInput` directly | `driver(input)` | A checked directive object. |

Initialization checks the advertised capabilities and tool names against the manifest. The
JavaScript worker checks for a callable `hook` export when the advertised points include a
lifecycle hook and a callable `driver` export when they include `driver`.

Save this example as `.vf/plugins/citations/plugin.toml` with `plugin.js` in the same
directory. The hook uses the one-based `step` in the request to inject a short instruction
before the first model request of each run.

```toml
id = "example.citations"
version = "1"
entry = "plugin.js"

[capabilities]
points = ["pre_request"]
```

```js
exports.capabilities = { points: ["pre_request"] }
exports.tools = []

exports.hook = (point, input) => {
  if (point === "pre_request" && input.step === 1) {
    return { inject: "Cite the source files for factual claims." }
  }
  return {}
}
```

### Trust, reload and browser publication

Command and JavaScript carriers, CLI templates and surfaces require workspace trust pinned to the
workspace, plugin ID and content hash. The host can inspect declarations before granting execution.
A service uses the same content grant as its entry point.

Reload validates the manifest with JSON Pointer diagnostics, prepares the carrier, checks its
handshake and runs declared fixtures in isolation before publishing a new registry snapshot. A
failed candidate leaves the previous snapshot in place subject to its current trust and source
checks. `plugin_doc` reports the published declaration. The Rust `plugin_try` helper evaluates
declarative guard rules. Reload does not simulate arbitrary hook or driver actions. Three
consecutive plugin execution failures quarantine that content hash. A successful exchange clears
prior strikes before quarantine. Revocation, cancellation, an oversized host request and runner
setup failure do not count as ordinary plugin execution failures.

Browser commands and key bindings follow the published hash in the session snapshot and
`DocPatch` events. Disabled or revoked registrations and Safe Mode suppress their contributions.

The browser renders `ViewSpec` with the shared bounded expression evaluator. Each page contains
sections, with at most six levels and 2,000 nodes. A drilldown title can use document or local
bindings. Missing bindings fall back to the static text, then to the view ID. User-global pages
can bind their declared user document collections. Local edits and folded sections stay in browser
memory. Sections, fields, items, buttons, notices, captions and text blocks can gate their
layout with a boolean `when` expression. A `text` block wraps the string from its `value` binding within the
column and can show a `label` above it. Sections can show a folded summary and a read-only modified marker.
A field or item can show a notice and a modified marker with an optional reset action. A field can indent up
to three levels. A button needs an `action`, `menu_actions` or both. A button without an `action`, or with the
`more` icon and a visible menu entry, only opens its menu. Notices can also appear as rows with a tone, text, detail and buttons.

A list can supply `key` as an expression over each item. Nonempty string and numeric keys
keep row actions and editing attached to the same record across reordering. When a list
declares `key`, it skips items with missing or duplicate keys. Otherwise it uses item
positions. `group_by` evaluates a group title for each item and keeps groups in the order
they first appear. `empty` supplies the message when the list has no rows. A flat list with
`templates` renders the first visible field, item, notice or caption for each record. The original
item `template` serves as the fallback when present. Each row can read the current `$item` and
takes its own height. An item can place up to three compact controls beside its content.
`flat_map(list, expr)` evaluates the expression for each item in order, expands arrays one
level, appends objects and skips null. It enforces the same operation and collection budgets
as other expressions.

A collection `query` runs a read tool without confirmation and keeps its cursor pages
in the initiating window. Refreshes preserve the current item key. Refreshes and group folds preserve batch selection. A change of the query arguments starts over at the first page without the old rows, focus or selection. Empty pages that carry a `next_cursor` continue on their own up to eight in a row, then the list shows a Load more button. A refresh starts the count again. Batch keys follow the order of the list. A batch `invoke` clears the selection when it succeeds and keeps it when it is cancelled or fails. A `set_local` batch action keeps the selection. Its key resets to false when the list loses its last selected row or when navigation discards the list. Escape turns the active batch local switch off before it clears the selection. If the button declares `selected`, the expression must be true for Escape to treat the switch as active. The remaining batch actions, including `run`, clear it on activation.

A `picker` queries only while open and sends `q`, `limit: 50`, optional `group` and `cursor`.
The reply supplies `items` and `total` and can include `pinned_selected`, `groups` with counts and `next_cursor`.
When `master_groups` yields nothing, the group column lists the `groups` of the last reply without a search or group filter.
Preview nodes bind the highlighted item. `on_select` receives the row as `$item` and its key as `$local.value`.
A picker with `multiple = true` stays open after selection so the action can update the current set.
`trigger` sets how a closed picker looks: `dropdown` by default, or `button` for a compact text button such as `+ Add`.

`segmented_text` binds segments with IDs, text, optional source labels, actions and UTF-8 cut offsets.
Both text nodes support `max_lines`. A footer skips blank `detail_items`. A `scroll_to` action can target an `anchor_id` on a section, field, item or stage. A button can bind `selected` to show its pressed state. A `set_local` action can set `scroll_to` to scroll to the anchor when the key turns true. Turning it off restores the previous offset if the scroll remains within two pixels of its landing. Clearing the selection discards the saved offset.

A `stage` binds `images_expr` to up to four objects with `hash`, pixel `width` and `height`,
and optional `id` and `label`. The default `images` mode shares zoom and pan across its images.
With two images, Wipe or C switches between separate cells and a movable divider over the images.
When the image fits, touch drags scroll the page and the wheel scrolls any scrollable container.
The divider takes its own drag, and a double tap switches between Fit and 100%.
In `samples` mode each labelled cell can dispatch `on_select` with its row as `$item` and its ID as
`$local.value`. A stage can name a collection's `selection_id` in `selection_list` to compare up to
four selected images in collection order whenever the collection has at least two. The stage uses `images_expr` when fewer rows are selected and occupies no height when `images_expr` is null. Its anchor spans the full stage.
`on_prev` and `on_next` run on `←` and `→` while the stage has the keys, shows an image and does not compare a selection. At 100% one image pixel covers one device pixel at any image size, and the wheel zooms on from there.

An `aspect_box` evaluates `width_expr` and `height_expr` and fits their aspect ratio into its frame.
Its `boxes_expr` yields objects with `id`, `x`, `y`, `w`, `h` in normalized coordinates, and optional
`label`, `selected` and `tone`. The `warning` tone uses an amber dashed outline. `on_select` receives
the box as `$item` and its ID as `$local.value`. A stage can put the same fields inside `overlay`
and evaluate them for each image as `$item` when Regions is enabled.

Paged lists can set `layout = { kind = "horizontal_strip", height_px = 72 }` for a filmstrip
or `layout = { kind = "justified_rows", target_height_px = 180 }` for a gallery. Both use
`hash`, `width` and `height` from each row. An optional item template supplies an image binding
or a click action. The strip keeps cells at least 64 px high and separates groups by 12 px and entries in the same group by 4 px.
A `pending = true` row stays outside selection and can supply `progress_text` and a `task_id`
with optional `slot_id` for cancellation. A `selection_id` or `selection_bar` enables selection.
Batch controls receive `$item.keys` and the available `$item.hashes` in the list's visual order.
The strip allows four selected cells. The gallery pins headings, marks `starred` rows and supports
Shift-click ranges. A gallery cell shows the first button of its template in a corner, and that button does not open the image. It is disabled while the list refreshes or after the refresh fails. A pending cell offers only its cancel button. On a refresh with the same arguments, `anchor_item_key` lets the tool include the visible item.

An item template that declares `leading` reserves an icon slot in every row. The slot stays
blank when the icon name is empty or unknown. `leading` accepts these icon names from `IconId::ALL`.

`sidebar`, `inspector`, `plus`, `compose`, `chev_down`, `chev_right`, `chev_left`, `branch`,
`fork`, `check`, `check_circle`, `x`, `shield`, `shield_check`, `lifebuoy`, `plugins`,
`arrow_down`, `stop`, `terminal`, `file`, `file_plus`, `pencil`, `eye`, `undo`, `copy`,
`more`, `spark`, `chip`, `logout`, `warning`, `clock`, `sliders`, `image`, `user`, `globe`,
`box`, `pause`, `diff`, `retry`, `team`, `chat`, `star`, `agent`, `external`, `reply`,
`maximize`, `steps`, `unload`, `handoff`, `arrow_up`, `at`, `folder`, `checklist`, `lock`,
`sun`, `power`.

Item templates can bind `value` to a value aligned on the right, `progress_text` to a step count
and `selected` to a boolean. Their optional `aspect` uses the same positive literal
`width:height` form as an image. Row lists can use text templates and bind `group_meta`
against the first item in each group. A group can expose a string or a pair of strings for
its count and right-aligned metadata. Sections and lists accept a `plain` or `card` surface.

Sections start open. A section can set `open = false` when it is collapsible.
A section with a lead button, choice or picker, or with `title` emphasis, stays noncollapsible.
A lead picker fills the width beside the actions and shortens its label at the end. Actions that do
not fit move to the More menu.
Inputs, choices and pickers accept a `when` binding and can appear in section actions.
Buttons accept `secondary`, `primary` and `ghost` variants, and can bind `disabled`.
The legacy `primary` flag counts toward the same single-primary limit as the variant.
A ghost button rejects the legacy primary flag. An icon button uses a built-in icon
name and keeps its label for accessibility.

A choice can declare static `options` or bind `options_source` to an array of objects with
`value` and `label` strings and an optional `badge`. Dropdown menus can pin buttons at the
bottom with `footer_actions`, which take buttons that have an `action` and no `menu_actions`. Choice and number controls accept templated placeholders and can submit null when
cleared. A number can display a `unit` and submit a number. An input with `mono` uses the
monospace face in the page and during native editing. Inputs with `on_change` sync at 400 ms
after editing pauses, outside IME composition. An in-flight UI call keeps at most one newer
edit to send after it settles.

A workbench can add a scrollable `sidebar` and a fixed `footer` with summary text, detail
and explicit buttons. Footer detail accepts a text template, a binding that yields
segments, or an array of one to four text templates. Up to six `detail_items` replace the detail
and can carry actions, which stay available while the primary button is disabled. Footer `secondary`
accepts buttons and choices. A visible choice gives the footer two rows. The first row shows the
detail items, or the summary and detail without them. The second row puts `secondary` on the left
and the issue and primary buttons on the right. When two buttons need that space, the footer moves
the copy above them and stacks the buttons if needed. A page can consume the `receipts.media` feed. Live media receipts update by call node ID and stay separate
from plugin UI call receipts.

A canvas page declares a relative `surfaces/*.html` entry. The manifest loader checks that the
entry exists in the same content snapshot the sandbox can serve. The browser loads that entry
through the session scoped surface route.

View actions can invoke a declared tool, set local state, open a target or fill the composer.
An `invoke` action can declare an optional `then_open` target that navigates after the call
succeeds. A `compose` action can declare an optional `attachments` expression that resolves to a
stored blob hash or an array of up to four blob hashes to attach to the chat draft alongside its
text. A node target can carry templated session and branch identifiers. A viewer target binds
a hash or hash array, optional labels and an optional index, and can request comparison.
The browser sends invocations to `POST /v1/sessions/{session}/plugins/{plugin}/ui-call`.
A button or item can also declare `kind = "run"` for a costly tool with `confirm = false`.
The action carries literal object arguments or an expression that returns an object, plus a
templated summary. The page of a workspace plugin sends `RunPluginTool` to the active branch or adds it to the
branch queue during existing work. A global page submits a global task (section 7) and never opens or changes a
session, whatever conversation it came from. While a task runs, the other `run` buttons of a global page add tasks to
the kernel queue. Active tasks carry `op_id` so the page can claim its submissions before the reply and show one Stop
for the first eligible task in queue order, using the primary run button when present. A page with that button
and a `tasks` binding can also stop unclaimed tasks. Selection actions do not take over the page Stop. A submit
without an answer is sent once more with the same operation ID unless a push already confirmed it.
A failed cancel can be sent again. Each queued item has its own cancel button.
Plugin patches reach the browser on the stream of the open session. Without one, a global page reads `view-state`
each second while a task of the plugin runs. A failed read is repeated after a second.
Without a session, the current plugin page checks starting or restarting services every 250 ms.
The host returns the durable `live_state_seq` in `view-state`, patches that carry live state,
and successful non-task UI replies for plugins with state. UI writes publish their views before
replying, so `then_open` reads them immediately and older patches cannot replace them.
Offline pages keep local actions available. Host actions carry the branch address, view revision and
operation ID to `POST /v1/commands`. The kernel checks for a prior receipt before rejecting a
stale revision as `stale_view`. Stage layout settings refer to built in layouts. Older stored
plugin layouts resolve to the default.

## 6. Hooks, Tool Execution and Drivers

### Lifecycle hooks

The kernel calls hooks in registry order by origin, order and plugin ID. Each input below also
contains `run_id`, except for `compact`. Each reply is an object. Listed reply fields are optional
and `{}` has no effect. Text effects must contain non-whitespace text and fit in 32 KiB of UTF-8.
The host checks the selected provider and grant before calling and again before accepting a reply.

| Point | Input fields | Reply fields and effect |
| --- | --- | --- |
| `on_input` | `text`, `steered` | `text` appends an `override` targeting the committed user node. |
| `pre_request` | `step` (one-based model call number) | `inject` appends an `inject` node before the request is projected. |
| `prepare_tool_args` | `tool`, `args` | `args` replaces arguments for the next rewrite or validation. |
| `post_tool` | `tool`, `args`, `content`, `is_error` | `ui_details` contributes an object under `ui_details.plugins[plugin_id]` on the result. Host fields and model content stay host-owned. |
| `on_yield` | `text` | `flow` and `inject` apply after a committed model generation with no pending calls. |
| `after_tools` | `results`, an array of `{tool, call_id, content, is_error}` in original call order | `flow` and `inject` apply after the committed batch settles. |
| `park` | `turn_key` | `{}`. Notifies the plugin after a driver park is persisted. |
| `after_run` | `status` | `{}`. Reports a driven run's terminal state once during normal settlement. The status is `done`, `failed`, `interrupted` or `aborted`. |
| `compact` | `messages`, an array of `{kind, text}` | `summary` proposes the text for a compaction node. |

For `on_yield` and `after_tools`, the first eligible `flow` wins. The values are `continue`,
`park` and `finish`. `continue` requests another model call. The kernel checks the flow against
the same phase and budget as driver decisions. Accepted injections are durable nodes. An invalid,
failed or revoked argument rewrite refuses that tool call. Other invalid hook replies contribute
no effect. Hooks and tools refresh at step boundaries. A pending call retains its pinned tool
binding through settlement, subject to live authorization checks.

### Tool gates and receipts

The executor applies the rewrite chain, validates any replacement against the schema constraints it
supports, and freezes the final arguments. It checks declarative and executable guard votes using
the same frozen value. Votes merge as `deny > ask_human > allow`. A guard failure denies the call. The kernel constructs each principal from the run and its lineage.
The kernel binds an approval to the principal, tool, frozen arguments, run, epoch and effective
policy. It rechecks ownership, the live branch head and authorization before recording intent and
launching side effects. Trusted local file writers acquire their path lock before intent and
keep it through file-image capture. A fenced run can retain receipts for completed work but cannot advance
the branch or commit plugin state.

Concurrent tool results enter the tree as each call settles. The model projection presents each
consecutive group of results in the owning generation's tool call order. Metadata nodes do not
split a group, and a rule reminder stays with the result that reached it.

### Driver decisions and subtasks

One optional alternate driver is pinned when the run starts. If it fails, returns an illegal
directive or loses authorization, the run uses Core for its remaining decisions. Core requests
a model call in `ready`, settles tools in `tools_pending`, and finishes in `model_complete`.

`DriverInput` carries `phase` (one of the three states above), `pending_tools`,
`model_calls_left`, `tool_calls_left`, `subtasks_left` and `depth` (zero for a root run).
The reply is a JSON object with a `kind` discriminator.

| Kind | Additional field | Effect |
| --- | --- | --- |
| `call_model` | | Project the branch and call the model. |
| `run_tools` | | Settle the entire already committed batch. A pending batch requires this directive. |
| `park` | | Hold an interactive root run for more input. |
| `await_user` | `question` | Append the question and finish the current run. The next prompt starts a new run on that history. |
| `spawn_subtask` | `prompt` | Run a child on a fresh branch in the same session. |
| `finish` | | End the host turn after settling queued input. |

The kernel rejects unknown fields. A question fits in 4 KiB and a prompt in 16 KiB of UTF-8.
Both must contain non-whitespace text. A run tree shares a budget of 32 subtask starts.
Child depth is at most four. Model and tool calls have no default limit. Set
`--max-model-calls` or `--max-tool-calls` on `serve` or `acp` to cap either count.
The executor charges a tool batch as a unit before any call starts. On exhaustion
it denies any pending batch and gives the root one extra request for a handoff with
tools disabled. Headless `run --max-turns` stops at its cap and exits with code 4.

A driver park records `resume_turn_key` in the `RunState` event and `snapshot.run`. Send
`Steer` with that value as `turn_key` to continue the same run. Approval waits and parent waits
for subtasks have no resume key. Cancellation, a head move away from the run tail or an owner
crash interrupts the wait. A noninteractive host cannot wait for a driver park.

The parent records the child branch in a `config` node and the child begins with an `inject`
node containing its prompt. The child shares the parent's budget and receives its cancellation.
The kernel carries the parent lineage into the child's principal and applies the strictest guard
vote over that lineage. Children inherit session guards. Session-mounted tools and one-time sandbox
elevation are unavailable in a child. Child approval events and pending approvals reach the parent's
subscription and snapshot with the child identity intact. A successful child joins the waiting
parent through an `inject` node that records `subtask_branch` and `status`. Interruption leaves
the child's committed history and settles pending approvals without a success injection.

### Handoff checkpoints

`Compact` writes a handoff checkpoint on an idle branch with a settled tool history. A registered compactor answers
first. It receives the newest eligible text in chronological order, up to 256 messages and 32 KiB of UTF-8 total,
from `user`, `assistant`, `inject`, `compaction` and `summary` nodes. Without a compactor that answers, the current
model writes the note in its own context. The kernel sends the request of the next step with the same tools and prompt
prefix, sets `disable_tool_calls` and `ephemeral_store`, and adds an instruction that asks for seven headings: goal
and acceptance, corrections in force, done and evidence, files and side effects, open items and waits, next step, and
do not redo. Normalization accepts minor heading drift and fills up to three omitted empty sections with `None` when
`Goal and acceptance`, `Next step` and at least four distinct sections are present. A note that fails normalization or
exceeds 32 KiB fails with `model` and writes nothing on solo `Compact` or soft-line automatic handoff. On context
overflow during team `Compact`, in-run overflow recovery, or `handoff_member` (and format rejection on
`handoff_member`), the kernel falls back to a deterministic seven-section checkpoint built from local session and
workspace facts (`author: { "fallback": kind }`) so a full-context member can still hand off. Transient `503`,
network, and quota errors never trigger fallback and return their original error unchanged. Team checkpoints also
append a read-only `## Team state` fact block (member role and open `#N` replies on workers, and `wait_for`, active member
outcomes including `run.reason`, open `#N` messages, unapplied edit counts, and retired members on the lead). The note
is generated outside the database lock. The commit checks that the branch revision did not change and that no run
started, or fails with `stale`. The lead tool `handoff_member` hands off an idle non-retired member in place,
rejecting running members with `busy`, settling dangling calls, and atomically committing any requested model switch,
the checkpoint, and an optional follow-up prompt in one write transaction. The checkpoint
records the old head as `covered_through`, the author (`plugin_id`, or the model and effort of the request),
the generation of a model note as `gen_id`, the last reported input as `before` (the path estimate when no step reported one), the estimate of the note itself as `after` and the latest user instruction as `refs.last_user`. Model projection starts at
the checkpoint while the original nodes and attachments stay in the tree, and archives keep the links.

**Automatic handoff.** A root run checks its context at each safe step: after a tool batch joins, before a continued model step and before its first step, always before it adopts steer or posts. Context limits set while it worked land there first as a `context` setting after the run tail. The kernel then estimates the next request from the last model step on the model path: the four token counts of its generation plus the bytes after it divided by four. Before any step on that path the whole text is the estimate. At the effective line the run writes a checkpoint with the same note request and author rules as `Compact`, under the run's own registry and model, and in a team with the stream it then keeps for its next step. The commit checks that the run still owns an unchanged branch and moves the run tail with the head. Steer and posts that came meanwhile follow the checkpoint word for word, and a member's recorded wait stays in place and is named in `refs.wait_for`. A note request keeps every tool result whole when the model window is known and usage is below the hard line so the prompt prefix stays aligned. When the window is unknown or usage is at or above the hard line, it carries each tool result of up to 16 KiB whole and keeps only the start and the end of a larger one, with a line that names its call. A run tries one failed handoff only once and reports it with an `Error` event of code `handoff`. It does not hand off when the first step after the latest checkpoint was already at the line. When the next request is past the hard line and no handoff brings it under, the run fails with `context_full` and sends no further model step. If a model step
still returns an explicit context-overflow error (`context_overflow` from `context_length_exceeded` or equivalent
backend responses), the run performs one automatic in-run handoff with bounded tool results and deterministic overflow
fallback, then retries that step once. Closed runs persist `run.reason` so team stop notices report `driver_budget`
distinctly from normal completion.

**Side model requests.** A handoff note and a generated title are model requests outside a run step. Both go through `side_request`, which admits, calls and records them in one place. In a team the request holds its token estimate against the team budget and settles it with the real usage. It takes a stream unless the caller already holds one, and it never takes a lane. Every side request writes a `generation` row with its provider, protocol, model and four token counts, so the team budget and the cumulative usage include it. It sends no `UsageUpdated`, so the context usage of a branch stays the value of its last run step. A handoff checkpoint names its generation in `gen_id`, and its meta keeps only the author model and effort. A title in a team runs only when a stream is free and no step waits for one. Otherwise it is skipped, and the claim still counts as the one attempt. `TitleGenerator::generate` returns the whole `ModelTurn`, and the kernel cleans its text before it commits the title.

## 7. Plugin Data

The host binds every plugin data operation to the registered plugin identity.
Use live state for current values, records for recent history, documents for settings and receipts for completed calls.

- Live state, records, user documents and UI audits use `<data-dir>/plugin_store.sqlite`, a
  separate WAL database with one writer and read-only readers.
  Live state upserts by scope and entity. Records append in batches and
  prune the oldest entries in the same transaction. The defaults are 50,000 entries, 64 MiB and
  30 days per plugin. The byte budget includes stream and entity keys. Each live state value is limited to 512 KiB, and each record value is limited to 64 KiB. Record pages use a cursor and hold up to
  500 entries. Scope is either user or the SHA-256 of the canonical workspace path.
- Workspace documents live at `<workspace>/.vf/plugins/<id>/<collection>/<key>.json`.
  The host rejects symlinks and workspace credentials, locks the collection and replaces files
  atomically. User documents live in the `plugin_doc` table and accept private user values.
  A document starts at revision 1. Updates require the current revision. Each document holds
  up to 256 KiB. User deletes leave a tombstone and advance the revision. A recreation can
  use the tombstone revision, zero or an omitted revision. Its revision advances again.
  The schema upgrade imports legacy user documents with their saved revisions.
- Services declare the collections in `capabilities.docs` before using `docs.get`, `docs.list`,
  `docs.put` or `docs.delete`. User scope also supports `docs.batch` with
  `{"scope":"user","ops":[{"op":"put","collection":"recipes","key":"winter","value":{}}]}`.
  Each batch applies 1 to 64 distinct keys in one immediate transaction and accepts up to
  1 MiB of serialized values. A stale revision or invalid edit rolls back the entire batch.
- Completed plugin calls write a causal receipt index alongside their execution result. A plugin
  can page up to 100 of its own receipts across sessions, with tool, status and pin filters.
  The index follows the call node and session on deletion.

### Image tasks

A process plugin that declares `tasks = ["vf.image"]` can return a `backend_task` with the
image job path, an idempotency key and 1 to 16 items. Each item carries a request and can carry
a label, an input blob, provenance and an optional `display` JSON object of at most 1 KiB. While
an item is still queued or running, the host exposes `display` verbatim (or `{}` when omitted) as
the pending item's `meta.provenance` without hardcoding plugin-specific fields. The host uses the
configured image service and reads
input images directly from the plugin's stored attachments. It runs items in order, scopes
their retry keys to the plugin and workspace or user, and keeps generated seeds within 53 bits.
Jobs report per-item progress and forward cancellation to the active remote job. The host
checkpoints completed items and the current job ID so recovery resumes at the next unfinished
item. Completed images enter the blob store as `user_only` attachments. Their metadata holds
the plugin's image ordinal, the service result and provenance. The tool result lists the image
numbers and seeds below an optional summary header. Provenance holds up to 256 KiB per item and
the serialized items of a task up to 4 MiB. The host checks both before it submits the first item,
so an oversized task spends no image work. The service result holds up to 256 KiB, and a refused
result takes no ordinal. The result node keeps only the ordinal of each image. A task that fails or stops after some items keeps their images on its failed
result. A recovered task commits the same result as a live one. Every committed `backend_task`
receipt records `summary.task = {total, done, cancelled, error?}` (`error` is set only on
non-cancelled failures), while regular plugin tool calls omit `summary.task`.

A page of a global plugin starts a `costly` tool without a session through `POST /v1/plugins/{plugin}/tasks`
with `{op_id, tool, args}`. The host checks the operation ID and the queue, then calls the tool and checks its task.
A retry or a full queue never calls the tool, and a bad request returns 400 and takes no place. The task runs from
`plugin_task` and never writes a session, node or run. The same `op_id` returns the first task, or 409 for another
request. Each plugin runs one task and holds eight more in submit order across all processes. The next one returns 429.
`POST /v1/plugins/{plugin}/tasks/{task_id}/cancel` takes `{}` for every unfinished image or `{"slot_id": "slot-01"}` for
one. Both routes return `{task_id, status, slots: [{slot_id, status}]}`. Finished images stay and the rest of the task
continues. A running image keeps its remote job until the image service reports its end, so a lost cancel request is
sent again and an image that finished first is kept. When a submit got no answer, a cancel sends it again with the same
key to find the job. The slot keeps the hash and type of its input image from the first submit until the job ID or a
final status arrives, so the same request can be sent after the source attachment is deleted. A service that stays away for 12 polls ends the image as `failed`. A task ends `failed` when an
image failed, else `done` when an image finished, else `cancelled`. `summary.task` holds the counts and
`summary.slots` the status of each image.
A process that waits behind the task of a dead one claims it and continues at the first unfinished image, with its remote
job when the image service is the same. A process without an image service leaves such tasks and their lock file.

The same capability allows `vf.image.catalog` for image and upscale models and their adapters
(including a boolean `loras_complete` flag so plugins can pause missing-adapter checks when the
catalog scan is partial), `vf.image.plan` for request planning, and `blobs.pin` for the plugin's
own attachments.
Attachment receipts include saved arguments, the session title and archive state, and image
dimensions when known. Filtering with `with_attachments=true` happens before pagination.
With `pinned_only=true`, every returned attachment must be pinned by the caller.

### Branch and session state

With `state = true`, a worker tool or eligible lifecycle hook receives plugin state in
`state: {branch: {...}, session: {...}}` alongside its method parameters. The eligible hooks are
`on_input`, `pre_request`, `prepare_tool_args`, `post_tool`, `on_yield` and `after_tools`.
Initialize, previews, self-tests, guards, driver decisions, compaction, park and terminal
notifications have no state access. The storage API exposes exactly two scopes, backed by
two SQLite tables.

- `branch` reads `plugin_state_patch` along the run tail's ancestry and takes the latest
  value of each key. Moving a head or forking changes the inherited view. Each branch mutation
  belongs to a freshly appended node.
- `session` reads the current `session_kv` snapshot. Branches of a session share this map.
  Moving a branch head leaves the map as it is.

A successful reply can propose both a set and a deletion in the same patch.

```json
{
  "state_patch": [
    {"scope": "branch", "key": "review", "op": "set", "value": null},
    {"scope": "session", "key": "draft", "op": "delete"}
  ]
}
```

A set requires `value` and can store JSON null. A delete removes the key and takes no value.
Keys contain 1 to 128 UTF-8 bytes with no control characters. A patch may address a given
scope and key once. Each plugin's visible object in each scope is limited to 32 KiB of compact
JSON, including keys and escaping.

The host chooses the plugin ID and validates the patch against the actual append parent and
current session values in one SQLite write transaction. Changes to different keys can merge.
A change to a key since the invocation snapshot rejects the patch as `state_conflict`.
An oversized merged object rejects it as `state_limit`. The host commits accepted state at
a fresh causal node. A rejected hook patch also discards the effects from that reply. If the
reply is part of an argument rewrite chain, its failure prevents launch. Already completed
tool receipts remain available.

## 8. Plugin Services

The host loads packages from `$VESPERFORGE_HOME/plugins/<id>/plugin.toml` as `UserGlobal`.
An installed global ID prevents a workspace plugin from registering under that ID. Workspace
plugins cannot declare user document collections or bind `docs.user.*` in views. The manifest
reserves `Mod+,` for Settings.

Add `[service]` to a manifest with `run` or `entry`. Each plugin ID and content hash shares
one process per scope. Global services use the host scope. Workspace services use the approved
workspace. Set `autostart = true` to start at host startup or workspace open. Other services
start on first use. Set `health_interval_ms` and `graceful_stop_ms` to override 15000 and
3000. Five crashes within 60 seconds isolate the service. Reset and Reload check the grant and
restart an isolated service.

The service receives `service.init`, `service.ping`, `tool.call` and `service.shutdown` as JSON RPC
2.0 messages on stdio. `tool.call` carries `{name, args, caller, session_uid}`. Page `invoke`
requests and page-initiated `RunPluginTool` runs send `caller: "ui"` with `session_uid: null`,
while model tool calls send `caller: "agent"` with the running session's `session_uid`. A healthy ping returns `{"ok": true}`. A JavaScript service exports
`service(frame)`, keeps its globals and sends messages with `host.send(JSON.stringify(frame))`.
A service tool can declare its `description` and object `parameters` schema. Device tools can declare
`actuate` and `confirm_domains`. All team presets hide device tools from leads and workers. A direct call returns
`Denied by policy (a team run cannot control devices)`. Solo runs in Ask and
Sandbox Auto require approval. Full Access can run ordinary device calls directly. A listed
domain, a conflicting target, or a missing target requires approval on every call in all three
modes. The approval carries the complete arguments and a host-written reason.

The host checks capabilities before services access live state, records, documents or image
operations. Open views receive volatile updates up to 20 times per second. Workspace updates
go to sessions in that workspace. Global updates go to every active session stream. Document
patches carry changed keys and revisions only for collections referenced by a view binding in `view.data`. Global document patches use `user_docs` and carry
a null value at the deletion revision. Media receipts and pin changes use the `media_receipts`
patch field. UI audit receipts use `receipt_appended`.
View-state, patches and both receipt routes carry a summary of at most 1 KiB as the `meta` of each
attachment. For an image with `display` it holds the ordinal, the seed, size and sampling of the
result, and `display` as `provenance`. Other metadata above 1 KiB keeps its short fields, drops
long arrays and cuts long strings. The database stores the summary of each new attachment in
`summary_json`, apart from its full metadata, so these reads never load that metadata. For an attachment
of an older build and for the receipt arguments in `final_args_json`, they read the stored value and cut
it by the same rule.
Workers page their own history with `receipts.list`, using the receipt cursor and optional media or pin filters.
It returns full metadata, or summaries with `summary: true`. A page stops near 2 MiB and then
carries `next = {before_ms, before_node_id, after_slot}`, which the worker passes back to continue,
even inside one receipt. A page that reaches its `limit` with a global task also carries `next`. Any other page ends
at its `limit` or at the last receipt, and the keys of its last row continue it.
Only an attachment without its own metadata row, which an older build stored, is matched by the
metadata of its content hash.
`receipts.lookup` finds a visible attachment by ordinal or blob hash and returns its full frozen
metadata and current pin state beside a receipt with summaries. A service frame holds up to 8 MiB,
and a larger result or error reply fails only its own call. These calls use the worker's plugin and workspace scope.
`receipts.list`, `receipts.lookup` and each delete selector take an optional `session_uid` that
limits the match to that session. A worker passes the `session_uid` of its tool call to keep a
listing or an image search in the calling session. A lookup by ordinal without it finds the
attachment in any session of the scope.
`receipts.delete_attachments` takes `{"selectors":[{"ordinal":12},{"blob_hash":"<hash>"}]}`
with 1 to 64 selectors and returns the number of distinct slots deleted in `deleted`.
A hash selects one visible slot in receipt order. The host validates every selector in one
immediate transaction. A missing or out-of-scope attachment, or a pin owned by the caller,
rejects the entire batch. The host removes only the attachment links. It preserves history
and ordinals, and sends refreshed media receipts, including empty attachment lists.
With `include_global: true` and no `session_uid`, these three calls of a global plugin also cover finished global tasks.
A worker sets it only for a person on a global page, never for the tool call of a chat. The global HTTP routes include
these tasks unless a session filters them. A task receipt carries `task_id` in place of the call, session and branch,
and `created_ms` is the finish time. Chat receipts come first within a millisecond. To continue after a task, pass its
time as `before_ms` and its `before_task_id`. `before_node_id` can then stay out or be 0.

Under `/v1/sessions/{session}/plugins/{plugin}`, `view-state`, `receipts` and `ui-call`
address a workspace plugin. Under `/v1/plugins/{plugin}`, the same routes address an installed
global plugin without a session. `view-state` returns documents referenced by a view binding in `view.data` (omitting `user_docs` and `workspace_docs` when no collection is bound), live state, recent
records and receipts, and service health. Use `receipts.media` in a view to bind the media
receipt page. The read-only `tasks` source exposes in-flight tasks in `active_tasks`
for the plugin's workspace or global scope. Each task carries its call and session IDs,
start time, and available stage, step, batch index and queue position. An image task also
lists one pending entry per batch item in `items`, with its call ID, `slot`, `pending: true`,
the `width` and `height` from the item's provenance or its exact request size, and display
fields in `meta.provenance`. A finished task
with results leaves the table in the same patch that delivers its media receipt, so a view
never shows a frame without either. Each receipt attachment carries its `call_node_id`. View-state and
volatile patches read the same in-memory table. A patch replaces that table for the
scope, and an empty list clears it when the last task ends. Progress updates are
coalesced at 50 ms without database writes or worker calls.
A global task carries `task_id` in place of the call and session IDs. Its items carry `slot_id`, `status` and, once
finished, `blob_hash` and the summary. Its receipt arrives in the `task_receipts` patch field. Each process lists only
the tasks it runs.
Global receipts can filter by session. Both receipt routes accept the last
receipt's `before_ms` and `before_node_id`, plus `before_task_id` after a global task, and return a plain array of up to
64 older rows without `next`. Reads use
`Cache-Control: no-store`.

A write or device action through `ui-call` uses an operation ID in the audit database. Global
calls use the user scope with an empty session ID. Workspace writes and device calls require
a live solo or lead session. The host returns 409 when a confirmation flag or device rule
requires confirmation before dispatch. The caller can confirm and resubmit the same operation.
A tool marked `ui_only = true` remains available to views and stays out of model requests.

A successful write can return `undo` with a label, arguments and an unconfirmed write tool in
the same plugin. The host sends inverses up to 64 KiB to the caller and omits them from audit receipts.
A `costly` tool returns 422 from `ui-call`. `RunPluginTool` runs that tool in an active solo
session and commits the summary, call and receipt without sending a model request. It rejects
archived sessions, Team sessions, Plan mode and tools that require confirmation. A direct
request answers an ordinary approval prompt for that call. Guards can still deny the call
or require additional confirmation for a device target.

`GET /v1/settings` returns host defaults, global plugin status and redacted MCP status.
`POST /v1/settings` accepts `plugin_id` and `enabled`. To reload an installed package, send
`POST /v1/plugins/{plugin}/reload`. Reading settings discovers newly installed packages
and stops services for removed packages.

Invoke arguments can use `object("field", $local.value)` to assemble an object from bindings.
Object keys must be distinct strings. The expression limits bound the number of arguments,
nesting depth and evaluation steps.

Open the built-in Image Studio from the global plugin rail. The harness stages its
files in the data directory. A copy in `$VESPERFORGE_HOME/plugins/image-studio/`
takes precedence. Remove that copy to return to the built-in version.
Create combines the active recipe with the workbench draft, previews the image job,
and runs it directly through the host. Compare mode sweeps a slot, adapter, parameter,
or `Prompt` axis across a batch. Library edits recipes, reusable slots and
adapter word groups. Adapter details can look up a local file SHA-256 on civitai.com after inline confirmation. It records changes for undo. Gallery shows images across
sessions. It filters by text search, subject, recipe, model, adapter or Keep state, opens two to four selected
images in the comparison viewer, sends up to four selected images to `Discuss in chat`,
and runs batch upscale on 1 to 16 selected images. The Image page links back to the source
conversation and can load the frozen settings into Create. Create reads job
stages directly from the host task source.

Chat can call `studio.read`, `studio.save`, `studio.delete`, `studio.plan`,
`studio.generate`, `studio.upscale` and `studio.look`. The workbench and indexed queries use separate UI-only tools (`studio.workbench` and `studio.query`).
`studio.delete` with `target = "images"` requires confirmation and deletes the selected attachment
ordinals in one transaction. If any image is kept, the whole operation is refused.
Recipes, slots, adapter profiles and workbench drafts use SQLite user documents.
Related edits commit through a single document batch.

Copy `plugins/home-assistant/` into `.vf/plugins/home-assistant/` in a workspace,
then open the workspace and approve its contents. Home Assistant simulates household
devices in a persistent service. It publishes state and records, and demonstrates
the lock confirmation and service reset paths with its local devices.

The broker accepts `net.http`, `net.ws_open`, `net.ws_send` and `net.ws_close` and sends `net.ws_event`.
It checks the declared endpoint and port, then pins the resolved address and disables redirects.
The OS sandbox blocks direct sockets unless a native command has raw network access.

## 9. Sandbox Backends

Core derives the effective `SandboxPolicy` and owns its monotonic `tighten()` composition.
The policy carries a mode (`ReadOnly`, `WorkspaceWrite` or `DangerFullAccess`), writable roots,
denied reads and a network flag. A workspace-write policy without a primary root does not gain
one during command preparation. The shipped binary selects native macOS Seatbelt or Linux
Landlock/seccomp. Built-in file tools and exact-read grants use local file operations.
The read-only `glob` and `grep` tools skip denied paths and special files. In Git workspaces they
use the tracked and unignored file list. Elsewhere they bound traversal and skip directory symlinks.
They return workspace-relative paths, or absolute paths for other allowed roots, in UTF-8 byte
order. Pages fit within 32 KiB, or 64 KiB with an explicit limit.

Each run gets one sandbox boundary from `effective_run_policy`. It starts from the host ceiling,
which is the configured sandbox policy, or workspace write at the session workspace when the host
sets none. The run preset can narrow access and network. It can never widen them. A run narrowed
from full access to workspace write writes only its own workspace. A full access preset cannot
turn the network off. Built-in tools, command templates, services and plugin processes all take
their boundary from this function. A published plugin records the boundary it was built under,
and the policy revision includes it, so an approval made under one boundary does not carry over
to another.

**Shared workspace writes.** One run at a time runs writable tool calls in a set of overlapping
workspace roots, across harness processes. A call waits for the lease after approval and before
its intent, its file lock and its execution. Calls of one batch write one at a time in call order.
The batch keeps the lease while its writable calls follow one another, and releases it as soon as
no call writes and the next call is not already waiting. A call also releases it before it waits
for a person, such as a sandbox exception, and queues again after the answer. So a run never
holds the lease during an approval, a sandbox exception, a subtask, a model step or the next
batch. Every class except built-in reads counts as a write, shell commands included. The lease is
an exclusive OS lock on the workspace root plus shared locks on each ancestor, taken from the top
down, so nested and enclosing roots exclude each other while sibling roots do not. The OS
releases the locks of a process that exits. File write locks still apply to each written file.
The lease does not stop other processes or full access commands from writing the same roots.

**Team presets.** A team fixes one preset for every member, the lead included: read-only,
workspace write (the default) or full access, which a host must open explicitly. Read-only and
workspace write keep the network off, and full access cannot claim to. The kernel reads the preset
from the immutable membership of the run's session and narrows the host ceiling with it, so a
preset never grants what the host withholds. Tools receive the preset in `ToolCtx.run` and narrow
their own sandbox with it, and `GuardInput.preset` lets the core guard vote by the run instead of
the launch mode. A team run never waits for a person: a final ask counts as a deny, a read-only
preset denies file writes as its sandbox would, and no temporary sandbox exception is offered.
Trust and grant checks still run. A plugin published under a wider boundary than the run is never
borrowed: its tools, hooks and driver stay hidden from that run and its guards vote deny. A
command in a read-only boundary does not take the shared write lease. Fine-grained sessions keep
the host defaults.

**Member copies.** A team can give each member its own copy of the shared workspace instead of
one writer at a time. `prepare_copy` runs before the member starts and holds the shared root's
writer lease while it reads. Both member copies and session worktrees come from
`kernel/workspace_git.rs`, which runs `git` as a child process. In a Git repository with a commit
the copy is a detached `git worktree` in the data directory that shares the object store, so
neither `.git/objects` nor ignored build output such as `target/` is copied. Uncommitted changes
and untracked files of the shared root are carried into the worktree and committed there as its
base commit, so the base is the shared root as it was and the main worktree is never written.
Untracked files over 256 MiB in total refuse the copy. Outside Git the copy is a `base` and a
`root` tree, cloned with `clonefile(2)` on APFS and otherwise copied only when the tree is under
256 MiB, so a large tree fails with `copy_too_large` instead of filling the disk. A record in the
copy directory names what was made. Removal takes only that copy away: a worktree leaves the
repository through `git worktree remove` on its own path and its own entry, and the kernel never
runs `git worktree prune`, so other worktrees, stale ones included, stay. The copy refuses a
shared root that contains the data directory or lies inside it, and on any failure it removes
what it made and returns the error, so a member never falls back to the shared root.
`export_patch` returns the member's changes against its base as a Git style unified diff. A
worktree copy encodes binary files. A plain copy compares files of equal length in chunks, never
holds a whole tree in memory, and names a binary change, or a text change over 4 MiB on either
side, without encoding it. A copy separates work only: it adds no sandbox, full access still
reaches other directories and links keep their targets.

**Member copy startup and patch export.** The lead's `start_member` tool accepts an optional boolean `copy` parameter (default `false`). When `copy` is `true`, the kernel allocates the member's session UID and calls `prepare_copy` against the lead's shared workspace before opening the database transaction that inserts the member session and its initial brief, recording the copy's `root` directory as the member's `workspace_root`. If `prepare_copy` fails, the tool call records an error and creates no member session rather than falling back to the shared root. If the subsequent commit fails, is fenced, or is cancelled before committing, the kernel removes the prepared copy directory. To inspect a member's changes, `GET /v1/teams/{team}/members/{session}/patch` verifies in SQLite that `session` belongs to `team` (returning `404` otherwise), invokes `export_patch`, and returns the Git-style unified diff against the base as `text/plain` with UTF-8 encoding (`404` when the member has no copy). `POST /v1/teams/{team}/members/{session}/apply-patch` applies that patch to the lead's shared workspace under its writer lease and returns `ApplyPatchResult` (`applied`, `dry_run`, `files`, `conflicts`, `message`). It reads every old and new path from the patch headers before Git sees the patch, renames and copies included, and refuses a path that leaves the workspace through `..` or a link, a binary change named without its content, a quoted header it cannot read, and any path Git would touch that the headers do not name. Then it refuses the patch when a touched file has uncommitted changes, then runs `git apply --check`, and only then `git apply`. A refusal is `409` with the conflicting files and writes nothing. It never stashes, forces or applies part of a patch. An optional body `{"dry_run": true}` runs every check and writes nothing: `200` with empty `conflicts` means the patch would apply. Exporting a worktree patch builds a separate temporary index from the base tree with `git read-tree` in a scratch directory. It copies no stat cache from the worktree's index, adds untracked files as intents to add and diffs the worktree against it, so reading it never writes the worktree or its index and racy stat entries cannot hide a change.

The lead can call `member_diff` to read a member's patch and check the whole patch against the shared root without taking its writer lease. An optional path filters the file list and patch lines, and `offset` and `limit` page through the patch. Team members use the lead's project memory, share the same system prompt prefix, and receive their individual member identity in a system reminder prefixed to their first user message.

**Session worktrees and workspace diffs.** `POST /v1/sessions` with `worktree: true` opens the session in an isolated copy of `cwd` made the same way as a member copy, under `worktrees/<session>` in the data directory, and records it there. `GET /v1/sessions/{session}/worktree` returns `WorktreeInfo` (`kind`, `root`, `source`, `base`, `source_label`, the branch the source had checked out or `worktree` when it was detached) for the session's own worktree or its team copy, and `DELETE` removes the session's own worktree (`run_active` while a run is live). `POST /v1/sessions/{session}/worktree/apply` applies the session's own worktree patch to its source with the same checks, body and answers as the member route. Session list rows carry `isolation` (`worktree` or `copy`) when the session works in an isolated workspace. Archiving a session removes its own Git worktree when nothing in it differs from its base and keeps it otherwise. Removing the isolation returns the session to its recorded `source_workspace`. A prompt reports a missing source if the original workspace is gone. `GET /v1/sessions/{session}/diff` returns `GitDiffView` for the session workspace: a Git worktree against its base commit, a non-Git copy against its `base` directory (`git: false, has_baseline: true`), and any other Git workspace against `HEAD`, changes made by shell commands included. `file_hashes` maps each changed path to the lowercase hex SHA-256 of its diff (status, counts and hunk lines). It lists tracked changes from `git diff` and untracked files from `git ls-files`, reads only (no index refresh and no lock), keeps at most 400 lines per file and 512 KiB of line text per view, preserves missing trailing newlines (`no_newline`), marks `can_revert` on files and hunks and `workspace_busy` when a run or rollback intent is active, names binary files without lines, never follows a link and leaves out any path that leaves the workspace. Outside Git with no copy baseline the view is empty with `git: false` and `has_baseline: false`. `POST /v1/sessions/{session}/diff/revert-hunk` takes `RevertDiffRequest` (`scope: "file"` or `scope: "hunk"`, with optional `confirm_irreversible`) under the workspace writer lease and target file write lock, refuses active rollback intents (`409 rollback_active`), rejects path traversal, non-canonical segments, `.git` paths (case-insensitive and via symlinks) and control newlines, checks single-path `--numstat` and `git apply --reverse --check --unidiff-zero --whitespace=nowarn -C3` before writing (`409 hunk_truncated` or `409 hunk_conflict` with zero disk writes), restores baseline files or removes untracked files without removing non-empty directories (`409 path_is_directory`), asks for confirmation (`needs_confirm: true`) without writing when a target exceeds 4 MiB and `confirm_irreversible` is false, captures a single-slot 60-second in-memory undo snapshot for files up to 4 MiB, and returns `RevertDiffResult` with `undo_id` and a fresh `GitDiffView`. `POST /v1/sessions/{session}/diff/undo-revert` takes `UndoRevertRequest` (`undo_id`), verifies the post-revert digest under the workspace writer lease and file write lock (`409 file_changed` or `409 undo_expired`), atomically restores the pre-revert bytes, permissions or link, and returns `RevertDiffResult`. For an in-place Git repository under `WorkspaceWrite`, macOS Seatbelt pins `.git` against unlink or rename and denies writes to `.git/config`, `.git/config.lock`, `.git/hooks` and `.git/info`, while host Git invocations neutralize repository-local `filter.*` and `diff.*` drivers via `GIT_CONFIG_COUNT` and pin `GIT_WORK_TREE` to the verified repository root.

**Team budgets.** `team.budget` sets three optional limits, `concurrency`, `tokens` and `wakes`. A member
holds a lane of its team only while it works: during a model step and while a tool runs after it
got the write lease. Waiting for the lease, for a post or after a cancel frees the lane, and the
model step and the tools of one run share one lane. Before each model step a team run holds what
its previous step used, at least one token, and settles the hold with the step's usage, so a team
that spent its tokens starts no further step. What a team spent is the sum of its members'
generations, so a restart keeps it. When the host sets `--streams N`, model steps of team runs
take one of `N` streams, and a freed stream goes to the next team in turn. Without it, team steps
go to the model as they come. The per-run limits of the host still apply on top, and
fine-grained sessions take no lane, hold or stream.

**Adopting posts.** A recipient adopts a post in a second transaction once its run owns the branch. The post becomes an `inject` node with a kernel-written header that names the sender (a post from a person becomes a `user` node), the head moves, and the delivery turns `picked_up` with that node. A delivery turns `picked_up` once, so a crash between the two commits adopts it once later and never twice. A person's prompt and a member's wake open their turns through the same transaction. After a `send` commits, each idle member with waiting posts gets a run that adopts them as it opens. A busy member adopts them before its next model step, and a run never ends while a post waits for it. Recovery of a dead owner wakes the members of its teams. An archived member refuses waiting posts. The sender's receipt keeps showing `delivered`, so nothing about adoption goes back to the sender.

**Wakes.** `team.wakes` counts the runs that posts of members opened since a person last wrote to the team, and `team.budget` may set a `wakes` limit. The count moves in the transaction that opens the run, so a restart keeps it. At the limit no run opens, the posts stay `delivered` and the member's log records a `team_wake` event. A run that adopts a post from a person counts nothing and resets the count. System replies and posts adopted at a step boundary count nothing.

**Members.** Only a lead calls `start_member`. The transaction of the call's receipt creates the member's session and `main` branch, its member row with the lead and the call that started it, and the brief as the member's first post. The member then wakes like any recipient and starts with the brief alone, with nothing of the lead's history. A replay of the call returns its first receipt. A member that asked something with `needs_reply` may call `wait_for(message)`: its run ends after that tool batch unless a post already waits, and adopting a reply to that message clears the wait. The lead may wait the same way on the brief that `start_member` returned. When the awaited member ends its run without a reply, the waiter gets a system reply. A request also gets that reply when the run that sent it ended before it waited because it failed, was interrupted, was stopped or reached its step budget. When that run was not stopped and the recipient finished its run, the reply wakes an idle sender, and a sender that already works in a later turn adopts it at its next step. Otherwise the next wake of the sender by posts or a job gets it once the recipient stopped. A run that ended `done` with no reason gets none, so a sender that does not wait is not told. A `send` whose `reply_to` names no post of the sender fails with the posts it still has to answer. Since its last incoming message, a team run cannot send the same post to the same target twice, and cannot send a second report without `needs_reply` to the user when no other call ran in between. A team run that already sent a post and then has two tool batches in a row of `send` calls that failed without writing a post ends as `done` unless a post waits. `history` with `message` lists the posts a session adopted and the `send` calls that went out.

**Team view.** `GET /v1/teams/{team}` returns the preset, host full-access capability, archive
state, members, waits, the main feed, member activity and file changes. The main feed shows posts
from or to the person, stopped or failed runs and retirement records. The activity feed shows
posts between members and handoff summaries. Each post carries its committed body and its delivery
states. Private drafts, reasoning and tool results stay in member sessions. A changed file names
both its author and the author's session UID. A member's role, brief summary, model, context,
tool activity, diff counts and patch state come from the same team protocol the client reads.
Each member, retired members included, carries the `speed` sums of its session from one grouped
query, and the client adds them for the team's session speed.
The `seq` on each post, run and handoff records its global commit order. An older entry without
a matching commit omits this field.

`GET /v1/teams/{team}/events?after=seq` replays ordered team journal entries and streams new ones.
Post entries carry the committed post view. Run and retirement entries carry their main feed
record when they appear there. A member pulse has sequence zero and carries the member UID,
current activity, cached diff counts and the member's session `speed` sums. Pulse delivery coalesces changes into 250 ms batches.
Each team channel carries journal notifications and pulses from memory. The kernel reads copy diffs after write tool batches.
Reconnecting clients use the last journal sequence as their cursor. The same authentication
covers both routes, and revoking a browser session closes its stream.

`GET /v1/sessions/{session}/branches/{branch}` includes `member` (`team_id`, `team_name`,
`session_uid`, `name`, `lead`, `status`) when the session belongs to a team so clients open it
read-only. Permissions include the host's full-access capability and whether a project guard
runs under a wider boundary than the read-only team preset.

**Team commands.** `CreateTeam {op, workspace, preset, brief, selection?, session_uid?, attachments?}`
commits the lead, its `main` branch, the team, the model configuration and the person's first
post in one transaction. An eligible empty in-place session can become the lead. Otherwise the kernel
opens a new session. The first turn starts after commit, and replaying the op returns the same
team. `POST /v1/teams` accepts the same fields. The lead starts a member or a batch with
`start_member`. Each member has a unique name, a brief and an optional role, model override
and isolated workspace. Members inherit the lead's model and effort by default. All team
sessions use one `main` branch.

`Post {op, team, targets, body, reply_to?, needs_reply?, selected_ids?, attachments?}` sends a
post. `attachments` of `CreateTeam` and `Post` holds only `ContentPart::Blob` parts of uploaded
blobs, and any other part or an unknown blob fails as invalid. A post needs text, an attachment
or a selected answer. The kernel binds the blobs to the post in `message_blob`, and a replay of
the op with other blobs conflicts. `TeamPostView.blobs` lists them in snapshots and team events.
A person's post becomes a user node of each recipient with the same blobs in `node_blob`, so a
model that reads images gets them. A model whose status says it reads text only gets the text
with a note on the images it does not see, so a post to `everyone` reaches a text member too.
A member can address the lead, the roster, a case-insensitive member name or a session UID.
The lead can send a question to the person with named options, multiple choice and a custom
answer policy. A reply to a question reaches its author, and each question reports whether it
has been answered across the full ledger. When a recipient finishes a run without answering
an outstanding wait, the kernel commits a system reply and wakes the waiting member. The same
check runs when the wait is recorded, so it also handles recipients that finished first.

`StopMembers {team, targets: [{session, run, epoch}]}` cancels the selected live runs after the
commit. A replaced run or one owned by another process is skipped with its reason. Writable
team runs can start, list, wait for and stop background jobs in their own sandbox. Jobs are
collected after their owning run closes. An exit that already queued a wake can start another
turn with the member's preset. An idle member can be retired with
`POST /v1/teams/{team}/members/{member}/retire`. The lead's `retire_member` call without
`apply_first` first refuses the member's waiting posts and stops its run in this process. With
`apply_first` it never stops a working member: it waits up to 5 s for a run with no waiting post
to end, and otherwise fails with what the lead can do instead. An optional `apply_first` merges the member's
patch before retirement, and a conflict leaves the member and copy in place. The ledger keeps
the applied patch hash and affected paths, and the retirement record keeps the final diff counts
and whether the patch was applied. Retired sessions keep their history and reject new posts.

A team appears as its lead's row in the session list. Editing the lead's title renames the
team. Archiving or restoring the lead updates the whole team's archive flags in one transaction.
Archiving returns a conflict while a run is live or the team has an unapplied copy patch.
`force` confirms discarding those patches. Archiving stops jobs and removes the copies.
Restoring rebuilds clean isolated copies for active members that had one. Copy, merge and archive
file operations run outside the database write transaction. Member admission locks keep turns
from opening during offline workspace operations. Individual member sessions reject archive flag
changes.

**Posts between teams.** All teams of one harness database belong to one host and one person, so each team can reach the leads of the others. A target of `Post` or `send` that is not in the sender's team must be the lead session of another team. For a model post, cross-team `send` enforces authority tier and same-workspace boundaries first (denying `ReadOnly` teams and requiring `WorkspaceWrite` teams to share the same canonical effective workspace with a target at most `WorkspaceWrite`) before hop, `reply_to` and wake checks. The recipients are fixed when the post commits, and each one gets its own delivery status. The lead of another team refuses a post when its team turned off posts from other teams (`SetExternalInbox {team, enabled}`, a plain switch where the last setting wins), when the lead is archived, and, for a post of a model, when its team already used its wakes. A person's post never counts against wakes and, as in a team, lets its members wake each other again. The receiving team runs under its own preset, and a post carries only text. Each team numbers its own events: a post to another team takes the next sequence number of that team, and its delivery there names the sender and the team it came from. A team that a post came to sees only its own recipients and deliveries, never the rest of the list. A post of a model from another team shows in its activity, and a person's post shows in its main view. The sending team sees the status of each target.

**New session from a path.** `CopyPath {addr, op, node, cwd}` copies the committed path from the root to `node` on `addr`, a member's path included, into a new fine-grained session in the absolute workspace `cwd`. One transaction claims the op on the source session, writes the copy and records on the source log which session the op made, so a replay returns the same copy and the same op with another request conflicts. The node must be on the committed path of `addr`. The copy holds history only: it has no member row, inbox, wait, run, approval, grant or session state, so no team preset or full access reaches it. Its runs follow the launch permission mode until a person switches the copy. The source goes on unchanged, and no workspace file is copied or rolled back.

An embedding Rust host can register `ProviderBackend::new(kind, provider)` with
`SandboxKind::Container`, `Ssh` or `Vm` and wrap it in an `Arc<dyn SandboxBackend>`.
Pass that backend to `core_tools_with_sandbox_backend` for Core Bash and to
`PluginHost::with_sandbox_backend` for process plugins, JavaScript workers, CLI templates and
service daemons. The wire kinds are `container`, `ssh` and `vm`. These are embedding APIs.
The binary supplies no runtime selector or container, SSH or VM implementation.

`SandboxProvider::prepare` receives the program, arguments, working directory and effective
policy in the host path namespace. It returns the local runner executable and arguments with the
exact policy it will enforce. Core validates the backend kind and binding, starts the local
process with constrained environment and stdio, and controls the deadline and output. Core
can stop the local process group while it still owns the group leader. After reaping the
leader, Core must stop using the old process group ID because the OS can reuse it.

The provider implements runtime path mapping, confinement and network enforcement. Its runner
forwards stdio and exit status and stops guest work when Core closes or kills the invocation.
Before it exits, the runner must ensure every helper process it starts has exited and reap each
one. A provider must refuse preparation if it cannot enforce the requested policy or meet these
lifecycle requirements.
Exit status 125 is reserved for runner failures. Core reports runner failure without retrying or
switching backends. A runner failure cannot establish whether guest side effects already occurred.

## 10. Portable Session Archives

The synchronous Rust API exports an idle session and imports it as a new session in a caller-chosen
workspace. There is no archive command in the binary or in the web or ACP protocol.

Call `kernel.export_session(&source.session)` and pass the returned bytes to
`kernel.import_session(destination_workspace, &archive)`.

The export includes all committed branches and detached nodes, generation metadata and usage,
attachments, plugin state and historical file images. Active work and unresolved execution or
rollback intents must settle first. Export converts execution and rollback history to inert node
metadata and blob bindings. An unknown call remains visible in history. Imported history cannot
supply a live execution or rollback target.

The archive limit is 512 MiB, with a 16 MiB JSON manifest and 100,000 combined branch, node,
generation and state rows. Version 1 uses the eight bytes `VFSESS\0\x01`, a little-endian
`u64` manifest length, the JSON manifest, deduplicated file contents in ascending SHA3-256 hash
order, and a 32-byte SHA3-256 checksum of the preceding bytes. It contains private history and file
contents in cleartext. The checksum checks integrity against corruption.

Import validates the graph, causal references, scoped state, and file content and recipe hashes.
Attachment metadata travels inside its node and returns to its slot on import.
Structured file-write and rollback paths must be relative and use normal path components. Import
binds a fresh session to the normalized UTF-8 destination and inserts the remapped history, state
and blobs in one transaction. Plugin JSON stays opaque. Import creates no workspace files and
restores no live approvals, runs, mounts, plugin grants or provider continuations. Export
converts model selections to inert history and drops their model and effort fields. Import
rejects active selection records. A host can attach explicitly after import.

`copy_path` copies the committed path from the root to one node into a new session in a
workspace the caller picks. It reads and writes in one transaction, so it works while the source
runs, while a whole `.vfsess` export still needs an idle session. The copy gets new node and
generation IDs and shares attachment content by hash. It holds history only: no run, approval,
sandbox grant, file write record, team membership, inbox, session plugin state, host mount or
model selection. A call that may have started is kept as unknown and a call that never started
as pending. The next input closes both without running them, and only the copy's own writes can
enter its rollback plans.

## 11. Session Kernel and Front Ends

The kernel never holds a transport handle. Front ends translate their wire protocols into
`KernelCommand` and render `Envelope` events from `vf-harness-proto`. ACP uses the kernel's
scoped host entry points for prompts and model selection. The kernel and extension registry
stay independent of HTTP and ACP.

| Kernel surface | Contract |
| --- | --- |
| `open(cwd, host)` | Publishes the host overlay first, then creates the session and its `main` branch. A failed injection leaves no session row |
| `attach(addr, host)` | Republishes the overlay and records a changed injection as a `config` node when the branch is idle |
| `dispatch(KernelCommand)` | Applies branch commands, tool recovery, project plugin controls, stage layouts, explicit compaction and controlled file rollback. Host actions validate the durable view revision and return the first receipt for an identical operation ID. |
| `subscribe(addr, cursor)` | Replays durable events after a change log sequence, then streams live events. Events with `seq = None` carry live data. Streams catch up on any missed draft bytes |
| `snapshot(addr)` | Committed path, active run, pending approvals, wait edges and steer receipts |

- **Durable approvals**. A guard vote of `AskHuman` writes `exec.state = 'awaiting'`, parks the run and emits `ApprovalRequested`. `Resolve` compares the stored fingerprint and settles the approval once, in the process driving the run. `Allow` changes `awaiting` to `approved`. Launch and its intent check follow separately.
- **Wait edges and approval sources**. A path snapshot carries `wait_for`, the wait edges of the branch's active run. An edge exists only while the run is parked on a wait the kernel recorded: `user` when the driver parked for input (the run keeps its `resume_turn_key`), `approval` for each tool call that waits for a human decision (`request_id` is the call node, and a sandbox exception offer counts in the process that holds it), `question` for each `ask_user` call that waits for an answer (`request_id` is the call node), and `join` for the subtask the run waits on (`target` is the subtask branch). A running run or an idle branch has no edges. Each pending approval names its `source`: the branch and run of the call that asked, and the principal the guard saw, so a subtask approval shown on a parked ancestor still points at the subtask. `run.principal` is the same principal for the run itself. All of these come from committed rows, so a reload shows the same values. When the latest run of the branch failed, the snapshot also carries `failure`: that run and the message of the `Error` event the kernel logged for it, so a reload shows why it failed. `branch_map` places every branch of the session against the snapshot's path: `fork_node_id` (the deepest node it shares with the path, the head for the snapshot's own branch), `turns` (its user prompts), `ahead` (its user prompts after the fork), `latest_prompt` (the first line of its latest prompt) and `updated_ms`.
- **Moving a head during an active turn**. `MoveHead` away from the active run's tail frees the
  branch at once. A `running` run becomes `fenced`. For a `parked` run, the kernel applies
  interruption to its linked descendants first, then to the run itself. In the same transaction,
  it denies outstanding approvals, fences runs with an unresolved tool intent, and closes runs
  without an intent as `interrupted`. A fenced run can append late receipts to its old tail
  before closing as `interrupted`, leaving the new branch head in place. Closing a run
  interrupted by the move marks queued steer entries `unapplied(forked)`.
- **Session overlay**. `publish_overlay(addr, contribs)` stores host tools and prompt sections in memory as `Origin::Session`. `pin_workspace(addr)` merges the global snapshot, the host overlay and the project plugins enabled for the session in SQLite. A session tool may not shadow a registered tool.
- **Reserved turn key**. The `turn_key` value `branch_summary` is reserved. A prompt that sends it gets `400 invalid_input`.
- **Steer**. Every normal prompt run gets an automatic `turn_key` (`run-<uuidv7>`) when the caller omits one, and `ServerEvent::RunState` includes `turn_key` so clients can send `Steer` immediately. `Steer` accepts input for an active turn by `turn_key`. The same `op_id` with the same content returns the original receipt and different content is a conflict. During active streaming, a human steer or a human team post (`source_node IS NULL`) preempts the in-flight model call, raises the run `epoch`, clears the volatile draft, and returns to `Ready` to append `User(steered)` nodes while preserving committed KV prefixes. Tool calls from a just-finished stream that have not started settle as `skipped_tool_result` (`reason: "superseded_by_steer"`), and a steer arriving while parked on an `AskHuman` approval or a `sandbox_offers` elevation card auto-denies the wait, unparks the run, and consumes the steer. Entries also become `User(steered)` nodes after a running tool batch commits and before the next model call. Normal completion waits for queued input to settle. Cancellation and owner crash mark queued entries `unapplied` with a reason.
- **Credentials and child processes**. `Secret` implements neither `Serialize`, `Debug` nor `Display` and zeroes its bytes on drop. Child processes get `Stdio::null()` or `Stdio::piped()`, never inherited stdio.
  With a native sandbox backend, `bash` runs each command in its own process group and kills
  the group when the call ends, times out or is cancelled. External runners follow the
  [provider cleanup contract](#9-sandbox-backends).
  Built-in file tools refuse paths that leave the workspace through `..`, through a symlink or through a symlink whose target does not exist yet. `read` takes an optional 1 based `offset` and a line `limit`. Without `limit` it returns at most 500 lines and 32 KiB, and with `limit` at most 64 KiB, in whole lines. A file that fits comes back unchanged. When lines remain after the result, a last line names the range shown, the total line count and the `offset` that reads on. A first line over the byte limit is cut at a character boundary with a line that says so. An `offset` or `limit` below 1, or an `offset` past the last line, fails. Library code writes logs to stderr only, so stdout stays free for the protocol of the mode.
- **Managed background jobs and live command output**. Core tools under `core.jobs` (`job_start`, `job_wait`, `job_stop` and `job_list`) run background commands in interactive root sessions and writable team runs inside the session sandbox with `process_group(0)` and `stdin = null`, capped at four running jobs per session. Read-only team runs, non-interactive fine-grained sessions and subtasks refuse `core.jobs`. External provider sandbox backends refuse `job_start`. `job_start` is refused in plan mode (`policy_blocked = "plan"`) and under read-only sandboxes, and in ask mode it reuses the `bash` command classifier and tags `ApprovalRequested` with `"background"`. `job_wait` and `job_stop` are disabled in plan mode and skip approval prompts for jobs owned by the same session. Both foreground `bash` (`job_id: None`) and background `job_start` (`job_id: Some(id)`) stream chunks through a shared line-buffered pipe reader and coalescing emitter (80 ms window, 4 KiB or 32 line flush, 8 KiB max chunk, immediate flush on EOF) as volatile `ExecOutputDelta` events (`seq: None`, never written to SQLite). Active jobs keep a 200-line / 32 KiB memory ring buffer and persist their last 50 lines / 8 KiB to the `background_job` table on exit or stop, emitting durable `JobUpdated` events and appearing in `PathSnapshot.jobs` (all running jobs plus the 20 most recent finished jobs, each carrying `branch_id`) and `SessionSummary.running_jobs`. Startup marks stale `running` rows from dead owners as `lost`. Before it signals an orphan group, it verifies that the group ID is greater than one, that its leader has the harness UID, and that its start identity matches the stored value. It sends `SIGTERM`, waits 250 ms, and checks the identity again before it sends `SIGKILL`. Legacy rows without a start identity still become `lost`. Stopping a job (`job_stop`, `POST /v1/sessions/{session}/jobs/{job_id}/stop`, `POST /v1/sessions/{session}/jobs/stop`), archiving the session, removing a verified worktree, or dropping the kernel verifies `pgid > 1` before sending `SIGKILL` to `-pgid`, aborts lingering pipe readers after a short grace window if a detached grandchild holds stdio open, and never triggers a wake. In an interactive fine-grained session, a job that exits on its own commits a `User` wake node carrying `meta.job_wake` (with a 10-line / 2 KiB tail summary and `"terminated by signal"` for signal exits) when the branch is idle, not in plan mode, still contains the launching call node, and has fewer than three consecutive wakes without a human turn. Wakes do not affect session titles or previews, exits already observed by `job_wait` do not re-wake, exits during an active run batch into a single turn when that run finishes with `Done` (and clear on cancel or error). Running background jobs never set `GitDiffView.workspace_busy`, so single-file and hunk reverts stay available, while `FileRollbackPlan.running_jobs` (this session) and `other_session_running_jobs` (overlapping workspace sessions) block whole-range file rollback with `409 background_job_running`.
- **One binary, four modes**. `vesperforge-harness serve` runs the HTTP front end (`POST /v1/commands`, Server-Sent Events, `GET /blob/{hash}` with immutable caching, and the zero-Wasm `/recovery` page built from plain HTML forms). `vesperforge-harness acp` runs the Agent Client Protocol front end over stdio and reaches the session kernel. `vesperforge-harness run [PROMPT]` runs one prompt without a person (`src/front/cli.rs`): it opens a session in `-C DIR` or the current directory, or attaches to one with `--resume SESSION` or `--continue`, and streams the answer to stdout as text or with `--format json` as one kernel event per line between `run_started` and `run_finished`. A prompt argument other than `-` never reads stdin. When a call needs human approval, a headless run denies it, stops and exits with `3`. `--max-turns N` caps the model calls of the run tree, `--timeout SECS` and `SIGINT` or `SIGTERM` cancel it, and the exit codes are `0` done, `1` failed, `2` bad input, `3` approval, `4` max turns, `5` stopped or moved off its branch head by another client, `124` timeout, `130` and `143` signals. In JSON mode, `run_finished.usage` totals the root run and any subtasks it spawned. `vesperforge-harness js-worker` runs JavaScript plugins. When `VF_HARNESS_TOKEN` is set, the HTTP listener authenticates API and browser requests. `--streams N` bounds the model steps of team runs that run at once and shares them fairly between teams, for a backend that serves one request at a time. Without it, team steps go to the model as they come, so a backend that batches concurrent streams keeps doing so.
- **Host interaction**. Team membership, including the lead's, takes precedence over the host.
  `interactive_approvals` lets a host wait for an `AskHuman` decision.
  `interactive_questions` lets a host show an `ask_user` card.
  Without question cards, `ask_user` returns `ASK_USER_UNAVAILABLE` and the model continues.

  | Entry | Approvals | Questions | Sandbox elevation | Background jobs | Full access teams |
  | --- | --- | --- | --- | --- | --- |
  | Web prompt or steer | Yes | Yes | Yes | Yes | Yes |
  | Background job wake | Yes | Yes | Yes | Yes | Yes |
  | ACP prompt | Yes | No | No | No | No |
  | Headless CLI run | No | No | No | No | No |
  | Team member or team mail wake | No | No | No | With a writable preset | No |
  | Subtask | Inherits the parent's approval capability | No | No | No | No |
  | Tool retry or plugin UI action | Retry inherits the host's approval capability | No | Retry inherits the host's elevation capability | No | No |

  Sandbox elevation lets the host offer a single confirmation for an operation outside its normal sandbox.
  A plugin UI action returns `409 confirm_required` when it needs confirmation.
- **Local daemon**. Compatible `run` and `acp` clients share the kernel and stream budget of an active `serve`
  through a same-UID socket (mode `0600`) at `$DATA_DIR/locks/daemon.sock`. When the Unix socket path limit
  requires a shorter path, `$DATA_DIR/locks/daemon.sock.path` (mode `0600`) points to a socket in a private
  directory under `/tmp`. With no daemon they run in process.
  If an option applies only to the client process, if an explicit option, VF_HARNESS_API_KEY or the harness version differs from the daemon, or if the caller environment is not UTF-8 or is larger than 512 KiB, the client reports why on stderr and runs in process. Forwarded native
  tools use the caller's workspace and environment for the connection. The sandbox overrides `TMPDIR` when it
  supplies one. Native tools remove credentials and dynamic loader variables in both modes.
  Web clients can stop a forwarded `run` (exit `5`), steer it or queue the next interactive turn. The headless
  run denies approvals automatically (exit `3`). A client disconnect cancels its turn. If the daemon disconnects
  before sending the exit frame, `run` returns `1` with `daemon_disconnected` and executes the prompt only once.
- **Peer recovery**. Reads and commands can recover work left by a dead peer without restarting the kernel.
  While a peer lock exists, active subscriptions check for recovery with the 500 ms cross-process poll.
  The kernel seals the last checkpoint with `reason: "crashed"` and publishes the interrupted run state.
  Stopping a recovered turn returns its interrupted receipt.
- **Release distribution**. One archive contains both `vesperforge` and `vesperforge-harness`. The harness executable embeds the browser shell and provides all four modes.
- **Float plates**. A frame describes its scrim and float plates separately from its Canvas commands. The browser draws each plate's opaque fill, border and shadow in one pooled DOM element between `#vf-surfaces` and `#vf-layer-overlay`. A surface above another overlay uses a solid Canvas background so it can cover that overlay's text.
- **Images on the canvas**. An `image` command carries a lowercase SHA3-256 content hash and a target rectangle. The Canvas host fetches raster bytes only from its own `/blob/{hash}` endpoint and rejects redirects. It fits the bitmap inside the rectangle and draws a placeholder if loading or decoding fails. The cache accepts up to 16 distinct hashes in the current scene and keeps bitmaps with a longest edge of at most 512 pixels. When a frame draws a bitmap larger than its cached size, as the image viewer does at fit or 100 percent, the host decodes the original once more without the edge limit and keeps it while that hash stays in the scene. A pasted or dropped image shows at once from a local preview keyed by a random 64 hex handle until its upload returns the content hash. The host closes discarded bitmaps and clears the cache when the session changes, the browser signs out, or the page is hidden for navigation.
- **Browser event streams**. Branch and team pages use a cancelable fetch and resume with `Last-Event-ID`.
  A stream that delivered a frame or heartbeat earns one quiet retry after 250 ms. Other losses
  show a reconnect state and back off from 1 to 16 seconds. The browser cancels a stream after
  45 seconds without bytes. Reconnect and the browser online event cancel the pending retry and
  request the snapshot at once. The host menu offers sign in on HTTP 401. HTTP 403, 404 and 410
  mark the selected branch or team unavailable and refresh the session list.
- **Shared session data**. The kernel and Web client use the session types in `vf-harness-proto`.
  Wasm parses event data and returns flags for rendering, refreshing the file diff and forwarding
  document patches to a canvas frame.
- **Back-forward cache**. A page holds one branch event stream. When the browser keeps the page in its back-forward cache, the page closes the stream and drops a pending snapshot load. Back from the cache it opens one stream after the last event it holds, or loads the snapshot again, and marks the session list stale.
- **Image sizes**. When content is stored, the kernel reads the header of a PNG, JPEG, WebP or GIF image within its first 512 KiB, outside any lock and without decoding pixels, and keeps the size a browser decodes. In a JPEG or a PNG an EXIF orientation that turns the image a quarter swaps width and height. A WebP keeps its encoded size, because a browser decodes it without applying its EXIF orientation. Each `BlobRef` carries it as `image_size: [width, height]`, and leaves the field out when the content is not a readable image or was stored before sizes were kept. Uploads, file rollback images and archive imports share this one path. Storing the same content again fills in a missing size without a second copy. A `.vfsess` archive stays version 1 and carries no sizes, so an import reads them from the bytes, and a path copy shares the stored size by hash.
- **Write and edit receipts**. Successful built-in `write` and `edit` calls record their card details in `meta.ui_details` inside the `ToolResult` commit transaction, using the same code path for normal runs and single-use sandbox exceptions. For an in-workspace `write`, the kernel reuses the in-memory prior image captured for file rollback without reading the file twice. For an outside-workspace `write`, it checks `symlink_metadata` for a regular file and opens it with `O_NOFOLLOW` and `O_NONBLOCK` to read at most 64 KiB + 1 bytes. Both `before` and `after` are embedded only when they are valid UTF-8 without NUL bytes and fit within 64 KiB. Otherwise the field is omitted and `before_unavailable` or `after_unavailable` names the reason (`too_large`, `binary`, or `unavailable`), and `created` is omitted when prior existence could not be confirmed. Line counts (`added` and `removed`) strip matching prefix and suffix lines.
- **Text measurement**. The browser waits for document fonts before the first frame. `LiveMeasurer` reads a bounded cache keyed by font family, size, weight and string. A miss synchronously measures with the same Canvas font as drawing, so layout can use the result on the first pass. Font and device pixel ratio changes reset the cache and advance the layout revision.
- **Styled text**. Styled text uses the same word and character breaks as plain text. A run specifies its type metrics, weight, color and optional background. The layout measures each fragment and places mixed sizes on a common baseline. The Canvas host paints the background and uses the run's measured baseline. Resolve syntax colors through the theme store.
- **Session metadata in the snapshot**. A path snapshot includes the session's `archived` flag and `title`. An unnamed session has an empty title.
- **Permissions in the snapshot**. The built-in host reports the session's approval mode and the base workspace sandbox in the path snapshot's `permissions` field. The object contains `mode` (`plan`, `ask`, `sandbox-auto` or `full-access`), `sandbox`, `allow_network`, `sandbox_available` and, in plan mode, `pre_plan_mode`, the mode the session had before it entered plan mode. `sandbox_available` says whether the core shell's backend can confine a command on this host (`SandboxBackend::is_available`: `sandbox-exec` on macOS, Landlock ABI 3 or later on Linux, a configured runner). Without it the kernel runs and reports `sandbox-auto` as `ask`. The approval mode controls the Core guard's vote. Workspace sandbox restrictions apply independently. The field is `null` when the host cannot describe its policy.
- **Sandbox auto**. In `sandbox-auto` a fine-grained session runs every call under a workspace write boundary without network, narrower than any host ceiling. The Core guard allows the core `bash`, `job_start`, `job_wait` and `job_stop`, and a core `edit` or `write` of a workspace file outside every control directory (`.git`, `.vf`, `.agents`, `.claude`, `.github`, `.husky`, `.vesperforge`) and outside any `.mcp.json` path, checked as written and through its real path. A path outside the workspace, a write under a control directory, team tools, `session_send` and `session_archive`, plugin and MCP tools and client tools ask a person, and a control directory never becomes a session rule. A command the sandbox blocks offers `Allow once` as in every mode. A team run still votes by its preset.
- **Switching the approval mode**. The launch flag `--permission-mode` (`plan`, `ask`, `sandbox-auto` or `full-access`, default `sandbox-auto`) sets the mode of every session that has not chosen one. A host without an OS sandbox refuses a switch to `sandbox-auto`. `POST /v1/sessions/{session}/permissions` with `{mode}` switches one session and returns `{mode}`. The `session` table keeps the choice, so a reload and a restart show it. The kernel reads the mode at each guard vote, so the switch governs every later tool call, including later calls of an active run. A call that already waits for a person keeps waiting. Entering plan mode stores the mode it leaves in `session.pre_plan_mode`, and leaving it clears that column. A database from before `sandbox-auto` moves its `session` table to the new checks with every column, and a session that kept the launch mode stores `ask`, the launch mode of those builds. A team member keeps none. The switch records and broadcasts a `session_meta` `DocPatch` with key `permissions` and value `{mode}`, plus `pre_plan_mode` when the session enters plan mode. A model or tool payload cannot change the mode, and the sandbox boundary stays the workspace policy. A host without the built-in guard refuses the switch.
- **Plan mode**. A fine-grained session in plan mode only reads and plans. The Core guard allows read tools and the core `bash`, and denies file writes, plugin and server tools and team tools. A tool that is not a core tool is denied even when it takes a core name. Session approvals never answer a call in plan mode, and `allow_session` fails with `invalid` while the session is in it. Each step and call runs with a read-only boundary without network: the hooks, driver and tools of a plugin published under a wider boundary stay out of the run, while the request still lists the same tools and sections, so switching the mode keeps the request prefix. A call to such a plugin tool is denied by policy. The shell runs under the read-only OS sandbox with `GIT_OPTIONAL_LOCKS=0`, so Git reads status without the index lock, and a denial offers no sandbox exception. When the OS sandbox is unavailable the shell refuses to start and points the model to `read`. A call that waited for approval while the session entered plan mode goes on only as a core read or the core shell, and the shell then runs read-only. The receipt of a call that plan mode denied, that the read-only sandbox refused or that found no sandbox records `meta.policy_blocked = "plan"` and still reads as an error to the model. A team run follows its preset and never plan mode.
- **Plan and questions**. The core `update_plan` tool replaces the branch plan with at most 24 items, each with a title of at most 240 characters and at most one `in_progress`. An item without an id takes its position. A plan can also hold only a title and a summary, and a call with no items, title or summary clears it. The call ends like any tool call and never parks the run. The kernel commits the plan with the receipt in `meta.plan` (`{title?, summary?, items, branch_id, updated_node_id, ready_to_implement}`, where `branch_id` names the branch whose run committed it) and logs `PlanUpdated`. The path snapshot reads `plan` from the latest successful receipt on its path, none after a clear, so a fork, a moved head or a rewind shows the plan of its own path. `Prompt` with `plan_implement: true` records `plan_action: "implement"` in the meta of its user node. The core `ask_user` tool asks one question with two to four options (`{question, options: [{id, label, detail?, recommended?}], multiple, allow_custom, placeholder?}`). A team run, a member, a subtask and a run without an interactive host get an error result at once and never wait. An interactive run writes an `awaiting` exec row, logs `UserQuestionRequested`, parks with no `resume_turn_key` and waits for `AnswerUser {addr, op, call_node_id, fingerprint, selected, custom_text?, skipped}`. The kernel checks the fingerprint and the answer against the frozen question, commits `{selected, custom_text?, skipped}` as the result and resumes the run. A retry of the same op returns the first receipt, and `Resolve` never settles a question. The path snapshot lists the waiting questions in `questions`. A cancel ends the wait without a result, and the next turn settles the call as skipped, as after a restart.
- **Session approvals**. `Resolve` with decision `allow_session` allows the call and remembers it for the rest of the session, in memory only and bound to the session uid, the canonical workspace and the host sandbox policy. Another session, a restart, a moved workspace or a changed policy asks again, and approvals across sessions come only from declarative `[[rule]]` entries in `.vf/plugin.toml`. A `bash` call is remembered by program and subcommand only when its command is one program named without a path, with literal arguments and no shell syntax (semicolons, `|`, `&`, `$`, backquotes, parentheses, redirection, globs, `~`, quotes, escapes, `#`, `=` and variable assignments), when no argument names a configuration, manifest, build file, helper program or other directory (`--config`, `--manifest-path`, `--upload-pack`, `-f`, `-u`, `-C` and the like), and when the program is not a shell, interpreter, wrapper, package runner or target-first tool such as `rm` (`parse_safe_simple_argv` in `builtin/guard.rs` lists them with their reasons). An `edit` or `write` below the root is remembered by the real directory of its file and covers files under it, also in a new subdirectory. A file directly in the root is remembered as that one file, so it never covers the workspace. A file blocked by the control path check is never remembered. User-global and session MCP tools (`ExecClass::Mcp`) issue session grants scoped to exact `mcp__<server>__<tool>` (`id` is `mcp:<name>`), while `memory_write`, `session_send`, `session_archive` and workspace project plugins never issue session grants. A call that cannot be remembered fails `allow_session` with `invalid` and stays pending, so the person can allow it once. A remembered approval only answers the question again: every guard still votes, a deny still stands and the sandbox still confines the call. The receipt of a call it let through records the rule label in `meta.approved_by_rule`. A pending approval in the path snapshot carries `session_rule` (`{id, kind, label}`, `kind` is `command`, `dir` or `file`) when it can be remembered, and `session_rules` lists the approvals in force. `DELETE /v1/sessions/{session}/approvals/{id}` revokes one and `POST /v1/sessions/{session}/approvals/{id}/restore` puts a revoked one back. Both return `{session_rules}`, and `id` is percent-encoded in the path.
- **Workspace rules**. Each model request carries the workspace root's `AGENTS.md`, or `CLAUDE.md` when it has none, as a system message after the prompt sections. When a `read`, `edit` or `write` call names a path inside the workspace, the rule file of each directory from below the root down to that path's directory joins the request once, at the end of that call's result inside `<system-reminder>` tags. Backends merge system messages into the first one, so a rule reached mid-path never changes the tokens before that result and the prompt cache keeps its prefix. A rule file over 32 KiB is cut with a line that says so, and a path or rule file that leaves the workspace, also through a link, adds nothing. Rules come from the whole branch path, so a rule whose call a compaction left behind becomes a system message next to the root rules and no handoff drops it.
- **Skills and file completion**. `GET /v1/sessions/{session}/skills` returns `{skills}` with `name`, `description` and `path` for each `*/SKILL.md` under `.agents/skills`, `.claude/skills` and `.vf/skills` whose front matter has a `name`. A file that cannot be read or parsed is skipped. `GET /v1/sessions/{session}/files?q=&limit=` returns `{files}` with at most `limit` (1 to 100, default 100) workspace paths, a directory ending in `/`. An empty `q` or one that ends in `/` lists the direct entries of that directory, directories first, so a client can drill down. Any other `q` ranks every file and directory by exact name or stem, prefix and substring match of the name, then substring and in-order match of the path. In a Git work tree the list comes from `git ls-files --cached --others --exclude-standard` without optional locks or a file system monitor, so `.gitignore` holds. Elsewhere a bounded walk skips `.git`, `target` and `node_modules` and never follows a link. A link whose real path leaves the workspace is left out.
- **Web client drawing**. The browser draws `commands` to `#vf-layer-content` and `overlay` to `#vf-layer-overlay`. The frame tells the host which layers can reuse their pixels. The browser places `#vf-scrim-plate` and the pooled `.vf-float-plate` elements between the plugin surfaces and the overlay canvas, with the scrim below all plates. `SceneBuilder::set_layer` picks the layer, and open clips and layers move with it so each canvas stays balanced. Besides rectangles, lines, text, the spinner and clips, the host draws these commands. `shadow` paints one blurred layer only outside a rounded rectangle, so a translucent shape keeps its own interior. Its `blur` follows the CSS `box-shadow` blur radius. `gradient_stroke` paints a 1 px edge inside a rounded rectangle, shaded from `top` to `bottom`. `path` takes SVG path data in CSS pixels and strokes it with round caps and joins, or fills it when `stroke` is null. `icon` names an entry of the host path table in `web/boot.js`. Each icon is drawn on a 16 px grid, scaled to the largest centered square of its rectangle, with a line width in grid units (1.5 by default). `IconId` in `vf-gpui` lists the same ids, and a unit test keeps the two in step. `linear_gradient` fills a rounded rectangle along any line with color stops, for fade masks and progress tracks. `arc` strokes a circular arc and `polyline` an open line such as a sparkline. `dot` draws a status ring filled from the left by `fill`, 0 hollow and 1 solid. A `text` command may carry `align` (`center` or `right`) to anchor its `x`. Scenes carry no image or font URLs.
- **Web request scope**. Single HTTP intents check the active generation before sending and before applying the reply.
  Session, branch and team requests also check their target. The rail can export, check archives and stop jobs for
  background sessions. A current `401` settles local pending work before prompting for sign-in and discards any
  follow-up intents. A transport failure settles the request locally and leaves the main event stream running.
- **Text input anchors**. Two DOM inputs sit over the canvas. `#vf-composer` is the resident composer `<textarea>` and `#vf-ephemeral-input` the `<input>` of the command palette and inline filters, each placed by its `DomAnchor`. The host never disables or removes either one, because that ends an input method composition and drops the undo stack. A hidden input gets `opacity: 0`, `pointer-events: none` and an off screen `translate3d`, and a hidden composer that holds a composition gives up focus at `compositionend`. A moving anchor keeps its layout box and moves only by `translate3d(0, offset_y, 0)`. The palette makes its input inert and returns focus as soon as it closes. The input text fades with the palette and clears when the anchor goes away. The ephemeral input reports `ephemeral_input`, `ephemeral_key_down` (Enter, Tab, arrows, page keys) and `ephemeral_blur` events, and Escape keeps its Ring 0 route.
- **Stage viewport**. The page sizes and positions a single stage from `visualViewport` when its `scale` is within
  `0.01` of `1`. The canvases, scrim, float plates, surfaces and input anchors share its origin. The host passes
  the stage size and device pixel ratio to Wasm and subtracts the stage offset from pointer, touch and wheel
  coordinates. Visual viewport resize and scroll events schedule a new frame and reset page scroll when the page
  is unzoomed. When a `window` scroll event reports a nonzero offset on an unzoomed page, the host resets page
  scroll to zero synchronously and schedules a frame. If focus leaves a text input without moving directly to
  another text input or a plugin `iframe` and the visual viewport still reflects the keyboard, the next frame
  restores the full window height. During a canvas press, the host holds the stage size and offset steady
  through dispatch of the release event. During pinch zoom, or when the API is unavailable, the stage uses the
  layout viewport at origin zero. The browser handles the device safe area.
- **Canvas input**. Pointer events carry the modifier keys, `buttons`, and on press the `button` and a click count up to 3. A press captures the pointer so a text drag continues outside the canvas. Wheel events carry `delta_x`, `delta_y` and `delta_mode`. `vf_gpui::scroll::ScrollRouter` turns them into pixels, locks them to the dominant axis and gives them to the topmost `ScrollRegion` that can move. A region at its edge passes the wheel to its `chain_parent` only after the wheel pauses for 150 ms. Touch drags lock to one axis after 8 px, follow the finger, and coast to a stop within the chosen region. `vf_gpui::selection::SelectionIndex` maps presses and drags over the painted text spans to a selection by character, word or line, and the host copies `selection_text()` on `Mod+C` when no DOM input holds a selection. `vf_gpui::syntax` colors code lines in eight token kinds.
- **Touch hits**. `vf_gpui::input::hit_test_touch` checks the same draw order as the mouse resolver. A covering scrim or disabled button swallows the touch. Other covering surfaces limit the search to controls drawn above them. Among the centered 44 px minimum targets, a nested control takes precedence over its parent. Remaining targets rank by distance to the original rectangle, then size, then distance to the center. The later draw wins a tie. Tap start and end must resolve to the same target before dispatch.
- **Tree panel**. The Tree panel projects the nodes known to the client. Turns groups a user's turn and preserves the nodes in each row, splitting at branch points and named heads. Forks shows branch points and endpoints. All shows each node in causal order, including every tool receipt. A receipt stays associated with the generation of its tool call. The active path stays on one rail, with separate rails for divergent paths.
- **ACP model and effort options**. New, load, resume and successful config changes return
  the full `configOptions` list. In both modes, repeat `--model` to declare the allowed IDs. The first ID is the
  default and duplicates are removed in input order. Matching is case-sensitive. IDs can use
  `namespace/name`. A single local path stays callable and returns an empty options list.
  Startup rejects a list containing a private ID. The list involves no network discovery.
  A model change resets `thought_level` to `auto`. Responses and Chat Completions offer named
  efforts that the adapter can encode exactly for the chosen model. `auto` leaves the request's
  effort unset. An idle request for the current value adds no history. Running or parked branches
  reject changes with `busy`. An explicit saved selection that the launch list or protocol can
  no longer honor returns `model_config_unavailable` on attach or prompt. Other config keys
  use the normal config command.
- **ACP client behavior**. The harness applies selection requests in wire order. A host that
  reuses a running ACP process needs to send `session/set_config_option` to change its selection.
  Reattaching with the same launch arguments preserves explicit selections on the saved branch.

  ```sh
  vesperforge-harness acp --base-url http://127.0.0.1:8080/v1 --model default --model org/alternate
  ```

- **User MCP configuration**. `serve` and `acp` read `$VESPERFORGE_HOME/mcp.json` at launch, defaulting
  to `~/.vesperforge/mcp.json`. A missing default file is allowed. `--mcp-config FILE` expands `~` and exits
  with status 2 when the file is missing or invalid. The harness reads no MCP configuration from the workspace.
  The top-level `mcpServers` map is global. Each `workspaces` directory has its own map. Aliases of the same
  directory merge, and unavailable directories produce a warning. A scoped server replaces the global server
  of the same name. Set `disabled: true` to disable an entry, including an override.
- **MCP startup and permissions**. Stdio servers take `command` and optional `args`, `env` and `cwd`.
  HTTP servers take `type: "http"`, an HTTP or HTTPS `url` and optional `headers` as a map or name/value
  list. Discovery runs concurrently with a 15-second limit for stdio and 30 seconds for HTTP. An unavailable
  server produces a sanitized stderr warning. Tools register as `mcp__<server>__<tool>`. Plan denies
  them, Ask and Sandbox Auto request approval, and Full Access allows them. Only Full teams can use them.
- **Managed MCP stdio**. Each server uses piped stdio and its own Unix process group. The host clears harness
  credential variables before applying the server environment. It drains stderr and keeps a scrubbed tail of
  up to 4 KiB. Lines have a 16 MiB limit. Numeric IDs match out-of-order responses. Reverse requests receive
  method not found. Cancelling a call sends a cancellation notification. A server exit fails pending calls
  and the next call starts the server again. Shutdown closes stdin, signals the process group and reaps the child.
- **ACP session tools**. The stdio front end accepts Streamable HTTP MCP endpoints supplied on session new, load and resume. A session tool can replace the user-configured tool of the same name. The normal tool guard applies. The HTTP connect, initialize and list requests have a 30-second limit, the initialized notification has a 5-second limit and discovery as a whole has a 60-second limit. Each tool call has a 900-second total limit that includes reading the response body. Turn cancellation stops in-flight tool calls. Disconnect and overlay replacement close the previous mount and cancel its requests.
- **MCP responses**. SSE accepts explicit and default `message` events, joins their `data` lines and ignores other event types. JSON-RPC errors report the remote code and up to 256 characters of sanitized message. The harness drops the message when it detects a transport dump and omits JSON-RPC error data. It scrubs known credentials and session IDs from diagnostics and tool output, including decoded and escaped query credentials. Short values match as whole tokens.
- **ACP images**. `promptCapabilities.image` is true. A prompt `image` block with base64 `data` and a PNG, JPEG, WebP or GIF `mimeType` is stored in the blob store and reaches the kernel as a `blob` content part, the same way a web upload does. Other image types, data that is not standard padded base64, audio and binary resources fail with invalid params.
- **ACP turn usage**. The prompt result sums input, output, cache reads and cache writes over the root run and its descendant runs. Current context usage remains tied to the root's last model call. Input counts only uncached tokens. When the model provides usage, the total includes all four categories.
- **Usage in the snapshot**. The path snapshot's `usage` object keeps the latest reported input, output, cache read and cache write counts. Input counts uncached prompt tokens. The collector merges the reports for a model call and subtracts cache reads and writes from its prompt total once. Missing counts stay unknown. The snapshot uses the selected model's window for `size` and reports `model_metadata` or `unknown` in `window_source`. A subscription's `UsageUpdated.size` uses the model that produced that event, including in replay. A background task refreshes successful model lists and retries failed requests. Snapshots and usage events use available metadata without waiting for a request.
- **Layering checks**. `crates/vf-harness/tests/architecture.rs` fails when `src/kernel/` or `src/ext/` references a front end or an HTTP crate, when `vf-harness-proto` contains a transport word, when a child inherits stdio or when `Secret` gains a printable or serializable trait.
- **Session list**. `GET /v1/sessions?archived=&limit=&after=` returns `{sessions, archived_count, next?}`. The archive count covers every listed archived session before pagination. Each row has `uid`, `workspace`, `title`, `archived`, `meta_rev`, `branch_count`, `preview`, `status` (`asks_you`, `running`, `failed` or `idle`), `running_jobs` and `updated_ms`. A row includes `source_workspace` when it was opened in isolation and `run_started_ms` when the newest running run has a recorded start. An idle, unarchived session outside a team shows `asks_you` when its permission mode is `plan` and its active branch has a plan ready to implement. The plan must come from that branch, with no user message after its receipt. A team row includes `team` (`{id, members, running_members, last_from?}`). Rows sort by the last time a branch moved, then by session, and `next` continues a page. A row without a title a person set shows the start of the first user message, and an empty title means the session has no messages. A team shows up once, as its lead. Its status and time cover every member, `asks_you` includes a post to the person that asks for a reply nobody gave, its preview is the newest post of the main view and never a member's own output, and without a title it shows the brief. `PATCH /v1/sessions/{session}` takes `{expected_meta_rev, title?, archived?, cwd?}` and nothing else. It fails with `session_meta_stale` when the metadata changed since it was read, with `run_active` when a session to archive has a live run, and with `member_session` for a team session, except a title set on a lead, which renames the team. Updating `cwd` validates the target path and requires an empty, unarchived, non-isolated single-branch session with no runs, no non-config nodes and no running background jobs (returning `409` `session_archived`, `session_not_empty`, `session_isolated` or `workspace_busy` otherwise), updates `workspace_root` and `meta_rev` atomically, and emits a `session_meta` document patch containing `workspace` and `meta_rev`. No generated title or `set_title` call replaces a user title. A title, archive flag or workspace change alone never moves a head, a branch revision or the sort time. A prompt to an archived session clears the archive flag, bumps `meta_rev` and records a `session_meta` document patch with key `archived` and value `false` in the transaction that opens the turn.
- **Workspace validation and directory completion**. `validate_workspace` expands `~`, checks that the path is an existing directory (`400` otherwise), canonicalizes it, and rejects `/`, `$HOME`, any bidirectional overlap with `data_dir`, `$VESPERFORGE_HOME` itself and `$VESPERFORGE_HOME/{state,models,cache,logs}` with `409 workspace_overlap` while allowing `$VESPERFORGE_HOME/workspace` and normal project folders. Session open, isolated open, team member copies and empty-session workspace switching all call `validate_workspace`. When `POST /v1/sessions` receives an empty `cwd` or `"."`, `serve` uses the process working directory when `--service` is off and the directory passes `validate_workspace`, and otherwise creates and uses `--default-workspace`. `GET /v1/fs/dirs?prefix=&limit=` sits inside the authentication guard with `Cache-Control: no-store`, expands leading `~` (defaulting empty `prefix` to `"~/"`, rejecting non-absolute paths with `400`), lists direct matching subdirectories without calling `stat` or `realpath` on regular child directories, hides dot-entries unless the name prefix starts with `.`, omits `data_dir` and `$VESPERFORGE_HOME/{state,models,cache,logs}` and their children, marks traversable ancestor directories (`$HOME`, `$VESPERFORGE_HOME`, ancestors of `data_dir`) with `selectable: false` and valid targets with `selectable: true`, sorts case-insensitively, caps `limit` to `1..=50` (default `20`), and returns `{dirs: [{path, display, selectable}], has_more}` (returning an empty list on `NotFound` or `PermissionDenied`).
- **Agent titles**. A run names its own session with the core `set_title` tool. The kernel commits the title in the transaction of the call's receipt: it trims and checks the title as for a person's rename, sets `title_source` to `agent`, bumps `meta_rev` and logs a `session_meta` document patch so lists refresh at once. It never moves a head, a branch revision or the time the list sorts by. A title a person set stays, an archived session keeps its title, and a synchronous subtask never names its parent. In a team only the lead names the team, and other members never see the tool. The call only names the session, so it never asks for approval.
- **Generated titles**. When a root run ends done and its session completed three user turns, the kernel claims the one generated title of a session nobody named in the transaction that closes the run. The claim sets `title_attempted`, so a crash, a failed request or a later turn never makes a second request, and a team member never claims one. The title is made in the background, outside every lease and transaction, through `TitleGenerator`, the one place a title request starts. The built-in adapter sends one plain request on the run's model with no tools, no cache key and no earlier response to continue. The request carries the first three turns as the person saw them: each user message and the answers to it, clipped to 400 characters. It never carries reasoning, tool calls or results, attachments or host sections, and a team lead contributes only what it sends to the person. The kernel keeps the first line of the reply without a label, quotes or markup, at most 80 characters. It commits the title as `generated` only while the session is still untitled, unarchived and at the `meta_rev` of the claim, and logs a `session_meta` document patch. A title a person sets always wins, a run's `set_title` can still replace a generated title, and a failed request leaves the session untitled, so the list keeps showing the first user message.
- **History**. The core `history(kinds?, query?, node?, before?, limit?)` tool reads earlier steps of the caller's own conversation. The kernel reads the committed path from the call's parent node up to the root of the session, past checkpoints, and never a sibling branch, another session or a draft. A `node` or a cursor off that path fails as not on this path. Each node first passes the kind filter and becomes its visible text, and only then does `query` match it literally. The kinds are `user`, `assistant`, `tool_call`, `tool_result`, `message` and `checkpoint` by default. A `message` entry is a post the session adopted (`in`) or a `send` that went out (`out`, with `to`), and a successful `send` shows as a `message` instead of a `tool_call`. `reasoning` shows only when a call names it and only as its visible body. A reasoning block kept only as provider data is unavailable, and provider opaque data and call signatures never show. An override shows beside the text it revises, and the revised node names it. The result of an earlier `history` call shows as a placeholder, so reading it again never brings back what an earlier filter allowed. A page lists at most `limit` entries (8 by default, 20 at most) newest first, each with a node id, its kind and an excerpt of at most 512 bytes, and the whole page stays within 8 KiB. `node` reads one entry in full, in pieces that each fit a page. The `next` cursor binds the kinds, the query, the node and the path, and a cursor from another filter or branch fails.
- **Cross-session tools**. The `core.session` plugin exposes `set_title` plus four cross-session tools: `session_list(status?, workspace?, limit?, after?)`, `session_read(session, limit?, include_tools?)`, `session_send(session, message)` and `session_archive(session)`. `session_list` returns active, archived or all sessions with `total_count`, optional workspace filtering (`"."` for the current workspace) and cursor pagination. `session_read` returns recent turns of a single-agent session (optionally including tool summaries) or recent posts and member roster of a team lead, capped at 24 KiB of valid JSON by dropping oldest items first and truncating a single oversized body at a UTF-8 boundary. Reading a subordinate worker directly is allowed only for its own team lead and otherwise returns an error naming the team lead. `session_send` caps `message` at 32 KiB, escapes `<session-message>` and `<system-reminder>` tags in the payload, and wraps it in a `<session-message from="..." title="..." hop="N">` envelope. To a single-agent target, `session_send` writes a `NodeKind::Inject` node with clean `from_title` and `message` metadata (opening an idle turn, waking a parked driver, or enqueueing in `steer_queue` with `meta.from_session` without preempting streaming or auto-denying pending approvals) and deduplicates replays by `from_call`. To a team lead, it writes a team `message` with `source_node = Some(call_node)` so it lands in `activity`, keeps pending human questions open, checks `receive_external`, and charges `team.wakes`. Subordinate team workers, subtasks and non-main branches cannot call cross-session write tools. `plan` mode and `ReadOnly` teams deny them. Single-agent `ask` and `sandbox-auto` sessions require per-call confirmation with no `allow_session` rule. A `WorkspaceWrite` team lead can target only sessions in the same canonical effective workspace whose authority tier (including `pre_plan_mode` while in `plan` mode) is at most `WorkspaceWrite` and that hold no remembered command, MCP, actuation or outside-workspace session approvals, and denies all other targets (re-verified inside the write transaction). Cross-team `send` enforces the same workspace and tier boundaries first (failing closed before hop and `reply_to` checks) and checks the maximum hop across both sender and lead while allowing at most one non-`needs_reply` `reply_to` answer per inbound `needs_reply` question. `session_send` requires a persistent host with `background_jobs` (`serve`) and stays hidden and refused in `run` and `acp`. A human-anchored hop scan limits cross-session sends to `MAX_SESSION_SEND_HOPS = 1` across `session_send`, cross-team `send`, worker `inject` replies, `job_wake` turns and compactions until a direct human turn resets the count. `session_archive` is not hop-limited by design, requires an idle target with no running background jobs, a clean Git worktree and no unapplied team member copies, and never uses `force`. Recoverable target and workspace errors return tool errors rather than failing the caller run.
- **Web route contract**. `crates/vf-harness/tests/web_contract.rs` compares the contract table with the router declarations in both directions, with one entry per path and method. For each authentication and static asset configuration, it sends an unregistered method to each sample path and checks for a 405 response whose `Allow` header lists all enabled methods. GET also allows HEAD. Unknown paths and paths with no enabled methods return 404.
- **Context cache probe**. `POST /v1/sessions/{session}/branches/{branch}/context/probe` estimates prompt cache reuse for a branch without running inference or mutating session state. The route sits behind the web authentication and same-origin guard, accepts an optional JSON body `{"head": <node_id>, "handoff": <bool>}` within a 16 KiB body limit, and enforces a router-wide concurrency cap of 8 in-flight probes (returning HTTP 429 when full). When `head` is given, the kernel verifies that the node lies on the branch path before projecting the prefix. When `handoff` is true, it projects the same tool-free handoff request compaction would send. `AdapterModel::probe_context` encodes the request with the same codec as a real turn and posts `{"api", "request"}` to the upstream `/vf/v1/cache/probe` endpoint. Unsupported protocols, HTTP 404/405 or non-2xx replies, network errors, and non-serve endpoints degrade to `status: "unknown"` with `null` counts. The response returns `{"status", "input_tokens", "reusable_tokens", "head_node_id", "branch_rev", "model"}` with `Cache-Control: no-store` so clients can discard stale estimates whenever the branch moves or the model changes.
- **Side questions**. `POST /v1/sessions/{session}/branches/{branch}/btw` with `{"question", "head"?}` (64 KiB body limit, at most 4 at once per router, HTTP 429 when full) answers a side question about a branch as a stream of `BtwFrame` events (`started`, `reasoning_delta`, `token_delta`, then `done` or `error`) with `Cache-Control: no-store`. The kernel moves `head`, or the branch head, back to the nearest complete turn boundary: the longest path prefix that answers every tool call it holds and does not end on a reasoning node. A tool batch that still runs or waits for approval keeps the boundary before the batch. `started` and `done` carry that node as `anchor_node_id`. The request projects the path up to the anchor with the tools and rules of a run step, adds the question as a user message after a fixed reminder, and sets `ModelRequest.disable_tool_calls` and `ephemeral_store`: `AdapterModel` sends the same `tools` with `"tool_choice": "none"`, so the prompt prefix matches a run step's, and on the Responses protocol `"store": false`. The answer counts as a generation of the session and its team. It writes no node, run, change log row or lease, so an active run on the branch goes on and the branch head, revision and log stay the same. Closing the connection drops the model stream. `KeepBtw {addr, op, anchor_head, name?, question, answer}` checks in one write transaction that `anchor_head` belongs to the session and is still a complete turn boundary, then writes a `user` and an `assistant` node with `meta.source = "btw"` under it and a new branch at revision 1 named `name` or `btw-<short id>`. It returns the new branch and the assistant node, and no branch head moves.
- **Reviews**. `POST /v1/sessions/{session}/branches/{branch}/review` with `{"focus"?}` or an empty body (16 KiB body limit, unknown fields rejected) starts a clean-context review of the session workspace's changes and answers at once with `ReviewStarted` (`review_id`, `status`, `empty_diff`, `review`). The review reads the same `GitDiffView` as `GET /v1/sessions/{session}/diff`, against the session's base. A workspace without changes or baseline starts nothing, calls no model and answers `empty_diff: true` with status `completed` and no review. A run of the session that is running or fenced refuses the start with `409 session_running`, a file rollback that writes the workspace with `409 rollback_active` and a running review of the branch with `409 review_running`. Background jobs do not block it. At most 2 reviews run at once per process (`429 rate_limit`). The model request holds only a fixed review prompt with the rule files of the workspace root and of each changed directory, the unified diff (192 KiB in all, shared evenly between files with at least 4 KiB each, a cut file says so) and the focus note. It never projects a node of the branch. It uses the branch's model selection, `ephemeral_store` and its own cache key `review:<session>:<review>`, so the branch prompt cache stays as it is. The model has at most 6 steps with `read`, `bash` and `report_finding`, and the last step offers only `report_finding` after a note that it is the last. Every guard votes on `read` and `bash` as in plan mode and only an allowed call runs, under a read-only sandbox without network that takes no writer lease (`GIT_OPTIONAL_LOCKS=0`). A review shell command runs at most 15 seconds. `report_finding {severity: "issue" | "suggestion", path?, line?, end_line?, body}` joins the parts of `path` with `/`, refuses a path that leaves the workspace, starts at a root or names `.git`, and asks for a changed path or an existing file that is not a directory. A line needs a path and `end_line` follows `line`. Each accepted finding commits at once with the `file_diff_hash` of its file and goes out as `review_updated {session_uid, branch_id, review}` on the branch's `/events` stream. The event is volatile and carries the whole `ReviewView`. A review keeps at most 64 findings. A final reply without findings that does not say `NO_FINDINGS` becomes one `suggestion` finding without a path. A review whose steps run out with no finding ends `failed` with `review reached the step limit before concluding`, and one with findings ends `completed`. `diff_truncated` is true when the prompt left out lines of some file's diff, so an empty review is not a full pass. Reviews live in `branch_review` and `branch_review_finding`, one review per branch, and a new review replaces the previous one. They write no node, run, change log row or lease and add no session. The branch snapshot carries the latest review as `review`, and `GET .../review` returns `{"review": ReviewView | null}` with `Cache-Control: no-store` for a client that missed the last event. A client drops a file finding once the diff's `file_hashes` holds another hash for its path. `POST .../review/{review_id}/cancel` stops a running review at once and keeps its findings. Cancelling an ended review changes nothing. Archiving a session or removing its worktree cancels its running reviews. `PATCH .../review/findings/{finding_id}` with `{"status": "open" | "steered" | "dismissed"}` stores a person's choice, which can go back to `open`. A start marks the running reviews of a dead process as `failed`. The answers of these routes are `ReviewView`.
- **Cross-session search**. `GET /v1/search?q=&limit=&session=&include_archived=` returns `{status, total, hits}`. `status` is `ready` when the index holds every committed row, `indexing` while a rebuild runs and the hits come from the rows indexed so far, and `unavailable` when the index could not read new rows. A blank `q` returns no hits. `limit` is 1 to 50 (default 20) and archived sessions count unless `include_archived=false`. The in-memory index (`memory-indexer`, hybrid exact, pinyin, prefix, substring and fuzzy recall) holds session titles and the text of `user`, `assistant`, `summary` and `compaction` nodes, at most 64 KiB of each. Reasoning, tool calls, tool results and control nodes never enter it. It keeps terms and byte positions only, so the text stays in SQLite. A title hit weighs 1.6 times a message hit. The index lock and the database are never held together: a search ranks up to three candidates per hit under the index lock, checks them on a pooled read only connection, where a node no branch reaches any more after a rewind or a moved head is dropped and a reachable node names the active branch first, then highlights the text under the index lock, with the matched terms of the text clause resolved once for all hits. Each hit carries `kind` (`session_title` or `node`), the session's `title`, `workspace` and `archived`, `branch_id` and `branch_name`, `node_id` and `node_kind` for a node, `updated_ms` and `score`, a one line `snippet` of at most 160 characters around the first match with its UTF-8 byte `highlights`, and a `preview` of the matched line and one line on each side with their line breaks, at most 280 characters, with its UTF-8 byte `preview_highlights`. A background thread indexes rows the kernel commits, and each search first indexes the rows committed since the last sync. `search.idx` is a checkpoint of the index and `search.watermark.json` the last node, change log row and session it holds. Both are written through a temporary file and a rename after 64 changes or 30 seconds, and the index is optimized once 4096 dead terms pile up. A start loads the checkpoint and indexes only newer rows. A missing, damaged or foreign checkpoint, or a watermark ahead of the database, rebuilds the index from SQLite and never stops the start.
- **Run progress**. `RunProgress` is a volatile event like a delta. Its `stage` is `loading_weights`, `prefilling`, `decoding` or `running_tool`, and `completed`, `total`, `percent` and `detail` appear only when a backend reported them. The kernel sends `prefilling` when a model request leaves, `decoding` with the first streamed output of a step and `running_tool` with the call names when a tool batch starts. `AdapterModel` sends `X-Vesperforge-Progress: 1` on OpenAI Responses and Chat Completions streams to opt in to chunked `response.vf.progress` updates, forwards each well-formed `response.vf.progress` stream event (`{stage, completed, total, percent, detail}`) and drops a malformed one. While an OpenAI style request waits for its response head for more than 250 ms, it reads `GET {base}/models/{id}` every 250 ms. A snapshot with `state: "loading"` sends `loading_weights` with `load_progress_pct` as the percent, and the response head that follows sends `prefilling`. A snapshot without `state` stops the reads for that request. The kernel never derives a count from elapsed time.
- **Shutdown**. When `serve`, `acp` or `run` exits, the kernel rejects new runs and ends the branch, team and side question event streams. It records this instance's active runs as `interrupted` and cancels its chat image tasks. Global image tasks stay open for the next start. It sends `SIGTERM` to live job and plugin process groups and allows 250 ms before it sends `SIGKILL`. It closes MCP stdin to let servers reap their children and signals groups whose servers stay open. It saves the search index and requests a passive SQLite WAL checkpoint after the drain.
- **Model termination**. Each assistant node records the provider's finish reason in `meta.finish_reason`. The value is `stop`, `tool_calls`, `length`, `content_filter` or `unknown`. A `length` reason records that the provider hit an output or context limit.
- **Model warm**. `POST /v1/models/{id}/warm` asks the backend to load a catalog model. `AdapterModel` posts to the upstream `/vf/v1/models/{id}/load` and answers `200` with `{"supported": true, "status": <state>, "load_progress_pct"?}`. A model outside the catalog, a non OpenAI protocol, HTTP 404, 405 or 501, or `unsupported_capability` answers `200` with `{"supported": false, "status": "unsupported"}`. Any other failure answers `502` with `status: "failed"`.
- **Model list and evict**. The background model list read keeps each catalog model's lifecycle fields from the upstream `GET /models` next to its window. `GET /v1/models` reads that list again at once and answers `{"models", "wired_limit_bytes"?, "reachable", "error"?, "models_dir"?, "endpoint"?, "config_path"?}` with `Cache-Control: no-store`. When the upstream endpoint is unreachable, times out or returns a non-2xx reply, `reachable` is `false` and `error` carries the reason. `models_dir` passes through the upstream `models_dir` when present and stays omitted otherwise. `endpoint` reports the sanitized configured base URL without userinfo or query parameters, and `config_path` is populated only for loopback endpoints (from the upstream reply or `<vesperforge_home>/vesperforge.toml`). On HTTP 200, `reachable` is `true` and dynamic catalog mode updates its selectable models and default selection from `data[].id`. It skips entries whose `capabilities.chat` is false and entries whose `kind` is `image` or `upscale`. Omitting `--model` is allowed only for `responses` and `chat` protocols. `POST /v1/models/{id}/evict` posts to the upstream `/vf/v1/models/{id}/unload?drain=true`, so running requests finish first, reads the list again and answers `{"supported", "status", "models", "wired_limit_bytes", "reachable", "error"?, "models_dir"?, "endpoint"?, "config_path"?}`. It maps unsupported endpoints and failures like the warm route.
- **Reply timing**. Every model step persists `ttft_ms`, `prefill_tokens`, `prefill_ms`, `decode_ms` and `duration_ms` into `generation`, including reasoning-only or tool-call-only steps without an `assistant` text node. An `assistant` node (or `reasoning` / first `tool_call` node when no `assistant` node is emitted) also carries `meta.ttft_ms`, `meta.prefill_tokens`, `meta.prefill_ms`, `meta.prefill_tok_s`, `meta.decode_tokens`, `meta.decode_ms`, `meta.decode_tok_s` and `meta.tok_s` (matching `decode_tok_s`). `UsageUpdated` and the snapshot's `usage` carry `prefill_tokens`, `prefill_ms`, `prefill_tok_s`, `decode_ms` and `decode_tok_s`. Session speed sums (`SpeedTotals`: `prefill_tokens`, `prefill_ms`, `decode_tokens`, `decode_ms`, zero fields left out) come from the `generation` rows of the session, which compaction and rollback keep. A call adds its prefill pair only when both `prefill_tokens` and `prefill_ms` are above zero, so cache hits add nothing, and its decode pair only when both `tokens_out` and `decode_ms` are above zero. Each rate divides the summed tokens by the summed time, rounded to one decimal. The path snapshot carries the sums of the whole session in `session_speed`, and each `UsageUpdated` carries them in `session_speed` from the transaction that wrote its generation. Side requests send no event, so their calls show in the next event or snapshot. The collector prefers backend `vf_timings` when reported and falls back to client stream timestamps (`(output - 1) / decode_s` over at least 50 ms for decode, and uncached input over at least 20 ms and 64 tokens for prefill on protocols whose `MessageStart` precedes prefill). Any unmeasured field is left out.
- **Session tree navigator, bookmarks and turn details**. Solo sessions expose a full causal tree view and on-demand per-turn inspection while keeping team member sessions strictly isolated (`409 member_session`):
  - `GET /v1/sessions/{session}/tree?branch=&limit=` returns `SessionTreeView` (`session_uid`, `active_branch`, `active_head_node_id`, `tree_rev`, `branches`, `nodes`, `total_nodes`, `truncated`) with `Cache-Control: no-store`. It covers all named branches and detached tips left behind by earlier `MoveHead` operations, aggregated into lightweight `TreeTurnNode` items with compact intra-turn `items` (`Assistant` and `ToolCall` skeletons) and trailing meta nodes (`Config`, `FileRollback`, `PluginStatePatch`) folded so detached tips never show empty replies (default and max `limit` is 500). Team sessions are rejected with `409 member_session`.
  - `GET /v1/sessions/{session}/tree/preview?target=&placement=&branch=` returns read-only `TreeNavigatePreview` (`lca_node_id`, `leaves_turns`, `leaves_has_reply`, `joins_other_line`, `restore_files`, `conflicted_files`, `other_line_modified_files`, `running_jobs`) for any target node in a solo session without write locks. Team sessions are rejected with `409 member_session`.
  - `POST /v1/sessions/{session}/tree/navigate?branch=` accepts `TreeNavigateRequest` (`target_node_id`, `mode: "rewind_in_place" | "fork_branch"`, `placement: "before" | "after"`, `branch_name?`, `expected_rev?`, `restore_files`, `summarize_abandoned`, `summary_focus?`). It rejects team sessions with `409 member_session`, stale `expected_rev` with `409 stale`, and active runs with `409 run_active`. When `restore_files` is true, it reuses the safe `rollback.rs` pipeline (`tracked_range` + `Target::open_for_write` + `target.replace`, rejecting running workspace jobs with `409 background_job_running`, skipping `Image::Unavailable`, and settling disk I/O outside the SQLite write lock under `lock_file_write`) to restore only files modified in `(LCA .. current_head]` without replaying target-line writes and records an auditable `NodeKind::FileRollback`. When `summarize_abandoned` is true and the abandoned segment is non-empty, the navigation commits immediately and starts a fenced lightweight `branch_summary` run at the destination head that appends `NodeKind::Summary` asynchronously if the head remains unchanged (steer rejects with `409 conflict`, a new user `Prompt` atomically fences and cancels the summary run, and failure leaves the completed navigation intact). The route returns `NavigateTreeResponse` (`branch_id`, `head_node_id`, `rollback_node_id?`, `summary_run_id?`, `summary_node_id?`, `abandoned_turns`, `prefill_prompt?`, `prefill_blobs?`) flattened alongside `snapshot`.
  - `PUT /v1/sessions/{session}/nodes/{node}/label` (and session-scoped `KernelCommand::LabelNode`) sets or clears a bookmark label (up to 64 characters, empty or `null` clears) in `node_label` without mutating `node`, and emits `DocPatch` plus `ServerEvent::TreeUpdated { session_uid, tree_rev, updated_siblings?, turn_summary? }`. `Fork`, `MoveHead`, new sibling turns, and run completion also emit `TreeUpdated` with incremental `updated_siblings` and `turn_summary`. Team sessions are rejected with `409 member_session`.
  - `PathSnapshot` and live SSE `NodeCommitted` events truncate inline `NodeKind::ToolResult` bodies over 4 KiB to a UTF-8 safe 4 KiB preview with `body_bytes` and `body_truncated: true` and leave live `ExecOutputDelta` streaming untouched. Local stdio front ends (`acp` and `run`) subscribe with `PayloadMode::Full` so committed tool results arrive untruncated from the read pool. If the read fails, both cancel the run. The CLI exits with `1` and reports `node_body_unavailable`. ACP returns an error with `data.kind` set to `node_body_unavailable`. `PathSnapshot` also includes `turn_summaries: Vec<TurnSummary>` (`turn_node_id`, `tip_node_id`, `prompt_tokens = uncached_in + cache_read + cache_write`, `uncached_in`, `tokens_out`, `cache_read`, `cache_write`, first-step `ttft_ms`, token-weighted `prefill_tok_s`/`decode_tok_s` from the turn's `speed` sums, `duration_ms`, `tool_count`, `changed_files`, and inline `siblings: Vec<SiblingTurnRef>` for `< 1/2 >` branch switching).
  - `GET /v1/sessions/{session}/turns/{turn_node_id}?tip=&branch=` and `GET /v1/sessions/{session}/branches/{branch}/turns/{turn_node_id}?tip=` return `TurnDetailView` with `Cache-Control: no-store` for any turn in the session (walking upward from `tip` when provided for zero DAG ambiguity, and read-only on team member sessions): the turn prompt, bookmark label, `TurnSummary`, ordered per-step reasoning/text with node IDs, model/effort, `TurnStepTelemetry`, full tool call arguments, structured `approval_source`, `exit_code`, `changed_file` summary, and inline `output` (capped at 2 MiB with `output_total_bytes` and `output_truncated`), plus historical `files` (`{diff: GitFileDiff, call_node_ids}`) reconstructed directly from `fs_write_file` and `assetpack` blobs independent of the current workspace `git diff HEAD`.
  - `GET /v1/sessions/{session}/nodes/{node}/raw` streams the raw untruncated `node.body` directly from SQLite as `text/plain` with UTF-8 encoding with `Cache-Control: no-store` (read-only for both solo and team member sessions) so clients can copy outputs larger than 2 MiB without JSON wrapping.
- **Native desktop shell**. On Apple silicon, `vf-desktop` drives `vf-gpui` and `vf-web` directly through `winit`, `CAMetalLayer`, thin `objc2-metal` bindings and `CoreText` without a WebView or `wgpu`. The binary embeds a `dev.vesperforge.desktop` `Info.plist` bundle identifier to keep its Metal shader cache isolated from the inference engine, suspends its event loop whenever `next_timer_ms` is absent, builds a compact release binary with `--profile desktop-release`, and exposes `--help`, `--version`, `--connect`, `--data-dir`, `--token-env`, `--theme`, `--size`, `--demo`, `--open-url`, `--check-idle-cpu`, `--bench-scenes` and `--capture-demos` entry points. For local coexistence, `vf-desktop` probes `<data_dir>/locks/daemon.lock` and reads the `0600` `locks/serve.json` pointer (or spawns an independent `vesperforge-harness serve --service` daemon when unlocked) so desktop and Web clients share one active `SessionKernel` over the same HTTP/1.1, WHATWG SSE and `NSURLSession` HTTPS transport without concurrent SQLite writers. Native input runs on a pure Rust `TextEditState` with CJK IME `NSTextInputClient` routing and two-plane Metal `DomAnchor` compositing (Stage 1 content under scrims and Stage 4 overlays above floating plates). Media and file workflows use system `ImageIO` `/blob` decoding, `NSPasteboard` text, image and file paste, real-path file and folder drag and drop, and native open, save and reveal panels. Desktop presence integrates a native `NSMenu` bar with reclaimed shortcuts (`Cmd+N`, `Shift+Cmd+N`, `Option+Cmd+N`, `Ctrl+Cmd+N` for a new window, `Cmd+W` layered unwind and Dock-resident last-window hide without stopping the background daemon, `Cmd+L`, `Cmd+,`, `Cmd+K`, `Cmd+B`, `Option+Cmd+B`, and `Cmd+`/`Cmd-`/`Cmd+0` persisted font scaling), Dock tile badge aggregation, `NSAppleEventManager` `'rapp'` reopen and `Show Main Window` wakeups, `.app`-bundle-guarded `UNUserNotificationCenter` away notifications, `keychain.rs` `Security.framework` bearer token storage with native secure prompt and `SignOut` cleanup, and unsigned `Vesperforge.app` and UDZO `.dmg` assembly via `tools/package-macos-app.sh --dmg`. Deep links under the `vesperforge://` scheme (`session`, `team`, `open` and `new`, with no `worktree` query key) enter through macOS `'GURL'` AppleEvents or `--open-url`, pass strict default-deny validation with zero desktop filesystem I/O (rejecting control, bidirectional override and zero-width characters while delegating directory existence and canonicalization to daemon `validate_workspace`), activate the application and route across cold boot or existing MRU windows. Unmatched `open?path=` links and all `new` links show an in-window confirmation toast with an `Open` action button (displaying the sanitized top-level and final directory segments up to 80 characters and expiring after 15 seconds) before issuing `ClientIntent::NewSession`, while known-workspace `open?path=` links route directly to the existing unarchived session, batch draining caps window-creating or session-creating links at one per batch and cold-start creation failures fall back to the default session. Multiple in-process workbench windows share one `MetalContext` (`MTLDevice`, `MTLCommandQueue`, compiled MSL pipelines and samplers) and one resolved daemon endpoint while isolating each window's `CAMetalLayer`, glyph atlas, offscreen blur textures, `VfWebApp` state and `LiveTransport` SSE stream. Users open parallel windows via `File -> New Window` (`Ctrl+Cmd+N`) or `Cmd+Click` on a left-rail or command-palette session row, with dynamic native titles, cascade offsets, secondary-window destruction versus last-window Dock hide, session-deduplicated Dock badge aggregation across windows, and cross-window bearer token and away-notification synchronization.

## 12. Distribution and Source Builds

Starting with v0.0.56, `brew install vesperforge` installs the harness and
inference binaries together on Apple silicon with macOS 26.2 or newer. You can
also download `vesperforge-<version>-aarch64-apple-darwin.tar.gz` and its
`.tar.gz.sha256` from the same GitHub release. Verify the checksum with
`shasum -a 256 -c`, unpack the archive and run `bin/vesperforge-harness`.
The executable embeds the Web client and connects to a model endpoint you
provide. It runs independently of the Apple MLX libraries bundled for the
inference binaries.

```sh
bin/vesperforge-harness --version
bin/vesperforge-harness serve --base-url http://127.0.0.1:8080/v1 --model default
```

The default listen address is `127.0.0.1:7878`. Set `VF_HARNESS_TOKEN` for a
non-loopback listener. API clients then send `Authorization: Bearer <token>`.
The browser sign-in form sets an `HttpOnly`, `SameSite=Strict` session cookie
for the app, live events and Recovery. Each protected listener keeps up to 128
browser sessions. A session expires one hour after sign-in, and a restart
requires sign-in again. Signing in with a current cookie replaces that session.

The Web branch snapshot sets `can_sign_out` to true for a request authenticated
by a browser session cookie and false for Bearer or tokenless requests. To sign
out from the app, submit a same-origin browser form to `POST /auth/logout?app=true`.
The listener revokes the current browser session, closes its event streams,
clears its cookie and redirects to the sign-in form at `/`. The Recovery form
submits `POST /auth/logout` and returns to `/recovery`.

In Recovery, **Sign out** ends the current browser session. **Revoke all
sessions** ends all browser sessions on the listener and asks each browser to
sign in again. Both actions close the affected event streams. Session revocation
preserves workspaces, conversations, root Bearer access and plugin asset tickets.
Use a trusted HTTPS entry point for remote browsers. A listener without a token
accepts only loopback connections and omits the browser session controls.

`serve` uses an explicit `--web-dir DIR` when supplied. It reads that
directory live and returns 404 for missing files. Without an override, an
`embed-web` build serves the bundled client. Other builds serve the API and
`/recovery`. Every build serves Recovery through the same authentication
guard and keeps it independent of Wasm. Embedded files carry content-based
ETags and require cache revalidation.

Project plugin surfaces and their packaged assets are bound to the workspace
trust hash. The browser opens each surface in an opaque-origin frame. An
authenticated entry URL redirects to a session and plugin scoped asset path.
The asset ticket authorizes only that plugin's static resources and lets
relative imports work inside the frame. Recovery preserves the open session
and branch and can disable the project's plugins for that session.

### Source development

A default harness build requires Rust and has no Wasm build step. To run the
Web client from a checkout, install the `wasm-bindgen-cli` version locked in
`web/Cargo.lock` (currently `0.2.130`) and generate the browser package.

```sh
cargo build -p vf-harness --release --locked
rustup target add wasm32-unknown-unknown
cargo build --manifest-path web/Cargo.toml -p vf-web --target wasm32-unknown-unknown --release --locked
wasm-bindgen --target web --out-dir web/pkg web/target/wasm32-unknown-unknown/release/vf_web.wasm
target/release/vesperforge-harness serve --base-url http://127.0.0.1:8080/v1 --model default --web-dir web
```

### Building a standalone executable

Generate the browser package into a fresh directory and stage the six
allowlisted files. Builds that enable `embed-web`, including harness
`--all-features` builds, require the absolute path to this staging directory
at compile time.

```sh
cargo build --manifest-path web/Cargo.toml -p vf-web --target wasm32-unknown-unknown --release --locked
assets=$(mktemp -d)
wasm-bindgen --target web --remove-name-section --remove-producers-section --out-dir "$assets/bindgen" \
  web/target/wasm32-unknown-unknown/release/vf_web.wasm
tools/release.sh stage-harness-web "$assets/bindgen" "$assets/stage"
MACOSX_DEPLOYMENT_TARGET=26.2 \
VF_HARNESS_EMBED_WEB_DIR="$assets/stage" \
  cargo build -p vf-harness --bin vesperforge-harness --features embed-web --release --locked
```

Run the browser checks with Node 24 and headless Chromium. These commands
exercise the embedded client. Add `--web-dir web` to exercise the client
from the checkout instead.

```sh
node tools/harness_web_e2e.mjs --harness-bin target/release/vesperforge-harness
node web/harness_slash_e2e.mjs --harness-bin target/release/vesperforge-harness
node tools/harness_interaction_e2e.mjs --harness-bin target/release/vesperforge-harness
```

The Web shell uses the browser language for the document and its hidden measurement canvas so the system can choose the same Han glyphs for drawing and measuring. The visual fixture runner uses `en-US` by default and `zh-CN` on the document and measurement canvas for `cjk-mixed-prose`. Linux CI installs `fonts-noto-cjk` before it runs Chromium and verifies that both canvases return identical widths for mixed Chinese and English text. The visual fixture runner and browser checks launch headless Chromium with `--disable-font-subpixel-positioning` to eliminate Linux FreeType and Skia glyph-height drift across renderer processes.

The runner renders clicked states explicitly while it holds app frames. It waits for the browser
to paint the canvas and DOM plates before taking the PNG.

The interaction check clicks each workbench control against a fixture model, reads a failed
session and a reply with Chinese prose and a fenced code block, and hashes the pixels under a
still pointer over each control for 600 ms. Every frame after the first 150 ms must match.
Add `--shots DIR` to save PNGs of the menus and drawers it opens, and `--report FILE` to keep
its result lines.

Add `--screenshots-dir DIR` to either check to save PNGs of the session or
slash menu. Set `TMPDIR=/tmp` if Chromium needs a shorter Unix socket path.

Select a screenshot scene with `--scene ID --screenshots-dir DIR`. The
session script offers `session`, `drawer`, `stream`, `primitives`, `rich-text`, `dock`, `images`, `sessions-scroll`, `sessions-rename` and `long-title`. The slash script
offers `slash` and `stream`. The script writes `ID.png`. Set
`--viewport WIDTHxHEIGHT` in CSS pixels, `--dpr NUMBER` and `--theme light|dark`.
Use 1440x857 for the session, 1200x757 for the slash menu, 1024x768 for the
Tree drawer, and 390x844 or 320x700 for narrow layouts. Replay defaults to light
mode and a device pixel ratio of 2.

`--clock-ms MS` sets the initial page clock, in milliseconds, and
`--spinner-phase DEGREES` fixes the spinner angle. The defaults are 1000 ms
and 90 degrees. In the `stream` scene, `--stream-frame 1|2|3` selects how many
response chunks reach the browser. Frame 2 is the default. The browser
captures the partial reply while the run is still active.

The `primitives` scene replaces every frame with a fixed sample of the host
drawing commands, so it needs no product route. The script then checks the
canvas pixels: no shadow inside a shape, a shadow below it, a
lighter top edge, and every icon inside its own cell. Use 1200x757 for it.

The session script accepts `--font-scale` from 1.0 to 1.5 for replay scenes.
The scale applies during Wasm layout, so it affects line breaks and hit
regions. The `rich-text` scene accepts `--text-run-sample` with a frame
produced by the styled text layout test. Set `VF_TEXT_RUN_SAMPLE_DIR` when you
run `rich_runs_wrap_preserving_style` to write the light and dark frames.
