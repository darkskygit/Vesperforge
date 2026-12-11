# Vesperforge Native Harness Architecture

## 1. Core Architectural Axioms

The Vesperforge harness separates orchestration, durable tree state, and user-facing UI from the inference engine while enforcing three invariants across the kernel, extension system, and client:

1. **Built-in equals plugin zero (`Origin::Core`)**: The default agent loop (`CoreReactDriver`), built-in tools (`read`, `edit`, `write`, `bash`), default compactor, approval guard, MCP bridge, and default tool cards register through the same extension table and point contracts as external plugins. The main loop contains zero special-case plugin branches, and any plugin failure or disablement falls back cleanly to `Origin::Core`.
2. **Kernel queries, plugins answer with data (no reverse stdio RPC)**: Every extension point is a deterministic request/response exchange. External plugins never hold host locks, write directly to SQLite, or call back into the kernel over stdio. State patches, context injections, and UI notifications return as structured data in the response envelope and commit atomically inside the kernel's own transaction.
3. **Hooks only at commit and decision boundaries (zero hot-path hooks)**: No synchronous plugin hook runs per token, per keystroke, per frame, or per projection. High-frequency UI interactions run locally in the client at zero network latency, and streaming observers receive throttled snapshots (~100 ms) that never backpressure `vesperforge-serve` decoding.

## 2. Workspace Layout and Process Topology

The inference engine and the harness live in separate crates so the harness adds zero dependencies, zero binary size, and zero compilation overhead to `vesperforge`. The browser Wasm client lives in an excluded sub-workspace so `[profile.wasm-release-size]` and its lockfile stay isolated from server builds.

```text
Vesperforge/
├── Cargo.toml                  # members = [".", "crates/vf-serve", "crates/vf-harness-proto", "crates/vf-harness"]
│                               # default-members = ["."]
│                               # exclude = ["web"]
├── crates/
│   ├── vf-serve/               # Inference daemon (uses rusqlite 0.39 bundled)
│   ├── vf-harness-proto/       # Zero-IO shared DTOs, commands, JSON-RPC frames, ViewSpec validator, bounded evaluator
│   └── vf-harness/             # One binary `vesperforge-harness` (serve, acp, js-worker), zero dependency on root `vesperforge`
│       └── src/
│           ├── kernel/         # Ring 0: SQLite/assetpack, immutable node tree, run fencing, steer queue, approvals, instance locks
│           ├── ext/            # Registry snapshots, Origin::Session overlay, tools, tool guard, principal
│           ├── builtin/        # Origin::Core tools (read, edit, write, bash), core guard, model backend
│           ├── sandbox/        # SandboxPolicy and SandboxBackend seam
│           └── front/
│               ├── web/        # HTTP POST commands, Server-Sent Events, /blob/{hash}, static /recovery
│               └── acp/        # Agent Client Protocol over stdio JSON-RPC 2.0
└── web/                        # Excluded Wasm sub-workspace (`vf-gpui`, `vf-web`)
```

`vesperforge-harness` connects to a running `vesperforge-serve` instance over loopback HTTP `/v1/responses` using its bearer token so loaded model weights stay resident and multi-session cohort batching remains unified. Remote providers (Anthropic, OpenAI, Gemini) run concurrently through `llm_adapter`.

## 3. Tree-Native Session Model and Run Fencing

Conversation history is stored as an append-only causal tree (`node`) indexed by named branch pointers (`branch`), paired with an intent ledger (`exec`) and fenced runs (`run`) in a single WAL-mode SQLite database (`STRICT`, `foreign_keys = ON`) shared with `assetpack::RusqliteStore`.

### Core Tables

| Table | Role | Key Invariants |
| --- | --- | --- |
| `session` | Session identity and active branch | Stores `uid` (UUIDv7), `workspace_root`, `title`, `active_branch`, `created_ms`, and `archived` |
| `node` | Append-only immutable causal entries | `CHECK (parent_id IS NULL OR parent_id < id)` and `CHECK (call_node_id IS NULL OR call_node_id < id)`. Never updated in place |
| `branch` | Named branch heads (`(session_id, id)`) | `head_node_id` moves in $O(1)$ with optimistic CAS `rev`. Revert and fork add zero nodes and trigger zero model turns |
| `generation` | Per-generation model and cache provenance | Tracks `registry_rev`, `provider`, `protocol`, `model`, `weights_digest`, `response_id`, `prefix_hash`, and token usage |
| `provider_opaque` | Provider continuation signatures | Stores reasoning signatures and encrypted continuation payloads keyed by `(node_id, provider_family)` |
| `run` | Active run fencing and crash drafts | Names its `owner` process and carries a monotonic `epoch`. A partial unique index allows at most one `running` or `parked` run per `(session_id, branch_id)`. A `fenced` run lost its branch and may only append receipts. Stale outputs never advance a moved branch head. Buffers `draft_json` without mutating `node` |
| `steer_queue` | Durable mid-turn user input | Deduplicates by `(session_id, op_id)`. Entries become `User(steered)` nodes at a step boundary or end `unapplied` with a reason |
| `exec` | Tool intent, approval and file image ledger | Records `awaiting`, `approved` or `intent` before external side effects, freezes `final_args_json` with its approval fingerprint, and tracks `before_recipe`, `after_recipe`, and `receipt_recipe` |
| `plugin_state_patch` | Branch-scoped `asOf` plugin state | Attached only to newly appended `node_id` rows (`NULL` value represents tombstone). Never upserted onto shared ancestors |
| `session_kv` | Session-scoped mutable plugin KV | Keyed by `(session_id, plugin_id, state_key)` for `current` or `initial` fork semantics |
| `node_blob` | Content-addressed blob bindings | Links `(node_id, slot)` to `assetpack` `recipe_hash`, raw SHA3-256 `content_hash`, `mime`, and `byte_len` |
| `upload_pin` | Short-lived upload GC leases | Protects uploaded blobs (`expires_ms`) before attachment to a committed node |
| `change_log` | Ordered event cursor and idempotency | Deduplicates client commands via `UNIQUE (session_id, op_id)` and backs SSE cursor replay |

### Deterministic Boundary Contracts

1. **Forking mid-batch across parallel tool calls**: Moving a branch head between `result(A)` and `result(B)` while `call(C)` is still pending performs zero LLM calls, zero tool executions, and zero node inserts. Prior completed receipts from `exec` can be adopted without re-running. If the user sends a new prompt immediately, the projector keeps the shared `gen_id` intact and emits a `SkippedToolResult` marker for `call(C)` so provider signatures and KV prefix caches remain valid. Late outputs from an older `run.epoch` stay isolated to the prior branch.
2. **Editing results or rolling back before tool calls**: Truncating a `gen_id` tail before `call(A)` causes the pure `ContextProjector` to strip invalidated `provider_opaque` entries and `response_id` for that generation and continue cleanly from committed text. Editing a tool output appends an `override` node on the new branch while preserving the original shared ancestor.
3. **Crash recovery across processes**: Several harness processes may open one `harness.sqlite`. Each holds an OS file lock on `<data_dir>/locks/proc-<owner>.lock` for its whole life. At startup a process recovers only runs whose owner lock it can take, which proves that owner is gone. It never takes a database wide lock and never seals runs of a live process. A process writes the file write lock protocol mark `v2` into its lock file under the short lived `locks/protocol-handoff.lock`, and refuses to start while a live process holds an unmarked lock file from an older build. It checks again inside the schema transaction that installs the insert triggers and rolls it back and deletes its own lock file if such a process started in between. Rows in `run`, `exec` and `file_rollback_file` carry `lock_protocol`, and insert triggers refuse rows below `2`, so an older build that starts later cannot add runs, tool calls or rollbacks. Recovery seals non-empty `draft_json` text or reasoning into immutable interrupted nodes and discards unclosed tool call drafts. Any `exec` left in `intent` becomes `unknown` for human inspection and never runs again. Queued steer entries become `unapplied(crashed)`. Every connection uses WAL, `busy_timeout = 5000` and `foreign_keys = ON`, and every write runs in `BEGIN IMMEDIATE` with model streams and tool runs kept outside the transaction.
4. **Same-model prefix fast path vs cross-provider switching**: For local `vesperforge-serve`, unedited branches pass `previous_response_id` so server-side `StoredTurn.replay` tokens hit the prefix store bit for bit without retokenization drift. Cross-provider switches strip mismatched `provider_opaque` blobs and reconstruct canonical turns from `node`.

## 4. Single-Database `assetpack` Storage and Image Deduplication

Binary attachments and tool file snapshots share `harness.sqlite` with `assetpack::RusqliteStore` under one transactional boundary:

- **Off-lock chunking, atomic commit**: Content hashing (SHA3-256) and FastCDC chunk compression run outside the SQLite write lock, then `assetpack` recipes and `node_blob` rows commit together in a single transaction.
- **Race-free garbage collection**: Periodic collection gathers live recipes across `node_blob`, `exec.{before,after,receipt}_recipe`, and unexpired `upload_pin` entries inside one transaction before invoking `collect_garbage`. Downloads read via synchronous `FileReader` on a blocking worker pool.
- **Three-tier image deduplication**:
  1. *Disk storage*: `assetpack` FastCDC content addressing deduplicates identical images across branches and sessions.
  2. *Client to server*: Tree nodes and SSE events carry blob handles only. Browsers fetch `GET /blob/{hash}` with `Cache-Control: private, max-age=31536000, immutable`, `X-Content-Type-Options: nosniff` and a sandboxing `Content-Security-Policy`. Only PNG, JPEG, WebP and GIF render inline. Every other type is served as an `application/octet-stream` attachment.
  3. *Server to inference*: Remote cloud backends reuse Files API handles (`provider_blob`) and cache anchors where supported, while local `vesperforge-serve` binds vision features directly into `ContextStore` keys. Historical images are stripped only at explicit compaction boundaries to protect prefix caches.

## 5. Extension Microkernel, Declarative UI, and Core OS Sandbox

### 5.1 Five-Tier Capability Spectrum (L0 to L4)

Capabilities L0 through L4 classify the target interface surface area rather than privilege escalation. Every capability requires explicit manifest declaration and grant. Section 6 notes which points are active today and which remain scheduled for Phase 2+:

- **L0 (Declarative)**: Slash commands, CLI template tools, `pre_tool` rules (`Allow`, `AskHuman`, `Deny`), static prompt sections, theme tokens, keybindings, and static `ViewSpec` definitions evaluated inside the kernel with zero subprocesses. Untrusted repositories render in read-only preview only and never launch processes or MCP servers.
- **L1 (Interception and rewriting)**: Custom tools (`tool:<name>` with optional deferred unlock), dynamic `section:<key>` prompt diffs committed as `config` nodes, `on_input`, trace-preserving `pre_request` injections, two-stage tool gating (`prepare_tool_args` rewrite chain followed by schema re-validation, parameter freeze, and unanimous `tool_guard` voting), `post_tool` display decoration, and `compact`. Tool outputs split cleanly into `model_content`, `structured`, and zero-token `ui_details`.
- **L2a (Control-flow hooks)**: `on_yield`, `after_tools`, `after_run`, and `park` allow structured multi-step workflows (such as `Plan -> Verify -> Commit`) without replacing the core loop. Subtasks share parent budgets and propagate cancellation downward.
- **L2b (Custom loop driver)**: Exclusive `driver` provider returning checked `Directive` intents (`CallModel`, `RunTools`, `Park`, `SpawnSubtask`, `AwaitUser`, `Finish`). All tool executions still pass through kernel two-stage gating and budgets.
- **L3 (Scoped persistent state)**: Explicit `branch` (`asOf` rewindable via `plugin_state_patch`), `branch_live` (throttled transient progress), `session` (`session_kv`), `global`, and `run` scopes isolated per `(session_id, plugin_id)`.
- **L4 (Slot-based UI customization)**: U0 semantic tokens and keybindings, U1 built-in card `decorate` or `replace` (preserving host failure badges and raw-output toggles), U2 docked panels (`sidebar.left`, `sidebar.right`, `panel.bottom`, `composer.dock`), U3 `stage.main` re-layout transferring live host handles (`Transcript`, `Composer`, `TreeNav`) without losing drafts or focus, and U4 lazy sandboxed `iframe` surfaces (`allow-scripts` only, opaque origin, never `allow-same-origin`).

### 5.2 Ring 0 Invariants

1. SQLite recovery, HTTP/SSE transport, and the zero-Wasm `/recovery` page initialize before any plugin loads.
2. The top 28px Ring 0 security bar and approval modals hold exclusive top Z-order and auto-collapse underlying iframes while open.
3. Historical `node` rows and shared-ancestor `plugin_state_patch` entries are physically immutable. Side effects write `exec(intent)` first.
4. Model-visible inputs are always recorded in the tree (`config`, `inject`, `override`). Silent out-of-band request rewriting is forbidden.
5. Custom loop drivers cannot bypass `prepare_tool_args`, `tool_guard`, or OS sandboxing. Project rules can only tighten user-global policies, never relax them.
6. Provider API keys, OAuth tokens, and host bearer tokens never enter plugin environments or RPC payloads.
7. Host-rendered failure, denial, and interruption status pills cannot be spoofed or hidden by custom card views.

### 5.3 UI Design Baseline and Design-First Gate

The browser GPUI shell follows a consistent visual and interaction baseline before any view primitive ships:

- **Native interaction over literal copying**: Timeline density, tool card scannability, and keyboard-first navigation draw inspiration from compact developer CLIs, while Vesperforge-specific workflows use purpose-built native interactions: zero-empty-turn `/tree` revert and fork, mid-batch parallel tool branching with receipt adoption, one-time Core OS sandbox denial elevation, and the Ring 0 28px security bar.
- **Semantic token architecture**: Components and `ThemeTokenStore` adapt `shadcn/ui` semantic tokens (`background`, `foreground`, `card`, `popover`, `primary`, `secondary`, `muted`, `accent`, `destructive`, `border`, `input`, `ring`, radius, spacing, and type scale) and expose them to U0 plugin overrides under host-enforced contrast and geometry clamping.
- **Light-blue primary palette**: The primary accent anchors on a light-blue tone selected from historical Pantone Color of the Year palettes (such as Cerulean 15-4020, Serenity 15-3919, or Aqua Sky 14-4811) to derive paired Light and Dark color ramps, surface hierarchy, and semantic status indicators.
- **Design-first gate**: Every newly introduced UI surface, modal, or status bar requires a completed visual and interaction specification before implementation starts.

### 5.4 Declarative `ViewSpec` and Shared Bounded Evaluator (`vf-harness-proto`)

To keep UI interactions at 0 ms without executing plugin code inside `vf-web.wasm`, plugins contribute declarative `ViewSpec` trees rendered by the host GPUI shell. Built-in tool cards use the exact same `ViewSpec` path (`Origin::Core`).

- **Three-tier client state**:
  1. *Local view state (`$local`)*: Filter strings, sort order, collapse toggles, tab selection, and draft form values stay per-instance in browser memory and update on the same frame at zero RTT.
  2. *Server document projections (`$doc`)*: Branch/session plugin documents and `ui_details` stream incrementally over SSE. Mutating domain commands send `ActionRequest { instance, view_revision, action_id, op_id, input }` and fail explicitly with `stale_view` on revision mismatch.
  3. *Sandboxed canvas (`Surface`)*: Isolated opaque-origin iframe positioned by GPUI layout frames, exchanging semantic summaries over a per-instance `MessagePort`.
- **Shared total-terminating evaluator (`expr.rs`)**: Both server L0 `[[rule]] when` predicates and client `ViewSpec` bindings run one pure evaluator in `vf-harness-proto` supporting `$doc`/`$local`/`$item` path lookups, literals, comparisons, short-circuit boolean logic, ternaries, `${expr}` template interpolation, bounded string matching (`contains`, `starts_with`, `ends_with`, `lower`), and bounded array operators (`len`, `take`, `filter`, `sort`). No loops, recursion, or user-defined functions exist, and strict `max_ops`, `max_depth`, `max_array_len`, and `max_string_len` limits prevent panics or hangs.
- **Validation and error isolation**: `validate_view_spec` enforces tree depth `<= 16`, total nodes `<= 2000`, single `Host(Composer)` placement, and slot-level primitive restrictions. Rendering errors fall back per slot to the host default card without blanking the workspace and feed a 3-strike circuit breaker keyed by `(plugin_id, content_hash)`.

### 5.5 Microkernel Traits, Carriers, and Core OS Sandbox

The Rust harness implements extensibility with immutable `Arc<RegistrySnapshot>` snapshots and three provider kinds (`InProc`, `Decl`, `Proc`) over one stdio JSON-RPC 2.0 protocol:

| Execution Tier | Declaration | Isolation and Lifecycle |
| --- | --- | --- |
| Tier A: Zero-process `plugin.toml` | `[[rule]]`, `[[command]]`, `[[view]]` | Evaluated directly in Rust via `vf-harness-proto` in microseconds |
| Tier B: Embedded `vf-js` worker | `entry = "plugin.js"` | QuickJS worker launched inside the Core OS sandbox with the same trust pinning as Tier C1 |
| Tier C1: Project command | `run = ["argv0", ...]` | Gated by `(workspace, plugin_id, content_hash)` trust pinning and confined inside the Core OS sandbox (`env_clear()`, independent PGID) |
| Tier C2: User-global service (Phase 2+) | `capabilities.uses_services` / user-global service references | Installed under `~/.vf/`, referenced by name from `.vf/`, never committed as project binaries (activation scheduled for Phase 2+) |

**Core OS Sandbox**: `SandboxPolicy` (`ReadOnly`, `WorkspaceWrite`, `DangerFullAccess`, denied read paths, network flag) is owned by `Origin::Core` and enforces monotonic `tighten()` composition so project rules can restrict scope (such as forcing `ReadOnly`) but never relax user policy. Phase 1 ships native macOS Seatbelt and Linux Landlock/seccomp `SandboxBackend` implementations classifying OS denials (`allowed-once` elevation flow) separately from sandbox runner failures (fail-closed, never silent bypass).

#### Tier B JavaScript worker

The harness launches a fresh `vesperforge-harness js-worker --timeout-ms MS -- ENTRY` process for
each request. It passes a read-only copy of the exact entry bytes approved for the workspace.
The OS sandbox disables writes and network access. The manifest may declare `sandbox = "read-only"`
or omit the sandbox setting.
The worker reads and writes JSON-RPC 2.0 on stdio with a 256 KiB limit per NDJSON frame.
`console.log`, `info`, `warn`, `error` and `debug` write to stderr.

An entry is a classic script. It sets `module.exports` or adds properties to the initial
`exports` object. Its synchronous exports match the supervisor's three methods:

| Method | Export | Reply |
| --- | --- | --- |
| `initialize` | `capabilities` and `tools` data | `{ capabilities, tools: [{ name, description, parameters }] }` matching the manifest |
| `tool.invoke` | `invoke(name, input)` | `{ content: string, is_error?: boolean }` |
| `guard.decide` | `guard(input)` | `{ decision: "allow" \| "ask_human" \| "deny", reason?: string }` |

The VM exposes computation and JSON built-ins. It disables dynamic code generation and has
no filesystem, network or module loader APIs. It limits the QuickJS heap to 64 MiB and the
VM stack to 1 MiB. The VM interrupts work before the supervisor's deadline, which defaults
to two seconds. The supervisor enforces that deadline and terminates the process group if
needed. JavaScript failures return JSON-RPC errors and count toward the plugin circuit breaker.

### 5.6 Snapshot Pinning and Agent Self-Repair Loop

- **Granular pinning**: `driver` pins per `Run`, hooks and tools pin per step (allowing live self-repair after `plugin_reload` mid-run), and in-flight tools pin until settlement while old workers drain by reference count. Policy revocations apply immediately across active and new runs.
- **Atomic 4-stage `plugin_reload`**: Static validation (with exact JSON Pointer diagnostics) -> isolated handshake and capability diff check -> synthetic host and manifest self-test fixtures -> CAS swap or last-known-good retention, paired with `plugin_doc` and side-effect-free `plugin_try(point, input)`.

### 5.7 Transport-Independent Session Kernel and Front Ends

The kernel never holds a transport handle. Every front end translates its wire protocol into one `KernelCommand` type from `vf-harness-proto` and renders one `Envelope` event type back. A new front end therefore changes nothing in `src/kernel/` or `src/ext/`.

| Kernel surface | Contract |
| --- | --- |
| `open(cwd, host)` | Publishes the host overlay first, then creates the session and its `main` branch. A failed injection leaves no session row |
| `attach(addr, host)` | Republishes the overlay and records a changed injection as a `config` node when the branch is idle |
| `dispatch(KernelCommand)` | Applies branch commands, tool recovery, project plugin controls, stage layouts and controlled file rollback. Host actions validate the durable view revision and return the first receipt for an identical operation ID. `Compact` and non-host view actions return `unsupported`. |
| `subscribe(addr, cursor)` | Replays durable events after a change log sequence, then streams live events. Events with `seq = None` are volatile drafts that a slow reader may drop |
| `snapshot(addr)` | Committed path, active run, pending approvals and steer receipts |

- **Approvals are durable state, not callbacks**: A guard vote of `AskHuman` writes `exec.state = 'awaiting'`, parks the run and emits `ApprovalRequested`. The fingerprint binds `(principal, final_frozen_args, tool, run_id, epoch, policy_rev)`. `Resolve` settles it with a compare and swap on that fingerprint, so a changed call or a second answer is refused. Only the process that drives the run may resolve it. Another process gets a conflict and the state stays `awaiting`. `Allow` marks the call `approved`, and the driver writes `intent` itself right before the tool starts, so a cancel in between never leaves an `intent` that did not run. Guard votes merge as `Deny > AskHuman > Allow` and a failing guard counts as `Deny`.
- **Moving a head under a running turn**: `MoveHead` away from the tail of the active run frees the branch at once. A `parked` run closes as `interrupted`, its pending approvals become `denied` and its queued steer entries become `unapplied(forked)`. A `running` run becomes `fenced`: it leaves the one active run slot of the branch, its late results land after its own tail as receipts and it closes as `interrupted` without moving the head.
- **Unforgeable principal**: Only the kernel creates a `Principal`, from the run it drives. Guards decide on `(principal, tool, class, frozen args)`.
- **Session overlay**: `publish_overlay(addr, contribs)` stores host tools and prompt sections in memory as `Origin::Session`. `pin_workspace(addr)` merges the global snapshot, the host overlay and the project plugins enabled for the session in SQLite. A session tool may not shadow a registered tool.
- **Steer**: `Steer` accepts input for the running turn named by its `turn_key`. The same `op_id` with the same content returns the original receipt and different content is a conflict. Entries become `User(steered)` nodes after a tool batch commits and before the next model call. A run only finishes when no entry is queued, so an entry is either consumed or refused, never lost. Cancel, fork and crash mark queued entries `unapplied` with a reason.
- **Credentials and child processes**: `Secret` implements neither `Serialize`, `Debug` nor `Display` and zeroes its bytes on drop. Child processes get `Stdio::null()` or `Stdio::piped()`, never inherited stdio. `bash` runs each command in its own process group and kills the group when the call ends, times out or is cancelled. Built-in file tools refuse paths that leave the workspace through `..`, through a symlink or through a symlink whose target does not exist yet. Library code writes logs to stderr only, so stdout stays free for the protocol of the mode.
- **One binary, three modes**: `vesperforge-harness serve` runs the HTTP front end (`POST /v1/commands`, Server-Sent Events, `GET /blob/{hash}` with immutable caching, and the zero-Wasm `/recovery` page built from plain HTML forms). `vesperforge-harness acp` runs the Agent Client Protocol front end over stdio and reaches the same kernel in process. `vesperforge-harness js-worker` runs Tier B plugins. Arguments are parsed by hand from `std::env::args_os()`. When `VF_HARNESS_TOKEN` is set, the HTTP listener authenticates API and browser requests.
- **ACP model option**. Session new, load, resume and successful config changes return the launch model as a single `model` select option when the backend has a public ID. ACP accepts a bare ID or `namespace/name` and omits explicit file paths and local paths it finds at startup. Setting the current model succeeds without a database write. Setting any other model returns invalid params. Other session config keys still use the normal config command.
- **ACP session tools**. The stdio front end accepts Streamable HTTP MCP endpoints supplied on session new, load and resume. It discovers their tools as `mcp__<server>__<tool>` and runs them through the normal tool guard. The HTTP connect, initialize and list requests have a 30-second limit, the initialized notification has a 5-second limit and discovery as a whole has a 60-second limit. Each tool call has a 900-second total limit that includes reading the response body. Turn cancellation stops in-flight tool calls. Disconnect and overlay replacement close the previous mount and cancel its requests.
- **MCP responses**. SSE accepts explicit and default `message` events, joins their `data` lines and ignores other event types. JSON-RPC errors report the remote code and up to 256 characters of sanitized message. The harness drops the message when it detects a transport dump and omits JSON-RPC error data. It scrubs known credentials and session IDs from diagnostics and tool output, including decoded and escaped query credentials. Short values match as whole tokens.
- **ACP turn usage**: The prompt result sums input, output, cache reads and cache writes across the turn's generations. Input counts only uncached tokens. When the model provides usage, the total includes all four categories.
- **Layering checks**: `crates/vf-harness/tests/architecture.rs` fails when `src/kernel/` or `src/ext/` references a front end or an HTTP crate, when `vf-harness-proto` contains a transport word, when a child inherits stdio or when `Secret` gains a printable or serializable trait.

## 6. Phased Delivery Roadmap

1. **Phase 0 (Foundation and minimal slotted GPUI client)**: Upgrade `vf-serve` to `rusqlite 0.39`, land `llm_adapter` codec/streaming fixes and `assetpack` integration, implement `vf-harness-proto` and the `vf-harness` Ring 0 + `ext/` core, and ship the excluded `web/` Wasm GPUI shell rendering built-in cards through `ViewSpec` with `/recovery` and prefix-hit probes.
2. **Phase 1 (Core OS sandbox, fault-isolated plugins, L4 slots, multimodal vision)**: Add macOS Seatbelt and Linux Landlock/seccomp `SandboxBackend`, trust pinning, 3-strike circuit breaking, `vf-js` workers (`initialize`, `tool.invoke`, and `guard.decide`), declarative `plugin.toml` parsing for `rules`/`commands`/`sections`/`views`, L1 custom tools and `pre_tool`/`tool_guard` process guard voting, client `vf-gpui` U0 theme/keybinding validation primitives and U1/U2/U4 UI slots, and local `vf-serve` vision input wiring.
3. **Phase 2+ (Remaining extension points, custom drivers, stage re-layout, controlled file rollback)**: Add U3 `stage.main` host widget re-layout, `exec(before, after)` controlled file rollback with conflict detection, declarative `plugin.toml` theme/keybinding loading, L0 CLI template tools, browser slash-menu wiring for `[[command]]` entries, Tier C2 user-global service activation (`uses_services`), remaining L1/L2a hooks (`on_input`, `pre_request`, `prepare_tool_args` rewrites, `post_tool`, `compact`, `on_yield`, `after_tools`, `after_run`, `park`), plugin RPC access to L3 scoped state tables (`plugin_state_patch`, `session_kv`), L2b `LoopDriver`, persistent daemon RPC data proxy (`/plugin-data/<token>/...`), pluggable VM/SSH/container `SandboxBackend` providers, and portable session archive export.

## 7. Delivery Scope and Building from Source

The prebuilt macOS release archive (`vesperforge-<version>-aarch64-apple-darwin.tar.gz`) and the Homebrew formula ship only the inference and benchmark binaries together with Apple MLX. Keeping `vesperforge-harness` and `web/` outside that archive keeps inference releases independent.

Build and run the harness and browser shell from a repository checkout:

```sh
# 1. Build the harness binary (serve, acp, and js-worker modes)
cargo build -p vf-harness --release --locked

# 2. Build the browser Wasm package into web/pkg/ (vf_web.js and vf_web_bg.wasm)
rustup target add wasm32-unknown-unknown
cargo build --manifest-path web/Cargo.toml -p vf-web --target wasm32-unknown-unknown --release --locked
wasm-bindgen --target web --out-dir web/pkg web/target/wasm32-unknown-unknown/release/vf_web.wasm

# 3. Serve the browser shell and /recovery on loopback
target/release/vesperforge-harness serve --base-url http://127.0.0.1:8080/v1 --model default --web-dir web
```

Install the `wasm-bindgen-cli` version matching `wasm-bindgen` in `web/Cargo.lock` (currently `0.2.130`). `serve --web-dir web` serves `/`, `/index.html`, `/boot.js`, `/assets/recovery-theme.css`, `/assets/theme-tokens.json`, `/pkg/vf_web.js`, and `/pkg/vf_web_bg.wasm`, along with `/recovery`. Without a built `web/pkg/`, `/recovery` and the `/` boot page remain available while `/pkg/*` returns 404. `serve` binds `127.0.0.1:7878` by default and refuses non-loopback `--listen` addresses unless `VF_HARNESS_TOKEN` is set. API clients send `Authorization: Bearer <token>`.
In a browser, enter the same token in the sign-in form. The server exchanges it for a derived `HttpOnly`, `SameSite=Strict` cookie that authenticates the app, live events and Recovery.

Project plugin surfaces and their packaged assets are bound to the workspace trust hash. The browser opens each surface in an opaque-origin frame. An authenticated entry URL redirects to a session and plugin scoped asset path. The asset ticket authorizes only that plugin's static resources and lets relative imports work inside the frame. Recovery preserves the open session and branch and can disable the project's plugins for that session.

After generating `web/pkg/`, verify the real browser shell and server with Node 24 and headless Chromium:

```sh
node tools/harness_web_e2e.mjs --harness-bin target/release/vesperforge-harness --web-dir web
```
