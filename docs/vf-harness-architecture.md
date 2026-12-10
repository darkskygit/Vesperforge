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
├── Cargo.toml                  # members = [".", "crates/vf-serve", "crates/vf-harness-proto"]
│                               # default-members = ["."]
│                               # exclude = ["web"]
├── crates/
│   ├── vf-serve/               # Inference daemon (uses rusqlite 0.39 bundled)
│   ├── vf-harness-proto/       # Zero-IO shared DTOs, ViewSpec validator, bounded expression evaluator
│   └── vf-harness/             # Harness daemon (`vesperforge-harness`), zero dependency on root `vesperforge`
│       └── src/
│           ├── kernel/         # Ring 0: SQLite/assetpack, immutable node tree, run fencing, projector
│           ├── ext/            # Point registry, Arc<RegistrySnapshot>, dispatcher, stdio supervisor
│           └── builtin/        # Origin::Core loop driver, built-in tools, compactor, MCP bridge
└── web/                        # Excluded Wasm sub-workspace (`vf-gpui`, `vf-web`, static `/recovery`)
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
| `run` | Active run fencing and crash drafts | Carries monotonic `epoch` so stale outputs never advance a moved branch head. Buffers `draft_json` without mutating `node` |
| `exec` | Tool intent and file image ledger | Records `intent` before external side effects, freezes `final_args_json`, and tracks `before_recipe`, `after_recipe`, and `receipt_recipe` |
| `plugin_state_patch` | Branch-scoped `asOf` plugin state | Attached only to newly appended `node_id` rows (`NULL` value represents tombstone). Never upserted onto shared ancestors |
| `session_kv` | Session-scoped mutable plugin KV | Keyed by `(session_id, plugin_id, state_key)` for `current` or `initial` fork semantics |
| `node_blob` | Content-addressed blob bindings | Links `(node_id, slot)` to `assetpack` `recipe_hash`, raw SHA3-256 `content_hash`, `mime`, and `byte_len` |
| `upload_pin` | Short-lived upload GC leases | Protects uploaded blobs (`expires_ms`) before attachment to a committed node |
| `change_log` | Ordered event cursor and idempotency | Deduplicates client commands via `UNIQUE (session_id, op_id)` and backs SSE cursor replay |

### Deterministic Boundary Contracts

1. **Forking mid-batch across parallel tool calls**: Moving a branch head between `result(A)` and `result(B)` while `call(C)` is still pending performs zero LLM calls, zero tool executions, and zero node inserts. Prior completed receipts from `exec` can be adopted without re-running. If the user sends a new prompt immediately, the projector keeps the shared `gen_id` intact and emits a `SkippedToolResult` marker for `call(C)` so provider signatures and KV prefix caches remain valid. Late outputs from an older `run.epoch` stay isolated to the prior branch.
2. **Editing results or rolling back before tool calls**: Truncating a `gen_id` tail before `call(A)` causes the pure `ContextProjector` to strip invalidated `provider_opaque` entries and `response_id` for that generation and continue cleanly from committed text. Editing a tool output appends an `override` node on the new branch while preserving the original shared ancestor.
3. **Crash recovery**: On startup, unfinished `run` entries seal non-empty `draft_json` text or reasoning into immutable interrupted nodes while discarding partial unclosed tool call drafts. Any `exec` left in `intent` transitions to `unknown` for human inspection and never auto-replays non-idempotent commands.
4. **Same-model prefix fast path vs cross-provider switching**: For local `vesperforge-serve`, unedited branches pass `previous_response_id` so server-side `StoredTurn.replay` tokens hit the prefix store bit for bit without retokenization drift. Cross-provider switches strip mismatched `provider_opaque` blobs and reconstruct canonical turns from `node`.

## 4. Single-Database `assetpack` Storage and Image Deduplication

Binary attachments and tool file snapshots share `harness.sqlite` with `assetpack::RusqliteStore` under one transactional boundary:

- **Off-lock chunking, atomic commit**: Content hashing (SHA3-256) and FastCDC chunk compression run outside the SQLite write lock, then `assetpack` recipes and `node_blob` rows commit together in a single transaction.
- **Race-free garbage collection**: Periodic collection gathers live recipes across `node_blob`, `exec.{before,after,receipt}_recipe`, and unexpired `upload_pin` entries inside one transaction before invoking `collect_garbage`. Downloads read via synchronous `FileReader` on a blocking worker pool.
- **Three-tier image deduplication**:
  1. *Disk storage*: `assetpack` FastCDC content addressing deduplicates identical images across branches and sessions.
  2. *Client to server*: Tree nodes and SSE events carry blob handles only. Browsers fetch `GET /blob/{hash}` with `Cache-Control: public, max-age=31536000, immutable`.
  3. *Server to inference*: Remote cloud backends reuse Files API handles (`provider_blob`) and cache anchors where supported, while local `vesperforge-serve` binds vision features directly into `ContextStore` keys. Historical images are stripped only at explicit compaction boundaries to protect prefix caches.

## 5. Extension Microkernel, Declarative UI, and Core OS Sandbox

### 5.1 Five-Tier Capability Spectrum (L0 to L4)

Capabilities L0 through L4 classify interface surface area rather than privilege escalation. Every capability requires explicit manifest declaration and grant:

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
| Tier B: Embedded `vf-js` worker | `entry = "plugin.js"` | Out-of-process QuickJS subprocess speaking stdio JSON-RPC 2.0 with memory/stack/timeout caps and zero inference-binary footprint |
| Tier C1: Project command | `run = ["argv0", ...]` | Gated by `(workspace, plugin_id, content_hash)` trust pinning and confined inside the Core OS sandbox (`env_clear()`, independent PGID) |
| Tier C2: User-global service | `uses = "name@version"` | Installed under `~/.vf/`, referenced by name from `.vf/`, never committed as project binaries |

**Core OS Sandbox**: `SandboxPolicy` (`ReadOnly`, `WorkspaceWrite`, `DangerFullAccess`, denied read paths, network flag) is owned by `Origin::Core` and enforces monotonic `tighten()` composition so project rules can restrict scope (such as forcing `ReadOnly`) but never relax user policy. Phase 1 ships native macOS Seatbelt and Linux Landlock/bubblewrap `SandboxBackend` implementations classifying OS denials (`allowed-once` elevation flow) separately from sandbox runner failures (fail-closed, never silent bypass).

### 5.6 Snapshot Pinning and Agent Self-Repair Loop

- **Granular pinning**: `driver` pins per `Run`, hooks and tools pin per step (allowing live self-repair after `plugin_reload` mid-run), and in-flight tools pin until settlement while old workers drain by reference count. Policy revocations apply immediately across active and new runs.
- **Atomic 4-stage `plugin_reload`**: Static validation (with exact JSON Pointer diagnostics) -> isolated handshake and capability diff check -> synthetic host and manifest self-test fixtures -> CAS swap or last-known-good retention, paired with `plugin_doc` and side-effect-free `plugin_try(point, input)`.

## 6. Phased Delivery Roadmap

1. **Phase 0 (Foundation and minimal slotted GPUI client)**: Upgrade `vf-serve` to `rusqlite 0.39`, land `llm_adapter` codec/streaming fixes and `assetpack` integration, implement `vf-harness-proto` and the `vf-harness` Ring 0 + `ext/` core, and ship the excluded `web/` Wasm GPUI shell rendering built-in cards through `ViewSpec` with `/recovery` and prefix-hit probes.
2. **Phase 1 (Core OS sandbox, fault-isolated plugins, L4 slots, multimodal vision)**: Add macOS Seatbelt and Linux Landlock/bwrap `SandboxBackend`, trust pinning, 3-strike circuit breaking, `vf-js` workers, L0/L1/L2a/L3 points, full U0/U1/U2/U4 UI slots, and local `vf-serve` vision input wiring.
3. **Phase 2 (Custom drivers, stage re-layout, controlled file rollback)**: Add persistent daemon RPC data proxy (`/plugin-data/<token>/...`), L2b `LoopDriver`, U3 `stage.main` host widget re-layout, `exec(before, after)` file rollback with conflict detection, pluggable VM/SSH/container `SandboxBackend` providers, and portable session archive export.
