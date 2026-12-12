# Vesperforge Native Harness Architecture

## 1. Kernel and Extension Boundaries

The harness owns session history, tool execution and approvals. The configured model backend
executes inference and manages its caches. The browser and ACP front ends translate between their
protocols and kernel commands and events.

1. The registry gives built-in contributions the `Origin::Core` identity. Core supplies the default
   driver, compactor, tools and approval guard. The kernel owns the executor and checks every
   requested action, including actions from the Core driver.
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
├── Cargo.toml                  # members = [".", "crates/vf-serve", "crates/vf-harness-proto", "crates/vf-harness"]
│                               # default-members = ["."]
│                               # exclude = ["web"]
├── crates/
│   ├── vf-serve/               # Inference daemon (uses rusqlite 0.39 bundled)
│   ├── vf-harness-proto/       # Zero-IO shared DTOs, commands, JSON-RPC frames, ViewSpec validator, bounded evaluator, declarative theme evaluation with web/assets/theme-tokens.json embedded at compile time
│   └── vf-harness/             # One binary `vesperforge-harness` (serve, acp, js-worker), zero dependency on root `vesperforge`
│       └── src/
│           ├── kernel/         # Ring 0: SQLite/assetpack, immutable node tree, run fencing, steer queue, approvals, instance locks
│           ├── ext/            # Registry, session overlays, plugin carriers, guards, hooks and drivers
│           ├── builtin/        # Core tools, approval guard, driver, compactor and model adapter
│           ├── sandbox/        # SandboxPolicy and SandboxBackend seam
│           └── front/
│               ├── web/        # HTTP POST commands, Server-Sent Events, /blob/{hash}, static /recovery
│               └── acp/        # Agent Client Protocol over stdio JSON-RPC 2.0
└── web/                        # Excluded Wasm sub-workspace (`vf-gpui`, `vf-web`)
```

The harness can use a running `vesperforge-serve` over loopback HTTP `/v1/responses`, keeping
model weights and inference scheduling in the daemon. A host fixes the endpoint, credentials and
protocol (`responses`, `chat`, `anthropic` or `gemini`) at startup. The server takes one model ID.
ACP takes an ordered list of model IDs on the same endpoint. The kernel projects history and tool
definitions into a model request, stores continuation state and records usage. The host adapter
uses `llm_adapter` to encode requests and decode streams, and owns the provider HTTP client and
credentials. Plugin processes receive only their documented point inputs.

## 3. Tree-Native Session Model and Run Fencing

Conversation history is stored as an append-only causal tree (`node`) indexed by named branch pointers (`branch`), paired with an intent ledger (`exec`) and fenced runs (`run`) in a single WAL-mode SQLite database (`STRICT`, `foreign_keys = ON`) shared with `assetpack::RusqliteStore`.

### Core Tables

| Table | Role | Key Invariants |
| --- | --- | --- |
| `session` | Session identity and active branch | Stores `uid` (UUIDv7), `workspace_root`, `title`, `active_branch`, `created_ms`, and `archived` |
| `node` | Append-only immutable causal entries | `CHECK (parent_id IS NULL OR parent_id < id)` and `CHECK (call_node_id IS NULL OR call_node_id < id)`. Never updated in place |
| `branch` | Named branch heads (`(session_id, id)`) | `head_node_id` moves in $O(1)$ with optimistic CAS `rev`. A fork creates a branch pointer. Moving a head can also interrupt active work. |
| `generation` | Per-generation model and cache provenance | Records `registry_rev`, `provider`, `protocol`, `model`, `response_id` and token usage |
| `provider_opaque` | Provider continuation signatures | Stores provider continuation data keyed by `(node_id, provider_family)` |
| `run` | Active run fencing and crash drafts | Names its `owner` process and carries a monotonic `epoch`. A partial unique index allows at most one `running` or `parked` run per `(session_id, branch_id)`. A `fenced` run releases the active slot and can still append receipts for admitted calls to its own tail. Stale outputs never advance a moved branch head. Buffers `draft_json` without mutating `node` |
| `steer_queue` | Durable mid-turn user input | Deduplicates by `(session_id, op_id)`. Entries become `User(steered)` nodes at a step boundary or end `unapplied` with a reason |
| `exec` | Tool intent, approval and file image ledger | Records `awaiting`, `approved` or `intent` before external side effects, freezes `final_args_json` with its approval fingerprint, and tracks `before_recipe`, `after_recipe`, and `receipt_recipe` |
| `plugin_state_patch` | Branch-scoped `asOf` plugin state | Attached only to newly appended `node_id` rows (`NULL` value represents tombstone). Never upserted onto shared ancestors |
| `session_kv` | Session-scoped mutable plugin KV | Keyed by `(session_id, plugin_id, state_key)` shared by all branches of the session |
| `node_blob` | Content-addressed blob bindings | Links `(node_id, slot)` to `assetpack` `recipe_hash`, raw SHA3-256 `content_hash`, `mime`, and `byte_len` |
| `upload_pin` | Short-lived upload GC leases | Protects uploaded blobs (`expires_ms`) before attachment to a committed node |
| `change_log` | Ordered event cursor and idempotency | Deduplicates client commands via `UNIQUE (session_id, op_id)` and backs SSE cursor replay |

### Deterministic Boundary Contracts

1. **Moving a head mid-batch**. A head move changes the branch pointer. An
   explicit action can adopt a completed receipt from another branch. A new prompt settles
   unresolved calls with `skipped_tool_result` nodes before appending the user input. Late
   receipts from a fenced run extend its own tail.
2. **History edits**. A text override is an immutable node that targets an ancestor. Projection
   applies the override on that path. Moving the head back restores the earlier view of history.
3. **Crash recovery across processes**. Each process holds an OS lock on
   `<data-dir>/locks/proc-<owner>.lock` for its lifetime. At startup the kernel recovers runs
   whose owner lock it can take. A protocol handoff lock and insert triggers enforce the current
   file-write lock protocol (`v2`), preventing live older processes from inserting runs, tool
   intents or rollback intents under an incompatible protocol. Recovery seals uncommitted text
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

A branch move changes conversation history. File restoration is a separate preflight and commit.
The browser can request a rollback plan and diff for tracked writes, choose `keep_current` or
`restore_before`, then submit `FileRollback` with the plan ID and fingerprint. The kernel checks the branch
range, file fingerprints and conflicts against the captured images, and records per-file outcomes.
Undo uses its own preflight and checks. Arbitrary shell and other untracked side effects have no
restoration image.

## 4. Single-Database `assetpack` Storage

Binary attachments and tool file snapshots share `harness.sqlite` with `assetpack::RusqliteStore`.

- Content hashing and FastCDC chunk compression for uploads run before the SQLite write. Asset
  recipes and their references use the same database.
- Garbage collection gathers live recipes from node attachments, tool receipts, file write and
  rollback images, and unexpired upload pins in one transaction.
- Tree nodes and SSE events carry blob handles. `GET /blob/{hash}` uses private immutable caching,
  `nosniff` and a sandboxing content security policy. PNG, JPEG, WebP and GIF can render inline.
  Other types are served as attachments.
- The projector reads live image bytes from the blob store and the model adapter serializes them
  for the configured protocol. Compaction can replace a covered prefix in the model projection
  while preserving its attachments in the session tree.

## 5. Plugin Declarations and Publication

The harness discovers `plugin.toml` in `.vf/` and in immediate subdirectories of `.vf/` or
`.vf/plugins/`. Every manifest supplies `id` and `version`. The `[capabilities]` table declares
`levels`, executable `points` and `tools`, and an optional `sandbox` mode. A manifest with no
capability declaration defaults to L0. A mixed manifest declares every level its contributions
require. A capability declaration describes an interface. The host grants execution separately.

| Level | Surface |
| --- | --- |
| L0 | `[[rule]]`, `[[command]]`, `[[cli_tool]]`, `[[section]]`, `[[view]]`, `[theme.colors]`, `[theme.geometry]`, and `[[keybinding]]`. Only invoking a CLI template launches a program. |
| L1 | Named process tools and the `pre_tool`, `tool_guard`, `on_input`, `pre_request`, `prepare_tool_args`, `post_tool` and `compact` executable points. |
| L2 | `on_yield`, `after_tools`, `after_run` and `park` lifecycle hooks, and the exclusive `driver` point. |
| L3 | Private `branch` and `session` storage for eligible tool and hook calls. See [plugin state](#7-plugin-state). |
| L4 | Host-rendered cards and layout slots, and separately trusted iframe surfaces. See the [design system](vf-harness-design-system.md) for slot and token rules. |

A declarative guard rule uses `point = "pre_tool"` or `point = "tool_guard"`, a bounded
`when` expression and `decision = "allow"`, `"ask_human"` or `"deny"`. An optional `tool`
scopes the match and `reason` supplies a display explanation. The evaluator takes the frozen
arguments as `$doc`. A false predicate abstains. A failing predicate denies the call.

### Design and Ring 0

Complete the visual and interaction specification for each new visible surface, including
screens, views, dialogs and status bars, before implementation. Link the specification
from the pull request that adds the surface. See the [design system](vf-harness-design-system.md).

- SQLite recovery and the HTTP/SSE front end initialize before project plugins load.
  The plain HTML `/recovery` page works with scripts and Wasm disabled. The host keeps
  Recovery and Safe Mode reachable and handles reserved shortcuts before plugin bindings.
  See the [keyboard map](vf-harness-design-system.md#11-keyboard-map).
- The 28 px Ring 0 bar and security dialogs occupy the top layer. With a security dialog
  open, the host hides plugin iframes and suspends plugin input. The host owns the failure,
  denial and interruption indicators and keeps them visible and authoritative on custom cards.
- Plugin environments and RPC payloads exclude provider API keys, OAuth tokens and host
  bearer tokens.
- Historical `node` rows and `plugin_state_patch` entries on shared ancestors are append-only.
  The kernel records plugin changes to model prompts in `config`, `inject` or `override` nodes.
  Core records `exec(intent)` before tool side effects. Custom drivers use the same argument
  rewriting, guard checks and sandbox as Core. Project rules can only tighten host policy.

### Declarative commands and CLI tools

Save this example as `.vf/plugin.toml` to declare the browser command `/review` and the
model tool `print_text`. The manifest uses the default L0 capability level. Write command
names and shortcut targets without the leading slash.

```toml
id = "example.review"
version = "1"

[[command]]
name = "review"
description = "Review a topic"
template = 'Review ${$doc.args}'

[[keybinding]]
chord = "Mod+Alt+J"
command = "review"

[[cli_tool]]
name = "print_text"
description = "Print exactly one text argument"
argv = ["/usr/bin/printf", "%s", { param = "text" }]
```

The browser evaluates the template with the command's argument text in `$doc.args`.
For example, `/review error handling` expands to `Review error handling`. The first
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
`run`, `entry` and user services in the same manifest.

### Process and JavaScript carriers

A command carrier declares `run = ["./worker", "fixed-argument"]` with an executable inside the
plugin directory. A JavaScript carrier declares `entry = "plugin.js"`. The host starts a fresh
child per RPC against a staged copy of the approved entry bytes. A command tool can request
`sandbox = "workspace-write"` within host policy. JavaScript and probe, guard, hook and driver
requests use a read-only, network-disabled policy.

Each process exchange is JSON-RPC 2.0 on stdio with one newline-delimited JSON request and reply,
a 256 KiB frame budget and a default two-second host deadline. Stdout carries the RPC reply. The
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
levels = ["L1"]
points = ["pre_request"]
```

```js
exports.capabilities = { points: ["pre_request"] };
exports.tools = [];

exports.hook = (point, input) => {
  if (point === "pre_request" && input.step === 1) {
    return { inject: "Cite the source files for factual claims." };
  }
  return {};
};
```

### Trust, reload and browser publication

Command and JavaScript carriers, CLI templates and surfaces require workspace trust pinned to the
workspace, plugin ID and content hash. The host can inspect declarations before granting execution.
User services use a separate installation grant. A service plugin with a surface still needs
workspace trust for that surface.

Reload validates the manifest with JSON Pointer diagnostics, prepares the carrier, checks its
handshake and runs declared fixtures in isolation before publishing a new registry snapshot. A
failed candidate leaves the previous snapshot in place subject to its current trust and source
checks. `plugin_doc` reports the published declaration. The Rust `plugin_try` helper evaluates
declarative guard rules. Reload does not simulate arbitrary hook or driver actions. Three
consecutive plugin execution failures quarantine that content hash. A successful exchange clears
prior strikes before quarantine. Revocation, cancellation, an oversized host request and runner
setup failure do not count as ordinary plugin execution failures.

Browser commands, key bindings and theme values follow the published hash in the session snapshot
and `DocPatch` events. Disabled or revoked registrations and Safe Mode suppress their contributions.
The host enforces the design system's locked tokens and override limits. Check each plugin's
theme overrides independently against the default light and dark themes, and report the
static diagnostics in `/recovery`. The browser resolves combined overrides and geometry for
the actual viewport.

The browser renders `ViewSpec` with the shared bounded expression evaluator. Local values such
as a collapsed card or typed filter stay in browser memory.
The validator limits a view to 16 levels and 2,000 nodes and checks primitive placement by slot.
The stage layout refers to the host transcript, composer and tree navigation by handle. Host
actions use a fixed set of names and carry the exact branch address, view revision and
operation ID. The Web client builds the full command before sending it to `POST /v1/commands`.
The kernel checks for a prior receipt before it rejects a stale revision as `stale_view`.
Other instances keep open action IDs and currently return `unsupported`.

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
Both must contain non-whitespace text. A run tree shares a budget of 64 model calls, 256 logical
tool calls and 32 subtask starts. Child depth is at most four. The executor charges a tool batch
as a unit before any member starts and reports `driver_budget` on exhaustion.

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

### Explicit compaction

`Compact` operates on an idle branch with a settled tool history. It sends the newest eligible
text in chronological order, up to 256 messages and 32 KiB of UTF-8 total. Eligible kinds are
`user`, `assistant`, `inject`, `compaction` and `summary`. The kernel tries external
compactors in registry order and accepts the first valid summary, then tries the Core compactor.
Core supplies a deterministic extract of at most 4 KiB and the shipped binary registers it at
startup. An empty registry has no compactor, so `Compact` returns `unsupported` (HTTP 501).
A registered set that yields no summary also returns `unsupported`. The commit checks the
branch revision and records the old head as `covered_through`. Model projection uses that
boundary while keeping the original nodes and attachments available in the tree.

## 7. Plugin State

An L3 tool or eligible lifecycle hook receives the plugin's own state in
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

## 8. User Services and the Read-Only Data Proxy

A project references a service by `uses = "metrics@1"` or by
`[capabilities] uses_services = ["metrics@1"]`. Use a single reference. A bare name resolves
to its exact directory and never selects a version automatically. If both forms appear they must
agree. Service manifests cannot declare a project executable, CLI tools, process tools, points or
a writable sandbox.

The user installs `daemon` and `service.toml` under `<data-dir>/services/metrics@1/`. The default
data directory is `~/.vf`. The service installation and project workspace must be disjoint.
The service files are opened without following links. Set `sha256` to the lowercase digest of
the daemon bytes, and list explicit grants in `service.toml`.

```toml
sha256 = "<64 lowercase hex digits for daemon>"

[[grant]]
workspace = "/home/example/review"
plugin_id = "example.metrics"
content_hash = "<plugin preview content hash>"
```

Use the canonical workspace path and the preview hash for the exact project plugin. The
installation grant authorizes a service-only registration without a second project execution
prompt. An independent surface grant is still required for a plugin iframe.

| Authenticated HTTP request | Result |
| --- | --- |
| `POST /v1/sessions/{session}/branches/{branch}/plugins/{id}/data-token` with JSON `{}` | `{"token":"..."}` for this plugin and session branch. |
| `GET /plugin-data/{token}/{path}` | The daemon's JSON result for that path. |
| `DELETE /plugin-data/{token}` | Revokes the ticket and waits for its peer to exit, then returns HTTP 204. |

The proxy accepts only GET reads with a path of at most 1024 bytes. Each nonempty segment uses ASCII
letters, digits, `.`, `_`, `-` or `~`. It rejects dot segments, query strings and percent
encoding. The host binds the ticket to the live session, branch, plugin hash and grant generation.
Disable and re-enable cannot revive the ticket. The host revalidates before launch and before
returning data. Changes to installation files are checked at access time. There are at most 32
active tickets per server instance, each with a queue of eight requests and a five-minute lifetime.

On the first read the host lazily launches a dedicated persistent peer for the ticket. It starts
from the pinned daemon bytes with a cleared environment and system `PATH`, applies read-only and
network-disabled policy, and denies reads of the workspace and host data directory. The only RPC
is `data.get` with `{"path":"series/latest"}`. The daemon answers a numbered JSON-RPC 2.0 request
with a matching ID and `result` in one newline-delimited frame of at most 256 KiB. Each exchange
uses the host deadline, two seconds by default. The peer has no
initialization handshake. A failed exchange closes the ticket and process without replay. The data
proxy requires normal host authentication. The browser shell has no automatic service ticket mount.

## 9. Sandbox Backends

Core derives the effective `SandboxPolicy` and owns its monotonic `tighten()` composition.
The policy carries a mode (`ReadOnly`, `WorkspaceWrite` or `DangerFullAccess`), writable roots,
denied reads and a network flag. A workspace-write policy without a primary root does not gain
one during command preparation. The shipped binary selects native macOS Seatbelt or Linux
Landlock/seccomp. Built-in file tools and exact-read grants use local file operations.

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

```rust
let archive = kernel.export_session(&source.session)?;
let imported = kernel.import_session(destination_workspace, &archive)?;
```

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
Structured file-write and rollback paths must be relative and use normal path components. Import
binds a fresh session to the normalized UTF-8 destination and inserts the remapped history, state
and blobs in one transaction. Plugin JSON stays opaque. Import creates no workspace files and
restores no live approvals, runs, mounts, plugin grants or provider continuations. Export
converts model selections to inert history and drops their model and effort fields. Import
rejects active selection records. A host can attach explicitly after import.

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
| `subscribe(addr, cursor)` | Replays durable events after a change log sequence, then streams live events. Events with `seq = None` are volatile drafts that a slow reader may drop |
| `snapshot(addr)` | Committed path, active run, pending approvals and steer receipts |

- **Durable approvals**. A guard vote of `AskHuman` writes `exec.state = 'awaiting'`, parks the run and emits `ApprovalRequested`. `Resolve` compares the stored fingerprint and settles the approval once, in the process driving the run. `Allow` changes `awaiting` to `approved`. Launch and its intent check follow separately.
- **Moving a head during an active turn**. `MoveHead` away from the active run's tail frees the
  branch at once. A `running` run becomes `fenced`. For a `parked` run, the kernel applies
  interruption to its linked descendants first, then to the run itself. In the same transaction,
  it denies outstanding approvals, fences runs with an unresolved tool intent, and closes runs
  without an intent as `interrupted`. A fenced run can append late receipts to its old tail
  before closing as `interrupted`, leaving the new branch head in place. Closing a run
  interrupted by the move marks queued steer entries `unapplied(forked)`.
- **Session overlay**. `publish_overlay(addr, contribs)` stores host tools and prompt sections in memory as `Origin::Session`. `pin_workspace(addr)` merges the global snapshot, the host overlay and the project plugins enabled for the session in SQLite. A session tool may not shadow a registered tool.
- **Steer**. `Steer` accepts input for an active turn by `turn_key`. The same `op_id` with the same content returns the original receipt and different content is a conflict. Entries become `User(steered)` nodes after a tool batch commits and before the next model call.
  Normal completion waits for queued input to settle. Cancellation and owner crash also mark
  queued entries `unapplied` with a reason.
- **Credentials and child processes**. `Secret` implements neither `Serialize`, `Debug` nor `Display` and zeroes its bytes on drop. Child processes get `Stdio::null()` or `Stdio::piped()`, never inherited stdio.
  With a native sandbox backend, `bash` runs each command in its own process group and kills
  the group when the call ends, times out or is cancelled. External runners follow the
  [provider cleanup contract](#9-sandbox-backends).
  Built-in file tools refuse paths that leave the workspace through `..`, through a symlink or through a symlink whose target does not exist yet. Library code writes logs to stderr only, so stdout stays free for the protocol of the mode.
- **One binary, three modes**. `vesperforge-harness serve` runs the HTTP front end (`POST /v1/commands`, Server-Sent Events, `GET /blob/{hash}` with immutable caching, and the zero-Wasm `/recovery` page built from plain HTML forms). `vesperforge-harness acp` runs the Agent Client Protocol front end over stdio and reaches the same kernel in process. `vesperforge-harness js-worker` runs JavaScript plugins. When `VF_HARNESS_TOKEN` is set, the HTTP listener authenticates API and browser requests.
- **Standalone distribution**. The harness release embeds the browser shell in the same executable as all three modes. The harness and inference archives build independently.
- **ACP model and effort options**. New, load, resume and successful config changes return
  the full `configOptions` list. Repeat `--model` to declare the allowed IDs. The first ID is the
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

- **ACP session tools**. The stdio front end accepts Streamable HTTP MCP endpoints supplied on session new, load and resume. It discovers their tools as `mcp__<server>__<tool>` and runs them through the normal tool guard. The HTTP connect, initialize and list requests have a 30-second limit, the initialized notification has a 5-second limit and discovery as a whole has a 60-second limit. Each tool call has a 900-second total limit that includes reading the response body. Turn cancellation stops in-flight tool calls. Disconnect and overlay replacement close the previous mount and cancel its requests.
- **MCP responses**. SSE accepts explicit and default `message` events, joins their `data` lines and ignores other event types. JSON-RPC errors report the remote code and up to 256 characters of sanitized message. The harness drops the message when it detects a transport dump and omits JSON-RPC error data. It scrubs known credentials and session IDs from diagnostics and tool output, including decoded and escaped query credentials. Short values match as whole tokens.
- **ACP turn usage**. The prompt result sums input, output, cache reads and cache writes over the root run and its descendant runs. Current context usage remains tied to the root's last model call. Input counts only uncached tokens. When the model provides usage, the total includes all four categories.
- **Layering checks**. `crates/vf-harness/tests/architecture.rs` fails when `src/kernel/` or `src/ext/` references a front end or an HTTP crate, when `vf-harness-proto` contains a transport word, when a child inherits stdio or when `Secret` gains a printable or serializable trait.

## 12. Distribution and Source Builds

The release workflow builds a standalone harness archive for Apple silicon on
macOS 26.2 or newer. Download `vesperforge-harness-<version>-aarch64-apple-darwin.tar.gz`
and its `.tar.gz.sha256` from the same GitHub release and verify the checksum
with `shasum -a 256 -c`. Unpack the archive and run `bin/vesperforge-harness`
from any directory. The archive contains the executable, license and
third-party notices. The Web client is compiled into the executable. The
harness connects to a model endpoint you provide and needs no local MLX
installation. The inference archive and its Homebrew formula continue to
distribute the inference and benchmark binaries with Apple MLX.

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
assets=$(mktemp -d)
wasm-bindgen --target web --out-dir "$assets/bindgen" web/target/wasm32-unknown-unknown/release/vf_web.wasm
tools/release.sh stage-harness-web "$assets/bindgen" "$assets/stage"
VF_HARNESS_EMBED_WEB_DIR="$assets/stage" \
  cargo build -p vf-harness --bin vesperforge-harness --features embed-web --release --locked
```

Run the browser checks with Node 24 and headless Chromium. These commands
exercise the embedded client. Add `--web-dir web` to exercise the client
from the checkout instead.

```sh
node tools/harness_web_e2e.mjs --harness-bin target/release/vesperforge-harness
node web/harness_slash_e2e.mjs --harness-bin target/release/vesperforge-harness
```

Add `--screenshots-dir DIR` to either check to save PNGs of the session or
slash menu. Set `TMPDIR=/tmp` if Chromium needs a shorter Unix socket path.
