# VF Harness design system

This document specifies the visual language, design tokens, component geometry and screens of the VF Harness Web and desktop client
(`web/crates/vf-web` on `web/crates/vf-gpui`). `web/assets/theme-tokens.json` is the machine-readable source for token values.
`ThemeTokenStore` embeds it, and the zero-Wasm `/recovery` page uses the generated `recovery-theme.css`.

Specify the visual design and interactions for each new screen, view, dialog or bar here before implementation.

## 1. Principles

1. **Density with calm.** The timeline shows many turns and tool calls at once. Chrome stays quiet so content and state carry the signal.
   Brand blue marks focus, active state and primary actions.
2. **State is never color alone.** Every status has an icon, a word and a color. Tool card status capsules and the `[Raw]` toggle are drawn
   by the host and cannot be restyled or hidden.
3. **Tree first.** Revert and fork move pointers. The interface says what moved, shows that nothing reran, and never starts work on its own.
4. **Keyboard first.** Every action has a shortcut or a command palette entry. Reserved keys (interrupt, Safe mode, approval) cannot be
   rebound by plugins.
5. **Fail small.** Host islands, the host menu and `/recovery` stay reachable in every state.

## 2. Palette

The palette is neutral. Brand blue marks the primary action, running activity, progress, focus and active values. Amber means a person must
act, red means failure and green means an explicit pass. Row selection and hover use neutral grays. Surfaces, the topbar, the rail, the run
dock, menus and panels use solid plates. No font ships in the binary: system stacks from section 4 apply.

| Color | Used only for |
| --- | --- |
| Accent blue | Primary CTA, keyboard focus and drag target rings, running activity, progress, active values/pills, prose links (`pal.link`) and text selection wash (`pal.selection_wash`) |
| Amber | Waiting on a person: approval cards, waiting dot, high-risk permission chip |
| Red | Failure and removed lines |
| Green | Explicit pass, added lines and resident models |
| Reversed (`ink` fill, `paper` label) | Strong interrupt and destructive actions: `Stop`, discard, irreversible or interrupting confirms |
| Neutral | Selection, prompt blocks, tags and everything else |

## 3. Color tokens

### 3.1 Semantic tokens

The 25 core color tokens live in `web/assets/theme-tokens.json` (`themes.light`, `themes.dark`). Only `sep`, `sep-strong`, `hover` and
`selected` accept alpha in overrides. Host-only workbench colors and materials below sit outside the token set and never take overrides.

| Token | Role (values in `theme-tokens.json` unless noted) |
| --- | --- |
| `canvas`, `paper`, `card`, `card-raised` | Run rail and backdrop, stage/topbar, stream cards, run dock and raised cards |
| `bubble` | Prompt blocks and pinned prompt row |
| `ink`, `ink-2`, `ink-3` | Primary text / reversed fill, secondary text, faint meta (receipts, hints, placeholders, skipped) |
| `accent`, `accent-ink`, `accent-fill`, `on-accent` | Focus/drag rings and core toggles, high-contrast blue text on soft/nested floats, primary button fill, white label on primary fill |
| `ok`, `warn`, `warn-dot`, `err`, `deny` | Explicit pass / resident model, waiting/high-risk text, waiting dot, failure, sandbox/guard refusal |
| `diff-add`, `diff-add-ink`, `diff-del`, `diff-del-ink` | Added/removed opaque line backgrounds and signs/counts |
| `sep`, `sep-strong`, `hover`, `selected` | Hairlines, stronger outlines, hover fill, selected rows/chips |
| `well` (host) | Light 2% black, Dark 16% black. Recess for code, diffs and output |
| `control_well` / `page_segmented_well` (host) | Light 5% black, Dark 16% / 65% black. Recess for segmented controls |
| `float` / `float_2` (host) | Light `#FCFCFB`, Dark `#2E3034` / `#3A3C40`. Solid menus, panels, dialogs and nested floats |
| `pause_card` (host) | Light `#EBEBE8`, Dark `#27292D`. Ask, Plan and Team question cards |
| `card_well` (host) | Light `#F4F4F2`, Dark `#1F2124`. Sidebar/roster cards, Launchpad bar and starter chips |
| `code_bg` (host) | Light black 15/255, Dark white 18/255. Inline code tint |
| `link`, `active`, `progress`, `activity`, `marker` (host) | Brand blue (`#2463EB` Light, `#6B9DFF` Dark) for links, active state, progress, spinners and markers |
| `accent_soft` / `selection_wash` (host) | Brand blue at 10%/16% alpha (active capsules, flashes) and 56/255 alpha (text selection) |
| `scrim` / Float plate / Plate edge (host) | Scrim `#00000012` Light / `#00000052` Dark. Opaque DOM plate `#FCFCFB` / `#2E3034`. 1 device-px `HAIRLINE` edge (22% white top edge in Dark) |

### 3.2 Run status semantics

| State | Token | Icon | Used for | Never used for |
| --- | --- | --- | --- | --- |
| Success | `ok` | check | Tool done, exit 0, test pass | Plugin claim without host receipt |
| Running | `activity` | spinner | Streaming, tool executing, upload in flight | Idle states |
| Waiting | `warn` | dot | Approval, interrupted, unknown result after a stop or crash, degraded plugin | Errors |
| Denial | `deny` | shield | Guard or OS sandbox refusal (may allow one-time elevation) | Runner failure |
| Error | `err` | cross | Non-zero exit, tool failure, runner failure, isolated plugin | Policy refusals |
| Skipped | `ink-3` | dashed circle | Call that never ran on this branch | Pending calls |

Denial and error share red but stay apart by icon and word.

### 3.3 Plugin item status

Available items have no mark. Busy uses the brand-blue spinner, attention uses an amber dot, failure uses a red cross, and inactive uses a
hollow gray dot with dimmed text.

### 3.4 Syntax palette and contrast thresholds

The eight syntax roles (`keyword`, `function`, `number`, `type`, `string`, `comment`, `operator`, `plain`) live in
`web/assets/theme-tokens.json` (`syntax`) and reach at least 4.5 contrast on `card`, `diff-add` and `diff-del`.

`theme-tokens.json` verifies 136 WCAG 2.1 contrast pairs across four minimums:

- **4.5**: text (`ink`, `ink-2`, `accent-ink`, `accent` on paper/cards, `ok`, `warn`, `err`, `deny`, diff inks on diff fills).
- **4.0**: primary button label (`on-accent` on `accent-fill`).
- **3.0**: UI graphics (`accent` on `canvas`/`bubble`, `warn-dot` on `paper`/`card-raised`).
- **2.5**: faint metadata (`ink-3` everywhere, `warn-dot` on `canvas`).

`ink-3` is below 4.5 everywhere and is restricted to skippable metadata. Status text belongs on `paper`, `card` or `card-raised`.

## 4. Geometry, type and layout tokens

Geometry token defaults and ranges live in `web/assets/theme-tokens.json` (`geometry`): `radius-overlay` 14 px (12-18), `radius-card` 10 px
(8-12), `radius-block` 6 px (4-8, concentric dock/palette controls use 8 px), `space-unit` 4 px (3-6), `text-base` 13 px (12-16, topbar
stays fixed at 13 px), `host-island-height` 40 px (locked), `sidebar-left-width` 232 px (200-420), `sidebar-right-width` 420 px (420-560),
`panel-bottom-height` 220 px (120 to 60% of viewport below topbar). Status badges and switches are capsules.

Structural lines use `HAIRLINE` (0.5 logical px, rounded to whole device pixels with a 1-px minimum and half-pixel centering for odd
widths). On macOS, Chrome falls back from `SF Mono` to `Menlo` (0.602x advance) while `vf-desktop` resolves `SF Mono` (0.618x).

### Type roles and scale

Every theme `type_scale` step scales by `text-base / 13` (multiplied by the 1.0-1.5 font scale).

| Workbench role | Theme step | Size / line | Use |
| --- | --- | --- | --- |
| `Meta` | `xs` | 11 / 16 | Group labels, receipts, keycaps |
| | `sm` | 12 / 16 | Rail rows, tool card details |
| `Mono` | `code` | 12 / 20 | Paths, commands, hashes, code, live/aligned numbers (monospace) |
| `Ui` | `base` | 13 / 18 | Interface labels, buttons, controls |
| `Prompt` | `body` | 14.5 / 22 | Prompts and composer input |
| `Prose` | `lg` | 15 / 24 | Transcript prose and Markdown H3+ |
| `Title` | | 16 / 24 | Card/dialog titles and Markdown H2 |
| `Heading` | | 18 / 26 | Markdown H1 |
| `WorkspaceTitle` | `xl` | 20 / 28 | Empty-state workspace name |

Weight 400 is for body text, 500 for titles, names, active items, prompts and live readings, and 600 for Markdown bold/headings/tables and
the empty workspace name. Metadata rows separate items by 12 px (two spaces in tooltips). Mixed CJK/ASCII text wraps between Han characters
while keeping ASCII words and model names whole when they fit, keeping `，。、；：？！）」』》】”’…` with preceding text and `（「『《【“‘` with following
text.

### Layout, touch, interaction and motion rules

- **Universal breakpoints**: At **712 px and wider**, the Right Stage docks beside the stage (minimum 360 px drawer plus 352 px stage) and
  resizes in one frame. Below **712 px**, it slides over a scrim as an overlay drawer (`min(viewport - 44, 420)`). The Run Rail docks when
  at least 352 px remain for the stage (584 px alone), auto-opens from 733 px (keeping the Deck > 480 px), and yields to an overlay drawer
  when a docked Right Stage leaves < 352 px. Later sections state only exceptions to these rules.
- **Universal coarse-pointer target rule**: With a coarse pointer, interactive targets expand around their center to at least **44 by 44 CSS
  px** (stacked rows, buttons, tabs, chips, headers, controls), clipped by covering surfaces or closer neighbors.
  `pg8_coarse_pointer_targets` enforces zero undersized visible targets at 390x844, 640x844 and 1024x768 with two exceptions: Run Rail group
  headers (34x200 px min) and unified diff code rows (19x160 px min).
- **Stream rhythm**: Turns sit 24 px apart. Prose/cards/images start 12 px below a prompt (step rows 6 px). Cards keep 12 px vertical
  margin, neighbors 8 px, consecutive rows 0 px. Team stage uses 24 px above user messages, 12 px above author switches/events, 8 px for
  same-author continuations. Right drawer content starts 16 px below the top edge, cards sit 12 px apart, bottom padding 16 px.
- **Modal tiers**: Confirm dialogs are up to 420 px wide (560 px with path lists or 3 footer buttons), 16 px viewport margin, 20 px side /
  16 px vertical padding, 28 px right-aligned buttons (8 px gap, wrapping confirm alone onto the bottom row). Review dialogs use the section
  13 frame.
- **Hover, press and focus**: Outlined buttons/chips/rows fill `hover` then `selected`. Primary (`accent-fill`) keeps >= 4.5 contrast (Light
  darkens 20/255 hover, 41/255 press. Dark +13/255 white hover, 26/255 black press). Text fields share a 1 px `accent` border plus a 2 px
  22% `accent` halo (`err` when invalid).
- **Motion and shadows**: Critically damped springs (`OVERLAY` / `OVERLAY_EXIT` for floats, `PANEL_UNIT` for narrow drawers, `PANEL_PX` for
  Launchpad-to-dock move, `FLING` for touch coast). Hover 120 ms, press 80 ms. Closing surfaces release input on frame 1. Initial load,
  switches, reconnects, resizes and `prefers-reduced-motion` settle immediately. `RenderedAppFrame.composer_clip` is currently `None`.
  Shadows: `SHADOW_XS` (1/3 px), `SHADOW_MENU` (2/8 px), `SHADOW_PANEL` (6/20 px), Light black 28/255 alpha.

## 5. Theme override safety clamp

Only user themes can override tokens through `ThemeTokenStore`. Plugins and project manifests cannot override themes.

- `host-island-height` is locked. Status tokens (`ok`, `warn`, `warn-dot`, `err`, `deny`) may shift hue by at most 20 degrees in a user
  theme and must pass all contrast constraints.
- Color overrides accept `#RRGGBB` or `oklch(L C H)` (`invalid_color` otherwise). Only `sep`, `sep-strong`, `hover` and `selected` accept
  alpha below 1. Out-of-sRGB colors lower OKLCH chroma.
- Failing contrast pairs move foreground OKLCH lightness away from background in 0.005 steps until ratio >= minimum + 0.05 and emit
  `contrast_clamped`. Geometry values outside section 4 ranges clamp and emit `geometry_clamped`.

## 6. Shell layout and slots

### 6.1 Frame

Everything below draws on the canvas except the composer `<textarea>`, command palette query and inline rename/path `<input>`, which are DOM
inputs positioned each frame.

```text
+-- Run Rail 232 px --+-- Topbar 40 px (44 px coarse) --------------------------------+-- Right Stage --+
| workspace           |  workspace / session   [branch v]  [+A -D]      [⌘K]  [i] [=] | Details | Changes |
| sessions by group   +-----------------------------------------------------------------+ Changes | Team  |
| [...] row menu      |                                                                 |                 |
|                     |   Work Stream: prompts, work rows, replies, cards               | drawer 360 to   |
|                     |                                                  toast [Undo] x | max, resizable  |
|                     |   +-- Command Deck ------------------------------------------+  |                 |
|                     |   | Pulse Bar (while a run works)                            |  |                 |
|                     |   | tray: queue rows, then attachments                       |  |                 |
|                     |   | composer text area                                       |  |                 |
|                     |   | [+] model  permission  context ruler     hints [Stop esc]|  |                 |
|                     |   +----------------------------------------------------------+  |                 |
+---------------------+-----------------------------------------------------------------+-----------------+
```

| Part | Spec |
| --- | --- |
| Run Rail | 232 px wide. Worktrees group under their source workspace. Headings use final dir name (parent added on collision, hover shows full `~` path), stay ordered by name, and remember fold state. `Active` stays open above, `Archived` starts folded at the bottom. Status priority: `Asks you`, running, failed, unread dot, background process count, age. Row `···` menu: `Rename`, `Copy as Markdown`, `Export Markdown`, `Archive` / `Unarchive`. |
| Topbar | 40 px (44 px coarse). Breadcrumb, branch chip (tree), `+A -D` chip (Changes), `⌘K`, drawer toggle, host menu. Archived sessions show a 12 px `Box`. When title < 120 px, drops `⌘K`, worktree label, branch name, `+A -D` counts and workspace name in order before compacting. Below 480 px, title keeps >= 40% at 390 px, and blocking dialogs yield drawer close to host menu. |
| Work Stream | Centered column matching Command Deck width, scrolling under the Deck's 150 px top fade (section 9.2). |
| Command Deck | Floats 16 px above bottom (10 px narrow), radius 14. Pulse Bar and tray grow upward so the text area stays steady (section 9.5). |
| Right Stage | `Details`, `Changes` and `Team` tabs following the 712 px dock/overlay rule (section 9.7). `PathSnapshot.stage_layout` stays on the wire for compatibility. |
| Toasts | Right-aligned with Deck, 8 px above Deck or `/btw` card (16 px above bottom without Deck, 12 px above plugin footer). Stream keeps 48 px reserve. Actionable toasts take precedence. Archive toast shows `Archived` with `Undo` for 6 s. |
| Hidden page | Tab title prefixes `● ` (waiting) or `✓ ` (done) with a 6 px amber/green favicon dot until return (section 9.8). |

### 6.2 Plugin pages

The host draws regular plugin pages directly from declarative `ViewSpec`. Only free-canvas pages (`surfaces/*.html`) load inside a sandboxed
opaque-origin iframe, which becomes `display: none` and pauses `MessagePort` delivery while a security dialog is open. See
[architecture.md](architecture.md#5-plugin-declarations-and-publication) for declaration syntax.

- **Tabs and maximize**: Right Stage shows up to 2 plugin tabs (shortened to 64 px) before moving extras into the overflow menu. Maximizing
  fills between Topbar and Deck in one frame while keeping the Pulse Bar visible. `Esc` restores split view then closes. Tile pages fill
  width (forms <= 680 px). Other pages center in a 680 px column.
- **Workbench, stage and three-pane layouts**: A workbench splits at page width >= 660 px (420 px sidebar if >= 420 px remain, else 360 px
  if >= 300 px remain) with a 56 px footer (84 px / 96 px touch with a choice or detail items) and 8 px section gaps on `card_well`. Stage
  layouts keep a right inspector from 760 px and stack below (max 160 px stage height). Three-pane layouts move navigation to a horizontal
  row below 1100 px and use Back below 720 px.
- **Service notices and updates**: A 28 px notice shows startup, lost updates, restarts, offline or isolation (offering `Reset`). Live
  patches pause during manual editing, slider drags and single-select menus. Receipt lists load older rows within 120 px of bottom. Record
  lists show `Showing the latest 64` at cap.
- **Details and confirmations**: Flat rows indent 14 px per level with guides. Modified markers sit after labels (20 px desktop / 44 px
  touch reset target). Choice menus cap at 10 rows with search above 8 options. Confirmed actions open a centered dialog with plugin name
  and host reason, `Cancel` focused (`Esc` dismisses) and reversed button / `Mod+Enter` submitting original args.

## 7. Primitive specifications

| Primitive | Visual placement and interaction |
| --- | --- |
| `section` | Foldable section with up to 4 heading controls. |
| `list` | Rows or square-recessed tiles with group headers and empty message. Media tile subtitles use a dark top-left label. Pending global task tiles show a corner cancel button. |
| `item` | Leading icon, status space, progress, right-aligned value (mono for readings like `02:18`, `3/5`, `60%`) and trailing controls. Sliders or 2+ controls wrap to row 2 on touch or when title < 120 px. Query list rows keep fixed height. |
| `field` | Label paired with toggle, choice, number, input or button. Choice/number/input wrap 4 px below label when narrow. Adjacent touch fields keep 8 px gap. |
| `image` | Preserves aspect ratio. Click opens viewer. |
| `toggle` | Boolean switch. |
| `choice` | Up to 6 single-select options use segments if they fit. Longer or multi-select opens a right-aligned menu (>= 8 px from panel edge). |
| `number` | Bounded values (<= 200 steps) use a slider track (min 72 px with marks) that commits on release, plus a 40-56 px mono readout supporting direct entry. |
| `input` | Native input committing on blur (`Enter` submits single line). |
| `button` | At most one primary button per page. Others use secondary or ghost. |
| Plugin actions & forms | Overflow buttons move to `More` before split buttons and choices. Footer menus open upward. Tags wrap with individual remove targets. |

Offline pages keep local state, navigation and composing active while disabling plugin calls.

### 7.1 Global pages

The Run Rail ends in a fixed divided list of user-global plugin pages and `Settings` (16 px icons, 32 px desktop rows, sorted by title, 5+
entries show 3 plus a `More` row, promoting the active plugin into slot 3). Active global tasks show a spinner and step count (`12/28`) or
queued count, and a static attention dot when finished off-page. Safe mode dims plugin entries.

Global pages span the central and right stage with a return row below the Topbar showing the origin session and run state (click, `Esc` or
browser Back returns with state intact). `Settings` centers `General` (Theme, Notify when away) and `Plugins` (Everywhere and workspace
status, hash, manage actions) in the 680 px column. Draft-replacing page actions offer `Undo` for 6 s.

## 8. Ring 0 host islands and plugin health

### 8.1 Ring 0 host islands

Ring 0 is two host islands drawn last in built-in theme colors at fixed 13 px. The left island holds the sidebar toggle, session title (or
first prompt line, or muted `New session`), branch capsule (if multiple branches) and another-branch running capsule (replaced by a `warn`
reconnect capsule when reconnecting).

The right island holds the permission capsule (`Ask`, `Read only`, `Sandbox auto` or amber `Full access`, plus globe when network is open)
or amber `Safe mode`, inspector toggle and host menu button (7 px `err`/`warn` dot when plugins need attention). Below 640 px, the left
island keeps toggle and title and the permission capsule keeps its icon. While a security dialog is open, only the host menu button reacts
above the scrim.

### 8.2 Host menu and plugin health

The host menu uses built-in `Palette2026` on a solid `float` plate (256 px wide, 420 px with plugin records, 30 px desktop rows, radius 10,
`SHADOW_MENU`). While open, plugin iframes get `pointer-events: none` and `inert`.

```text
+--------------------------------------+
| Safe mode                      (o )  |  30
| Open Recovery                     ↗  |  30
| ------------------------------------ |   9
| All plugins                          |  30
+--------------------------------------+
```

- **Rows**: When a writable solo session is open, `Hand off` appears first under a separator. `Safe mode` is a 28x16 switch. `Open Recovery`
  opens `/recovery`. `All plugins` opens `Settings > Plugins`. Conditional rows (reconnecting, sign in, unavailable target, `Sign out` when
  `can_sign_out: true`) appear under separators with 6 px status dots. Explicit sign-out (`POST /auth/logout?app=true`) and `401`
  immediately fence the stream, keep the in-memory draft and clear stored `vf.draft:` keys.
- **Plugin health groups**: Shown outside Safe mode when plugins need attention (`Isolated`, `Rolled back`, `Degraded`, `Needs trust`).
  Three consecutive execution failures isolate a plugin hash, 5 service crashes in 60 s isolate a service. Each row shows plugin ID, 7-hex
  hash, state, failure reason and actions (`Reset`, `Reload`, `Review trust`, `Details` with last 12 stderr lines, `···` overflow for
  Disable / Copy diagnostics / Copy path). Screen readers receive a polite live announcement on degradation.
- **Status copy**: Device approvals show `lock always asks` or `target domain could not be verified, always asks`. Image stages show
  `Queued`, `Loading model`, `Preparing`, `Generating`, `Finishing`, `Upscaling` or `Working`, with step counts (`12/50`) and queue depth
  (`2 ahead`).

### 8.3 Reload failed strip (last known good kept)

When `plugin_reload` fails and keeps the last known good snapshot, a 32 px non-blocking strip sits at the top of the Work Stream (`well`
fill, 2 px `warn` left rule, bottom `sep`):

```text
+ ! canvas-view reload failed at stage 3 of 4 (self test). Still running 9d40e8a.   [Details] [Reload] [x] +
```

Multiple failures collapse into one strip (`N plugin reloads failed`). `Details` expands (160 ms) to show the 4 stages (`Validate`,
`Handshake`, `Self test`, `Swap`) with JSON pointer diagnostics. `Reload` reruns with a 12 px spinner. Dismiss `[x]` hides until a different
hash fails. Success shows an `ok` confirmation for 3 s then collapses. Agent-initiated reloads append `started by the agent`.

## 9. Web client screens

### 9.1 Recovery page (`/recovery`)

Static HTML and CSS served before any plugin loads, with zero Wasm, zero scripts and `Cache-Control: no-store`. `POST /auth/logout` checks
same-origin only, while `POST /recovery/sessions/revoke-all` and recovery state-mutating forms check same-origin plus a CSRF nonce. It links
`/recovery/theme.css` (`recovery-theme.css` generated from `theme-tokens.json`) and renders a fixed `host-island-height` top bar with `Open
app` and `Safe app` links preserving the target session and branch query parameters.

Sections rendered by `front/web/recovery.rs`:

- **Status**: Core `running` version and uptime, plus SQLite health (`ok` journal mode, session count and active runs, or `error`).
- **Browser sessions** (when authenticated): `Sign out` (`POST /auth/logout` for browser cookie sessions) and `Revoke all sessions` (`POST
  /recovery/sessions/revoke-all`).
- **Project plugins**: Lists installed project plugins for the target session with disable controls (or `No project plugins installed`).
- **Safe mode**: Form submitting `GET /?safe=1` with hidden session/branch inputs to open the app with plugin UI contributions ignored.
- **Stage layouts & Diagnostics**: Layout reset controls when present, plus `Download diagnostics` (`GET /recovery/diagnostics`).

Keyboard navigation uses native tab order with a 2 px `accent` focus ring and no custom shortcuts.

### 9.2 Work Stream

The stream displays turns from root to active branch head. A prompt is a `bubble` block (radius 10) with hover action keys at top right
(Copy, Details, Rewind, Show in tree, folded into `···` below 640 px or on coarse pointers). Copy puts the turn on the clipboard as Markdown
and flashes a check for 1.2 s.

- **Work rows**: Consecutive thoughts and tool calls fold into one 28 px work row (step count, failure cross, `+A -D` pill). Non-empty reply
  prose, outgoing team posts (6-line cap with `+N lines`) and milestones split work rows. Solo work rows start closed, and expanded rows
  list steps on a 1 px rail (commands show last 14 lines, expanded thoughts cap at 4-12 lines, follow tail until scrolled up and fade 16
  px).
- **Turn receipts and handoff rows**: Finished turns with telemetry end with a 11/16 mono receipt line (`time`, token-weighted `prefill`,
  `decode`, `cached > 0%` dropped below 640 px) that opens `Details`. Hand off and summary rewinds insert a 28 px `Summary` row with
  `Handoff` icon and `before -> after` counts (`19k -> 2.1k`).
- **Tool rows and media**: Tool rows show tool, main arg and `duration_ms`. Foreground `bash` shows elapsed time after 1 s and reveals a
  5-line recessed live tail after 400 ms of output (held >= 600 ms). Tool images sit 8 px below their row (single fits 320 px height,
  multiple use square cells, 6 px gaps, 1 row desktop / 2 columns < 900 px, `+N` scrim on cell 4). Network images fade in over 120 ms.
- **Stopped calls**: After a stop, a call without a result shows the waiting dot if it may have run, or the skipped circle if it did not.
  Its open row and its step in `Details` say so in one sentence. Neither counts as a failure.
- **Scroll, Markdown and selection**: Opening a row animates 140 ms ease-out (skipping bodies taller than viewport) while anchoring the
  viewport. Stream follows tail at bottom and stops on manual toggle/scroll. Markdown renders headings (weight 600), lists, tables,
  inline/fenced code (with copy key) and HTTP/HTTPS links (`accent`, new tab no opener), raw HTML renders as text. Pointer drag selects
  canvas text in blue (`Mod+C` copies plain text, touch selection is disabled).

### 9.3 Cards in the stream

| Card | Spec |
| --- | --- |
| Diff | `edit`/`write` ending a turn: status letter, path, `+A -D` and diff preview. Head opens Changes. |
| Command | Background commands stay in their own card, final-turn textless `bash` expands on settle. Running: 6 px accent dot, timer, Stop, last 5 lines (expandable to 20, 12 narrow). Exit 0 check, failure cross+code, or `stopped`/`ended`. |
| Approval | `amber_bg` wash, shield icon, structured wrapped frozen args (24-line cap + `N more lines` except `memory_write`, 2-col KV for MCP/plugins), `Deny`, `Allow once` (500 ms arm, split menu for eligible session rules, never `memory_write`) and `Deny and steer` when draft is non-empty. `Mod+Enter` allows focused card. `Mod+Shift+Enter` approves with its session rule when eligible, focused >= 500 ms and visible. `Enter`/IME/repeat never approve. |
| Plan | `pause_card`, `Checklist` icon, title, optional Markdown summary, steps, `Implement` (500 ms arm, restores prior mode) and `Revise`. Collapses (220 ms) to a 28 px Plan row (`n/m`). Turns started by `Implement` hide their prompt bubble and use the Plan row as proxy. Plan-blocked tool steps show a 12 px `Eye` in `fg3` without counting as failures. |
| Question | `pause_card` for `ask_user`: `Chat` icon, question, `X` skip, 2-4 options (1-4 keys or checkboxes + `Submit`, 500 ms arm) and optional `Other`. Collapses (220 ms) to a 28 px row. |
| Error | Borderless `red_bg` wash, warning icon, wrapped summary + mono detail/status code, at most one primary key (`Retry` if retryable, else `Switch model`) plus secondary recovery keys (omitted in read-only views). |

With a draft during a pending approval, the first `↵` focuses `Deny and steer` (re-armed 500 ms) and scrolls it into view, the second `↵`
denies then steers. Background job wakes start with a 28 px wake row (`job_wait` shows Clock icon and timer). Live background processes show
a Topbar count opening the `Processes` popover (`Up`/`Down`, `Enter` locate, `Backspace` stop, `Stop all` when >= 2 live). Blocking
processes show counts in rollback, archive and worktree dialogs (`Stop them`).

### 9.4 Session tree and rewind

Open via `/tree`, `Mod+Shift+T`, `Mod+Shift+B`, topbar branch chip or command palette. Floats centered over the stage (<= 720 px, >= 24 px
side margin, full-stage sheet below 560 px) so a docked rail stays visible under the scrim. Long-press a row for `Label` and `Details`.

- **Columns and filters**: Active path sits in column 1, side paths indent 1 column below their fork (collapsed sides show first prompt +
  hidden count). Filters: `Prompts`, `All` (folds tools into `N steps` non-target row) and `Labeled`. Opens scrolled to bottom with latest
  prompt selected.
- **Navigation and rewind**: Selecting a prompt moves head before it (returning text/images to composer), selecting a reply/tool moves after
  it. Footer previews abandoned turns, file restore (default on, opens compare drawer on conflicts) and `Carry a summary` (default off,
  remembered). Active runs allow browsing but block navigation. `Rewind`, `z` and `/rewind` act immediately when no tracked file changes
  exist and offer 6 s `Undo`. Stream sibling counter `< 1/2 >` switches sibling tips without touching workspace files. Team views omit tree,
  siblings and rewind.

### 9.5 Command Deck

The composer is a native DOM `<textarea>` positioned inside the Deck around the Pulse Bar, tray and control row.

#### 9.5.1 Pulse Bar

Shown while a run works: phase (`Queued`, `Loading weights`, `Prefilling`, `Decoding`, `Summarizing`), current rate (`1.9k tok/s` above
1000), progress counts (`64k of 140k`), `cached %`, 64x14 speed line, 2 px progress bar and server-anchored elapsed timer. Narrowing drops
secondary prefill rate, then `cached`, then speed line.

In Team mode, the 28 px Team Pulse Bar shows `N of M running` (or `Queued`), summed prefill/decode rates, a brand-blue team decode sparkline
and wave timer (dropping sparkline, prefill, decode, timer in order). When a pending `ask_user` or approval card scrolls out of view, the
Pulse Bar surfaces it (`Jump`, or one-line `Allow once` for simple `bash` calls), prioritizing questions over approvals.

#### 9.5.2 Composer Input and Queue Tray

- **Text area**: Placeholders adapt to state (`Ask, or type / for commands`, `Plan, ...`, `Revise the plan`, `Answer`, `Steer or queue`).
  Disables `Send` if `ask_user` disallows custom text. Grows upward by whole lines up to half stage height (min 5 lines) before scrolling
  with 12 px fades.
- **Queue tray**: Sits between Pulse Bar and text area (26 px rows, max 3 visible / 2 narrow, unfolding to 6 / 4). Shows sent steers (check)
  and queued follow-ups (clock, pause when held). Hover/tap reveals steer-now, edit (`Save ↵` / `esc cancel`) and delete (6 s `Undo`).
  Follow-ups send one at a time after `Done`, cancel/failure holds the queue.
- **Input shortcuts**: `↵` sends or steers (first `↵` focuses `Deny and steer` during approval, `⌥↵` queues, `⇧↵` inserts a newline, IME `↵`
  never sends). `↑` in an empty composer edits the last queued item or cycles your prior prompts on this path. `Esc` unwinds layers, stops a
  run, blurs, or double-`Esc` (< 400 ms) opens the tree.
- **Slash menu and saved drafts**: `/` opens the command menu (up to 16 rows: `/tree`, `/fork`, `/safe`, `/recovery`, `/clear`, `/new`,
  `/model`, `/plan`, `/memory`, `/rewind`, `/handoff`, `/btw`, then project commands). Draft text (<= 64 KiB, max 50 keys, 30-day TTL)
  persists in `localStorage` under `vf.draft:<session>:<branch>` and clears on sign-out.

#### 9.5.3 Side Questions (`/btw`)

`/btw question` streams a non-mutating answer into a floating card 8 px above the Deck (`float`, radius 10, height 96 px up to `min(0.4
* stage_h, stage_h - deck_h - 200)`). Its 32 px head shows `Chat` icon, spinner until first token, truncated question, `Copy`, `Keep as
  branch` (forks a named branch at the anchor boundary with `Kept as branch` toast) and `Discard` (`Esc` dismisses before stopping a run).
  Stream reserves card height + 8 px. Cards stay per-branch and do not survive reload.

#### 9.5.4 Model, Permission and Launchpad Controls

The 40 px control row (44 px coarse) holds `+` attachments, model/effort, permission, 34x4 context ruler and `Send ↵` (`Stop esc` while
running, `Steer ↵` + square stop when solo draft is non-empty, `Queue ↵` during branch summary). Narrowing drops effort, context ruler and
keycap before truncating model name. Decks <= 480 px drop permission label before shrinking model name below 48 px.

The permission menu switches `Plan`, `Ask`, `Sandbox auto` and `Full access` (with one-line descriptions and effective sandbox note, when
`sandbox_available: false`, `Sandbox auto` disables with `No sandbox on this platform`). On an empty Launchpad session, clicking the
workspace row opens a 32 px mono path editor with `/v1/fs/dirs` completion (up to 8 rows, non-selectable ancestors drill down with `/`).
When `/v1/models` is empty or unreachable, Launchpad shows a status line with a `Copy` key, dims `Send` and polls every 5 s.

#### 9.5.5 Context and Speed Popover

Clicking the context ruler opens a 300 px popover:

- **Context and Hand off**: Shows used/window (`Hard cap` on hover), `Hand off at` presets (`40%`, `60%`, `80%`) and `Hand off now`
  (disabled while running). Triggering `Hand off now`, `/handoff` or host-menu `Hand off` sends `Compact`, shows `Writing handoff` with
  spinner, and transitions to `Summary` (or `Hand off failed` with `Retry`).
- **Cached row**: 4 states: Hit (`Cached 94%` + token count), Zero (`Cached 0%`), Off (`Cached off` when probe reports cache disabled), or
  omitted before first call/unknown.
- **Speed group**: 88 px section under a hairline with `Session` (token-weighted across whole session/team) and `Last turn` columns for
  `Prefill`, `Decode` and `Tokens`. Unmeasured cells show a dash in `fg3`, never `0`. `Last turn` drops first if narrow.

### 9.6 Launchpad team mode

Empty sessions start in Team mode (`Workspace write`, placeholder `Brief the team`, team icon on `Send`) unless isolated worktree or
single-agent handoff forces single agent. The permission menu offers `Read-only`, `Workspace write`, `Full` (when host allows) and a bottom
switch row (`Single agent` / `Team`) valid only until the first message.

Team Launchpad and views omit solo-only commands (`/tree`, `/fork`, `/rewind`, `/handoff`, `/review`, `/btw`, `/plan`, `/memory`). Image
attachments dim `Send` if no recipient reads images. Long drafts grow the hero deck down first, then shift the group up until 24 px below
the Topbar before scrolling.

### 9.7 Team stream and Right Stage

The Team main canvas shows only human-facing posts, question cards, 28 px failed/stopped/retired member rows, and a single 28 px Lead live
stage line while running/waiting (no top Bento strip). At >= 712 px, entering a team docks the Right Stage on `Team` with the Lead selected
(respecting explicit close).

- **Team roster (upper tier, <= 40% height)**: Lists roster in join order (Lead first, foldable `Retired` group) in 28 px rows with status,
  name, truncated activity, live rate + 48x16 brand-blue sparkline while prefilling/decoding (dropped first when narrow) and 34 px context
  ruler (opens member `ContextPopover` with `Model` row and handoff controls for active members).
- **Member detail (lower tier, >= 60% height)**: Shows selected member header (`Stop`, `Message`, patch actions, `Retire`), token-weighted
  `Prefill`/`Decode` rows and `[Activity | Changes]` tabs. `Activity` expands work rows by default, links member names and opens read-only
  `TurnDetail` in place.
- **Changes, reverts and Details**: In `Changes`, hovering a hunk reveals its revert key and draws a 2 px `accent` range bar (40% opacity
  `Running` while a write lease is held, direct revert shows 6 s `Undo` toast, > 4 MiB opens the 3-line Ring 0 `Revert <path>?` dialog).
  Solo turns open under `Details` with telemetry, full step text, `Show all` and historical diffs. Isolated worktree narrow headers move `+A
  -D`, `Copy patch` and `Apply` to a 40 px sub-bar.

### 9.8 Copy, export and away notices

Right-click (or 500 ms touch press, `Shift+Right-click` keeps browser menu) opens a solid `float` context menu (160-280 px) for selected
text (`Copy`), reply/prompt (`Copy message`, `Rewind to here...`), code (`Copy code`), table (`Copy table`), link (`Open`/`Copy link`), tool
row (`Copy command`/`output`), image (`Open`, `Copy image` as PNG, `Save image...`), session row or team member (`Message`, `Stop`). `Copy
as Markdown` and `Export Markdown` live in the Rail row menu and `Mod+K`. `Settings > General > Notify when away` (off by default) sends
browser notifications when hidden.

### 9.9 Message search in `Mod+K`

Queries of >= 2 ASCII chars (or 1 non-ASCII char) debounce 120 ms to `GET /v1/search`. `Messages` appears after local groups (taking at
least 4 of 9 rows, or all 9 alone). Each 36 px row shows role icon, highlighted excerpt (`fg1` match on `fg2` text), session title and age,
with a 96 px 3-line preview strip below. Selecting a hit opens its session/branch, expands its folding row, scrolls to the upper quarter and
flashes a `sel` wash for 1200 ms (fading over 240 ms).

### 9.10 Review of the changes

`/review`, the `Changes` header key (`CheckCircle`) and `r` start a clean-context diff review. While running, the key (and Topbar changes
chip when closed) shows a 12 px `accent` spinner (turning into `Stop` on hover). Clean full-diff completion turns the key green, truncated
diffs stay `fg2`.

- **Findings on lines**: 6 px gutter dot (`amber_dot` issue, `fg3` suggestion, hollow when steered) and file-head count. Clicking toggles an
  inline `raised` card (2 px colored left bar, max 6 lines / 4 narrow + `+N lines`, `Steer` appends to Deck without sending, `Dismiss`
  offers 6 s `Undo`). Stale findings drop immediately when `file_hashes` changes.

## 10. Core OS sandbox denial, elevation modal and runner failure

### 10.1 Waiting card and settled rows

The kernel sends `ui_details.sandbox` (`policy_denied` or `sandbox_failure`). The client renders it without parsing stderr. See
[architecture.md](architecture.md#sandbox-denial-and-single-use-elevation-rules) for the kernel `protected`, `grant` and `fingerprint`
rules. A call that Plan mode blocked keeps its own row.

| | Waiting for you | Denied | Failed |
| --- | --- | --- | --- |
| Source | `policy_denied` with a `grant` while the run of this branch waits on it | Any other `policy_denied` | `sandbox_failure` |
| Form | Card that never folds into steps | Tool row that opens | Tool row that opens |
| Mark | `amber` shield | `red` shield, `Blocked by sandbox` | `red` cross, `Sandbox failed` |
| Actions | `Allow once…` (10.3), `Keep denied`, `Copy details` | `Copy details` | `Copy details` |

### 10.2 Denial (`PolicyDenied`)

```text
+-- amber_bg, radius 10, padding 12 ------------------+
| [shield] write was blocked by the sandbox  protected |
| ~/.cache/demo-tool/index.db                          |
|                                                      |
| [Allow once…] [Keep denied]  Copy details            |
+------------------------------------------------------+
```

- **Waiting card**: It shares the shell of the approval card. The mono path wraps and is never cut. `protected` appears in `red` only for a
  protected path, and `Allow once…` is then `Secondary` instead of `Primary`. A grant that may not be offered hides only `Allow once…`.
  Read-only views show no buttons. The composer keeps `Stop`, and a draft can steer or queue.
- **Answer**: The first answer disables both buttons until the kernel drops the `grant`. Only a rejection of that answer or a lost
  stream enables them again. The card becomes a denied row, and an open `Allow once…` modal closes, when the grant is gone or the run
  ends. `Mod+Enter` never answers it.
- **Fork**: A branch forked after the call shows a denied row. Its runs neither bring the card back nor end the wait of the first branch.
- **Out of view**: The Pulse Bar shows `Awaiting approval` with `Jump`. A hidden page shows the waiting mark in its title.
  The session row shows `Asks you`.
- **Denied row**: The open row says `The sandbox blocked this read.` or `The sandbox blocked this write.` When the kernel only infers the
  denial from command output, it says `The sandbox may have blocked this command.` Below come the path, cut in the middle, and one `fg2`
  line such as `Workspace write, network off, Seatbelt`. The output and `Copy details` follow.
- **Allowed once**: Only the kernel flag `sandbox_allowed_once` draws the `ShieldCheck` mark with the tooltip `Allowed once`.

### 10.3 Allow once modal

Follows the Ring 0 dialog contract (section 13). Three variants by most sensitive row in `grant.adds`:

| Variant | Title | Approving button | Arm delay | Extra gate |
| --- | --- | --- | --- | --- |
| Write outside roots | `Allow once?` | `Allow once` (`accent-fill`) | 500 ms | None |
| Network | `Allow network once?` | `Allow once` (`accent`) | 500 ms | Shows `Reaches any host` |
| Protected read | `Allow reading a protected path?` | `Allow read once` (`err` fill, `on-accent`) | 1500 ms | High-risk `err` callout + mandatory checkbox before `Mod+Enter` works |

Fields show `Command`, `Directory`, `Refused`, `Adds` (exact kernel `grant.adds`), `Keeps` and 16-hex `Fingerprint`. Several denials grant
all or none. State machine: `RUNNING -> BLOCKED -> DIALOG -> RERUN (Allowed once) | DENIED`.

### 10.4 Runner failure (`SandboxFailure`)

The open row says `The sandbox could not start, so the command did not run.` for `unavailable` and `policy_invalid`. For `runner_crashed` it
says `The sandbox stopped before it reported a result. The command may have run.` The output holds the reason, and `Copy details` follows it.
A failure never offers `Allow once…`, `Keep denied` or `Mod+Enter`.

## 11. Keyboard map

`Mod` is `Cmd` on macOS and `Ctrl` elsewhere. Keycaps hide when the primary pointer cannot hover. Reserved keys run before plugin bindings
(colliding plugin bindings drop with `keybinding_conflict`). On a global page, `Esc` returns to the origin session once overlays and inputs
release it.

| Key | Action | Reserved |
| --- | --- | --- |
| `Esc` | Close viewer/popover, leave turn details, drop edit/Other/`/btw`, skip question, stop run, or cancel security dialog | Yes |
| `Esc` `Esc` | Open tree at last prompt (< 400 ms, empty draft, idle, > 1 s since `Esc` stop) | No |
| `Mod+Alt+S` | Toggle Safe mode | Yes |
| `Mod+Enter` | Approve armed security dialog/approval card, implement armed Plan card, or send | Yes in dialogs |
| `Mod+Shift+Enter` | Approve focused approval card with its session rule (when eligible, focused >= 500 ms and visible, no repeat) | No |
| `Mod+C` | Copy selected canvas text or native input selection | Yes (host) |
| `Mod+,` | Open Settings | Yes (reserved) |
| `Mod+K` | Command palette | No |
| `Mod+P` | Session switcher | No |
| `Mod+N` | New session | No |
| `Mod+Shift+N` | New team (Web). On macOS desktop: `⌘⇧N` opens New Worktree Session and `⌘⌥N` opens New Agent Team | No |
| `Mod+/` | Keyboard shortcuts | No |
| `Mod+B` | Toggle Run Rail | No |
| `Mod+Alt+B` | Toggle Right Stage | No |
| `Mod+Shift+B`, `Mod+Shift+T` | Open session tree | No |
| `Mod+Up`, `Mod+Down` | Previous or next user turn (follows in open Details) | No |
| `End` | Jump to latest | No |
| `Mod+Z` | Activate visible revert/navigation/plugin Undo outside text input | No |
| `↵`, `⌥↵` | Send/steer (`↵` focuses `Deny and steer` on approval, queues on summary), queue (`⌥↵`), confirm question | No |
| `Tab` | Move between composer and pending Plan/Question card, or drill down in workspace editor | No |
| `Up`, `Down`, `1`-`4`, `Space` | Composer history/queue, Question options, Launchpad directory candidates | No |
| `←`, `→`, `C` | Image viewer prev/next, plugin stage prev/next and Wipe toggle | Yes when active |
| `Shift+Click`, 2x/3x Click | Extend selection, select word, select line in stream | No |
| `z` | Rewind prompt, roll back step files, or revert hunk/file in `Changes` | No |
| `r` | Toggle Raw on tool card, or start review in `Changes` | Yes (host) |
| `i` | Open Details for focused prompt or step | Yes (host) |
| `j`, `k`, `↵`, `e`, `c` | Turn details: next/prev step, toggle step, toggle all, copy output | No |
| `n`, `p`, `↵`, `⌫` | `Changes` findings: next/prev finding, steer finding, dismiss finding | No |

In plugin collections and pickers: `↑`/`↓` move focus (skipping headings/pending), `Enter` opens/picks, `/` focuses search,
`Space`/`Mod+Click`/`Shift+Click` manage batch selection, and `Esc` unwinds drawer, active local switch, search and selection.

| Tree key | Action |
| --- | --- |
| `↑`, `↓`, `←`, `→`, `Home`, `End` | Move row, fold/expand side line or jump fork, first row or head |
| `Tab`, `Shift+Tab` | Cycle filters |
| `Enter` / `Mod+Enter` | Navigate in place / on a new named branch |
| `Space` / `Mod+L` / `Esc` | Open turn details / edit bookmark / clear search or close |

| Team key | Action |
| --- | --- |
| `Enter`, `Esc`, `Tab`, `End` | Send/confirm, close menu or clear reply (never leaves team mode), toggle composer/question, jump latest |
| `Up`, `Down`, `1`-`4`, `Space` | Step own posts in composer, navigate/pick question options |
| `Mod+Alt+B`, `Mod+Enter` | Toggle Team drawer, apply patch and retire in retirement confirm |
| `Esc Esc`, `z`, `Mod+Z`, `Mod+Shift+B/T`, `Mod+Up/Down` | Inactive on Team canvas (`Mod+Z` still triggers Undo toast or text undo) |

Soft keyboard keeps Topbar pinned, Deck 10 px above keyboard and active stream line visible.

## 12. Surface index

Every overlay surface declared in `web/crates/vf-web/src/surfaces.rs` (`SurfaceId::ALL`, 35 items):

| Surface (`SurfaceId`) | Layer | Dismiss | Section |
| --- | --- | --- | --- |
| `SecurityDialog` | `BlockingDialog` | `Answer` | [10.3](#103-allow-once-modal), [13](#13-security-dialogs-and-workspace-plugin-trust) |
| `ApprovalDialog` | `BlockingDialog` | `Answer` | [9.3](#93-cards-in-the-stream), [13](#13-security-dialogs-and-workspace-plugin-trust) |
| `PluginConfirmation` | `BlockingDialog` | `Answer` | [6.2](#62-plugin-pages), [13](#13-security-dialogs-and-workspace-plugin-trust) |
| `Rollback` | `BlockingDialog` | `Answer` | [14](#14-controlled-file-rollback-and-conflict-dialog) |
| `IrreversibleRevertDialog` | `BlockingDialog` | `Answer` | [9.7](#97-team-stream-and-right-stage), [13](#13-security-dialogs-and-workspace-plugin-trust) |
| `ApplyDialog` | `BlockingDialog` | `Answer` | [4](#4-geometry-type-and-layout-tokens), [9.7](#97-team-stream-and-right-stage) |
| `ArchiveWorktreeDialog` | `BlockingDialog` | `Answer` | [4](#4-geometry-type-and-layout-tokens), [9.3](#93-cards-in-the-stream) |
| `RetireTeamMember` | `BlockingDialog` | `Answer` | [9.7](#97-team-stream-and-right-stage), [11](#11-keyboard-map) |
| `ArchiveTeam` | `BlockingDialog` | `Answer` | [9.7](#97-team-stream-and-right-stage) |
| `PluginPicker` | `TransientMenu` | `OtherAction` | [6.2](#62-plugin-pages), [11](#11-keyboard-map) |
| `ContextMenu` | `TransientMenu` | `OtherAction` | [9.8](#98-copy-export-and-away-notices) |
| `Viewer` | `ModalOverlay` | `OutsidePress` | [7](#7-primitive-specifications), [9.2](#92-work-stream) |
| `TreeNavigator` | `ModalOverlay` | `OtherAction` | [9.4](#94-session-tree-and-rewind) |
| `WorkspaceEditor` | `TransientMenu` | `OtherAction` | [9.5.4](#954-model-permission-and-launchpad-controls) |
| `CommandPalette` | `ModalOverlay` | `OtherAction` | [9.9](#99-message-search-in-modk) |
| `Shortcuts` | `ModalOverlay` | `OtherAction` | [11](#11-keyboard-map) |
| `GlobalRailMore` | `TransientMenu` | `OtherAction` | [7.1](#71-global-pages) |
| `PluginTabs` | `TransientMenu` | `OtherAction` | [6.2](#62-plugin-pages) |
| `Processes` | `TransientMenu` | `OtherAction` | [9.3](#93-cards-in-the-stream) |
| `CardMenu` | `TransientMenu` | `OtherAction` | [9.2](#92-work-stream), [14.2](#142-triggers) |
| `SplitMenu` | `TransientMenu` | `OtherAction` | [9.3](#93-cards-in-the-stream) |
| `TurnMenu` | `TransientMenu` | `OtherAction` | [9.2](#92-work-stream) |
| `FileActionMenu` | `TransientMenu` | `OtherAction` | [9.7](#97-team-stream-and-right-stage) |
| `SessionsMenu` | `TransientMenu` | `OtherAction` | [6.1](#61-frame) |
| `SessionsNewMenu` | `TransientMenu` | `OtherAction` | [6.1](#61-frame), [9.6](#96-launchpad-team-mode) |
| `RecipientMenu` | `TransientMenu` | `OtherAction` | [9.7](#97-team-stream-and-right-stage) |
| `WorkspaceMenu` | `TransientMenu` | `OtherAction` | [9.5.4](#954-model-permission-and-launchpad-controls) |
| `PermissionMenu` | `ComposerPopover` | `OtherAction` | [9.5.4](#954-model-permission-and-launchpad-controls), [9.6](#96-launchpad-team-mode) |
| `MentionMenu` | `ComposerPopover` | `OtherAction` | [9.5.2](#952-composer-input-and-queue-tray) |
| `SlashMenu` | `ComposerPopover` | `Own` | [9.5.2](#952-composer-input-and-queue-tray) |
| `ModelMenu` | `ComposerPopover` | `OtherAction` | [9.5.4](#954-model-permission-and-launchpad-controls) |
| `TeamModelMenu` | `TransientMenu` | `OtherAction` | [9.7](#97-team-stream-and-right-stage) |
| `TeamContextPopover` | `TransientMenu` | `OtherAction` | [9.7](#97-team-stream-and-right-stage) |
| `UsagePopover` | `ComposerPopover` | `OtherAction` | [9.5.5](#955-context-and-speed-popover) |
| `HostMenu` | `ModalOverlay` | `OutsidePress` | [8.2](#82-host-menu-and-plugin-health) |

## 13. Security dialogs and workspace plugin trust

Workspace plugin trust (13.1), sandbox allow once (10.3), file rollback (14) and the 3-line irreversible diff revert confirmation (`Revert
<path>?` / `This cannot be undone.` / `Cancel` / `Revert ⌘↵`) share one Ring 0 dialog contract:

| Rule | Spec |
| --- | --- |
| Layer & iframes | Top layer with host islands above `scrim` (host menu stays clickable). Plugin iframes hide (`display: none`) with placeholder `Paused while a security dialog is open`, holding up to 64 `MessagePort` messages (overflow sends `{"kind": "resync"}` on close). Plugin bindings and actions pause. |
| Surface & grid | `float`, radius 14, `HAIRLINE` `line2`, `SHADOW_PANEL`, <= 560 px wide, 24 px padding, fixed `Title` and footer, scrollable body. Field grid: 96 px `ink-3` labels, middle-truncated mono values with tooltip/Copy, 24 px rows. |
| Footer & arming | Safe button on left holds default focus. Approving button disables for 500 ms (1500 ms for protected read) with a `progress` 24% sweep (`Ready in 0.5 s` under reduced motion). |
| Keys, focus & queue | `Esc` and `Enter` choose the safe answer. `Enter`/`Space` on approving button never approves (shows `Press ⌘↵ to confirm` for 2 s). Only armed click or `Mod+Enter` approves (key repeat ignored). Scrim click is ignored. Focus traps and restores on close. Queued dialogs show `1 of N` with no apply-to-all button. |

### 13.1 Workspace plugin trust modal

Opens once at session load (never over an active non-empty text input or mid-run, stays in host menu `Needs trust` otherwise) when a `.vf/`
plugin declares `JS worker` (`entry`/`entries`) or `Project command` (`run`/`[[cli_tool]]`) and `(workspace, plugin_id, content_hash)` is
untrusted or changed. `Declarative` plugins (`[[rule]]`, `[[command]]`, `[[view]]` only) need no modal. Untrusted plugins stay in read-only
preview with no processes started.

```text
   +-- Trust this plugin? (or: Plugin changed. Trust the new version?) -- 1 of 2 --+
   |  repo.check   (.vf/plugins/repo-check/plugin.toml)                            |
   |  [Project command]  [tools] [hooks] [views]                                   |
   |  Fingerprint  sha256 3f9a 1c2b 7e40 d1aa                             [Copy]   |
   |  | Changed since you trusted it (changed variant only: Trusted, Now, Adds/Removes)
   |  Permissions                                                                  |
   |  [!] Runs      ./tools/check.sh --json                                  high  |
   |  [!] Rewrites  prepare_tool_args                                    elevated  |
   |  [.] Adds      repo_check                                                     |
   |  Runs inside the OS sandbox. Workspace write. Network off.                    |
   |  Trust applies to this workspace and this exact content.                      |
   |                        [ Keep read-only preview ]   [ Trust this hash  ⌘↵ ]   |
   +-------------------------------------------------------------------------------+
```

- **Badges & callout**: Type badge (`JS worker`, `Declarative`, `Global service` neutral, `Project command` `warn`), capability pills in
  kernel order, 16-hex grouped fingerprint with `[Copy]` for full 64-hex hash. Changed variant inserts a `well`/`warn`-rule callout showing
  previous hash, date, added/removed permissions (or `Same permissions. Only the content changed.`).
- **Permissions**: Sorted `high` (`err` `[!]`), `elevated` (`warn` `[!]`), plain (`ink-3` dot), max 8 rows then `Show N more`, followed by
  the real sandbox/worker-cap line.

| Manifest entry | Verb | Risk |
| --- | --- | --- |
| Command carrier, CLI tool, `driver`, raw sockets, device control, local image task | Runs / Drives / Connects to / Controls / Uses local image service | high |
| JS worker, isolated surface, `prepare_tool_args`/`pre_request`, `tool_guard`/`pre_tool`, declared network endpoints | Runs / Rewrites / Votes on / Connects to | elevated |
| Service | Runs (with lifecycle scope) | elevated (JS) / high (native) |
| Slash command, worker tool, other hooks, state, view slot, records | Adds / Hooks / Stores / Renders / Records | plain |

**Outcomes**: `Trust this hash` runs 4-stage `plugin_reload` and commits `(workspace, plugin_id, content_hash)` atomically at stage 4 (`Esc`
during `Trusting` cancels before stage 4). Failed reload leaves no trust entry and offers `Close`/`Retry`. `Keep read-only preview`, `Esc`
or `Enter` keeps preview without reopening automatically.

## 14. Controlled file rollback and conflict dialog

### 14.1 What can roll back

The kernel captures `before` and `after` images for tracked `fs_write` (`edit`, `write`) calls inside `workspace_root` (never `shell`,
`plugin`, `mcp` or `default_denied_read_paths`). A rollback range (`anchor` to `tip`) classifies each file by change (`modified` write
before, `added` delete, `deleted` recreate), status and conflict kind:

| Status | Condition | Default choice |
| --- | --- | --- |
| `clean` | `current == after` and no external edit between calls | `Restore before` |
| `conflict` | External change (`edited_after`, `edited_between`, `recreated`, `removed`) | `Keep current` |
| `already_restored` | `current == before` | None (folded as `N already match`) |
| `no_saved_copy` | Missing before image | `Keep current` (locked) |

Conflict labels: `Changed after step K`, `Changed between steps A and B`, `Created again after step K`, `Deleted after step K`.

### 14.2 Triggers

Roll back opens a read-only preflight from a built-in edit/write card header, a turn file summary, `z` on a focused step, `Restore files` in
the session tree or the command palette. While any run in an overlapping `workspace_root` is `running` or `parked`, triggers disable with
`Stop the run first. A running tool can write the same files.` Ranges without `fs_write` calls hide the action.

### 14.3 Rollback dialog

Follows section 13 (500 ms arm, `Mod+Enter`, no scrim close). Opens at 560 px when there are no conflicts, or as the compare drawer (14.4)
when any conflict exists.

```text
   +-- Roll back files? -------------------------------------------------------+
   |  Restore 4 files to how they were before step 3.                          |
   |  Range / Restore / Conflicts field grid                                   |
   |  [x] M  src/net.rs                          +12 -40   Restore before      |
   |  > 2 already match   |   (!) 1 file changed by commands is not restored.  |
   |  What happens (conditional sentences, 14.6)                               |
   |                                     [ Cancel ]   [ Roll back 4 files  ⌘↵ ]|
   +---------------------------------------------------------------------------+
```

Rows are 28 px with checkbox, `M`/`A`/`D` letter, middle-truncated mono path, diff stat and action word (clicking a row expands an inline
unified diff up to 240 px, virtualizes above 200 rows). `Roll back N files` disables as `Nothing to roll back` when `N = 0`.

### 14.4 Compare drawer (with conflicts)

Width `min(1040, viewport - 32)`, height `viewport - 56 - 64`, fixed header and footer. Below 900 px the file list and compare pane stack
with a `Back` button.

- **Left list (280 px)**: `CONFLICTS` (`warn` triangle + `Keep`/`Restore`), `READY` (checkboxes), folded `already match` and `No saved
  copy`.
- **Right compare pane**: Path + conflict label, three clickable version chips (`Before step K`, `After step M`, `Now on disk` with size and
  8-hex hash), three unified diff tabs (`If restored` default, `Since the agent`, `Agent's change`, text diff up to 2 MB and 20,000 lines,
  else sizes and hashes only), and radio choices (`Keep current` / `Restore before`). Changing a choice does not re-arm the 500 ms timer.
  Footer left shows summary + expandable `Details`.

### 14.5 Choices per file

| Choice | Wire value | Effect on disk | Undoable |
| --- | --- | --- | --- |
| Keep current | `keep_current` | None | No |
| Restore before | `restore_before` | Restores/deletes/recreates after saving current bytes as a blob | Yes (`Undo rollback`) |

### 14.6 Record card and "What happens"

The disk apply protocol, lock ordering, atomic renames and HTTP/command wire contract live in
[architecture.md](architecture.md#controlled-file-rollback).

The `file_rollback` node renders as a host card in the transcript: capsule `Files rolled back` (`ok`) or `Partly rolled back` (`warn`),
per-file outcomes (`restored`, `deleted`, `recreated`, `kept`, `stale`, `failed`, `unknown after a crash`), `Undo rollback` (opens reverse
preflight) and `Save replaced version as` (downloads `saved_blob_hash` and `preserved` blobs). Covered step cards gain a muted `Files rolled
back` badge. Completion shows a 6 s toast (`Undo` on full success, `View` on partial).

| Condition | "What happens" sentence |
| --- | --- |
| Always | `Writes N files. Saves each file it overwrites first.` |
| Any `keep_current` | `Keeps N files as they are now.` |
| Always | `The conversation stays. The K steps are marked Files rolled back.` |
| Always | `Every branch shares this folder and sees these files.` |
| Any untracked call | `The shell command above is not undone.` / `These N calls are not undone.` |
| Any `added` restored | `N files created in these steps are deleted.` |
| Always | `The agent is told about this rollback in its next turn.` |

### 14.7 States and keys

Lifecycle: `IDLE -> PREFLIGHT (chip after 300 ms) -> DIALOG -> APPLYING (non-cancellable) -> DONE | PARTIAL`. Refused apply (`plan_expired`,
`plan_mismatch`, `run_active`, `rollback_active`) keeps the dialog open with `Check again`. Preflight `blocked` distinguishes `run_active`
(read-only blocker list with session, branch, run ID and epoch), `background_job_running` (separate counts for this session's `running_jobs`
with `Stop them` vs `other_session_running_jobs`) and `no_tracked_files` (show a toast or continue tree navigation without restoring files).

| Key | Context | Action |
| --- | --- | --- |
| `z` | Focused tool card or tree node | Open rollback to before this step |
| `Up`, `Down`, `Space` | Drawer file list / Ready row | Move between files / toggle restore |
| `1`, `2`, `Left`, `Right` | Conflict file / Diff tabs | `Keep current` or `Restore before` / switch tab |
| `Mod+Enter` | Armed dialog | Roll back (click does the same, `Enter`/`Space` on approving button never approves) |
| `Enter` / `Esc` | Row/tab/radio vs elsewhere | Acts on control without cancelling, elsewhere cancels (section 13) |
