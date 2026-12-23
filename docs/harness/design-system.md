# VF Harness design system

This document specifies the visual language, the design tokens, the component geometry and the screens of the VF Harness Web client (`web/crates/vf-web` on `web/crates/vf-gpui`). It is the contract between design and code. `theme-tokens.json` is the machine readable source for every value below. `ThemeTokenStore` embeds it, and the zero Wasm `/recovery` page uses the generated `recovery-theme.css`.

Specify the visual design and interactions for each new screen, view, dialog or bar here before implementation. Link the relevant section in the change description.

## 1. Principles

1. **Density with calm.** The timeline shows many turns and tool calls at once. Chrome stays quiet so content and state carry the signal. The brand color appears on focus, selection, the active branch and primary actions only.
2. **State is never color alone.** Every status has an icon, a word and a color. Tool card status capsules and the `[Raw]` toggle are drawn by the host and no plugin can restyle or hide them.
3. **Tree first.** Revert and fork move pointers. The interface says what moved, shows that nothing reran, and never starts work on its own.
4. **Keyboard first.** Every action in this document has a shortcut or a command palette entry. Reserved keys (interrupt, Safe Mode, approval) cannot be rebound by plugins.
5. **Fail small.** A broken slot falls back to its default view with a folded warning strip. The host islands, their menu and `/recovery` stay reachable in every state.

Interaction density, foldable tool cards and branch navigation take cues from existing terminal coding agents. Branch semantics, receipt adoption, sandbox escalation and slot isolation follow the VF Harness model and are specified here from first principles.

## 2. Palette

The palette is neutral. Brand blue marks the primary action, running activity, progress, focus and active values. Amber means a person must act, red means something failed and green means an explicit pass. Row selection and hover use neutral grays. Surfaces, the topbar, the rail and the run dock are solid. Menus and panels also use solid plates. No font ships in the binary: the stacks in section 4 use the system faces, so pixel baselines hold only on macOS.

| Color | Used only for |
|---|---|
| Accent blue | Primary CTA, keyboard focus and drag target rings, running activity, progress, active values/pills, prose links (`pal.link`), and text selection wash (`pal.selection_wash`) |
| Amber | Waiting on a person: approval cards, the waiting dot, the high risk permission chip |
| Red | Failure and removed lines |
| Green | An explicit pass, added lines and a resident model |
| Reversed (`ink` fill, `paper` label) | Strong interrupt and destructive actions: `Stop`, and discard, irreversible or interrupting confirm actions |
| Neutral | Selection, prompt blocks, tags and everything else |

## 3. Color tokens

### 3.1 Semantic tokens

The theme schema in `theme-tokens.json` defines 25 color tokens and 11 geometry tokens. The host palette defines the workbench float colors and recess overlays below.

| Token | Light | Dark | Role |
|---|---|---|---|
| `canvas` | `#F3F3F1` | `#0E0F11` | Run rail and the window behind the stage |
| `paper` | `#FFFFFF` | `#151618` | The stage, the reading column and the topbar |
| `card` | `#FFFFFF` | `#151618` | Change, command and member cards in the work stream |
| `card-raised` | `#FFFFFF` | `#232528` | The run dock and raised cards in the work stream |
| `well` | 2 percent black | 16 percent black | Recess for code, diffs and output over their parent surface |
| `control_well` | 5 percent black | 16 percent black | Recess for segmented controls and switches |
| `page_segmented_well` | 5 percent black | 65 percent black | Recess for a segmented control on a plugin page |
| `float` | `#FCFCFB` | `#2E3034` | Solid menus, panels, dialogs and tooltips |
| `float_2` | `#FCFCFB` | `#3A3C40` | A menu or tooltip drawn over another float |
| `bubble` | `#F4F4F2` | `#1D1E21` | Prompt blocks and the pinned prompt row |
| `pause_card` | `#EBEBE8` | `#27292D` | Ask and Plan cards, including Team questions |
| `code_bg` | Black at 15/255 alpha | White at 18/255 alpha | Inline code over its host surface |
| `card_well` | `#F4F4F2` | `#1F2124` | Sidebar cards, Team roster cards, the Launchpad model bar and idle starter chips |
| `ink` | `#1B1B1A` | `#ECECEA` | Primary text, the strong reversed button fill |
| `ink-2` | `#5F5F5B` | `#A3A4A0` | Secondary text |
| `ink-3` | `#9A9A94` | `#6E6F6C` | Faint meta: receipts, shortcut hints, placeholders, skipped state |
| `accent` | `#2463EB` | `#6B9DFF` | Focus rings, drag target rings and core UI toggle primitives |
| `accent-ink` | `#1D4ED8` | `#8FB4FF` | High-contrast blue text on soft blue capsules and on nested floats (`float_2`) |
| `link` | `#2463EB` | `#6B9DFF` | Prose links and inline text recovery actions |
| `accent-fill` | `#2463EB` | `#3468DA` | The one primary button (`Send`, `Allow once`, `Rewind…`, `Switch`) |
| `on-accent` | `#FFFFFF` | `#FFFFFF` | Labels on `accent-fill` |
| `active` | `#2463EB` | `#6B9DFF` | Current branch/position, active modes, selected media borders and match highlights |
| `accent_soft` | `#2463EB` at 10% alpha | `#6B9DFF` at 16% alpha | Active capsules, selected presets and location flashes |
| `progress` | `#2463EB` | `#6B9DFF` | Measured progress, active phase, hand off ruler and cursors |
| `activity` | `#2463EB` | `#6B9DFF` | Spinners, loading, sparklines, active spine and running jobs |
| `marker` | `#2463EB` | `#6B9DFF` | Modified fields, diff hover ranges and mention location flashes |
| `selection_wash` | `#2463EB` at 56/255 alpha | `#6B9DFF` at 56/255 alpha | Text drag selection |
| `ok` | `#1A7F37` | `#57AB5A` | Explicit pass, model resident |
| `warn` | `#B45309` | `#E3B341` | Waiting on a person: approval cards, high risk permission chip |
| `warn-dot` | `#D97706` | `#E3B341` | The waiting dot in the rail and on the spine |
| `err` | `#C62828` | `#F47067` | Failure |
| `deny` | `#C62828` | `#F47067` | A guard or the OS sandbox refused the call |
| `diff-add` | `#E8F2EB` | `#202E23` | Added line background |
| `diff-add-ink` | `#197C36` | `#57AB5A` | Added line signs and counts |
| `diff-del` | `#FAEEEE` | `#342323` | Removed line background |
| `diff-del-ink` | `#C62828` | `#F47067` | Removed line signs and counts |
| Float plate | `#FCFCFB` | `#2E3034` | Opaque DOM plate under menus, panels and toasts |
| Plate edge | `HAIRLINE` in `line2` | `HAIRLINE` in `line2` with a white highlight at 22% along the top of DOM plates | One device pixel at 1× and 2× |
| `sep` | `#00000014` | `#FFFFFF14` | Hairlines |
| `sep-strong` | `#00000024` | `#FFFFFF24` | Field borders, button outlines and stronger dividers |
| `hover` | `#0000000A` | `#FFFFFF0D` | Hover layer on rows and buttons |
| `selected` | `#00000011` | `#FFFFFF16` | Selected rows and chips |

Of the theme overrides, only separator, `hover` and `selected` accept alpha (the last two hex digits). The diff backgrounds are the status color at 10 and 8 percent (light) or 16 and 14 percent (dark) over `paper`, stored opaque. The workbench composites internal overlays such as `code_bg` over their host surface.

Host materials sit outside the token set and never take overrides. `scrim` dims the stage under the command palette and dialogs (`#00000012` light, `#00000052` dark).

An override that names a token outside this set is reported as `unknown_token`.

### 3.2 Run status semantics

| State | Token | Icon | Used for | Never used for |
|---|---|---|---|---|
| Success | `ok` | check | Tool done, exit code 0, test pass, receipt adopted | Anything a plugin claims without a host receipt |
| Running | `activity` | spinner | Run streaming, tool executing, upload in flight | Idle states |
| Waiting | `warn` | dot | Awaiting approval, interrupted, unknown after a crash, degraded plugin | Errors |
| Denial | `deny` | shield | A guard or the OS sandbox refused the call. The refusal is reviewable and may allow a one time escalation | Sandbox runner failure |
| Error | `err` | cross | Tool failed, non zero exit, sandbox runner failure, breaker open | Policy refusals |
| Skipped | `ink-3` | dashed circle | Call recorded as skipped because the user branched before it ran | Calls that are still pending |

Denial and error share the red. They stay apart by icon and word: denial means the system worked and said no, error means something broke.

### 3.3 Plugin item status

An available item has no status mark. Busy uses the brand-blue activity spinner, attention uses an amber dot and failure uses a red cross. Inactive uses a hollow grey dot and dims the row text.

### 3.4 Syntax palette

Syntax colors are fixed per theme and are not part of the semantic token set. There are eight roles. Every role reaches 4.5 against `card`, `diff-add` and `diff-del`.

| Role | Light | Dark |
|---|---|---|
| keyword | `#7A3FC4` | `#C297FF` |
| function | `#1F5FBF` | `#8AB4FF` |
| number | `#A25B00` | `#E3B341` |
| type | `#0F766E` | `#5EC4B6` |
| string | `#197C36` | `#57AB5A` |
| comment | `#6C6C67` | `#92938F` |
| operator | `#5F5F5B` | `#A3A4A0` |
| plain | `#1B1B1A` | `#ECECEA` |

### 3.5 Contrast verification

`theme-tokens.json` holds 136 checks (68 per theme). All pass. Text pairs need 4.5. A primary button label needs 4.0. Focus rings need 3.0, with a stricter 4.5 clamp on paper and cards. Faint meta text and the waiting dot on the rail need 2.5. Section 5 describes the override clamp.

| Foreground | Backgrounds | Min |
|---|---|---|
| `ink` | `canvas`, `paper`, `card`, `card-raised`, `bubble`, `diff-add`, `diff-del` | 4.5 |
| `ink-2` | `canvas`, `paper`, `card`, `card-raised`, `bubble` | 4.5 |
| `ink-3` | `canvas`, `paper`, `card`, `card-raised`, `bubble` | 2.5 |
| `accent-ink` | `paper`, `card`, `card-raised`, `bubble` | 4.5 |
| `accent` | `paper`, `card`, `card-raised` | 4.5 |
| `accent` | `canvas`, `bubble` | 3.0 |
| `on-accent` | `accent-fill` | 4.0 |
| `ok` | `paper`, `card`, `card-raised` | 4.5 |
| `warn` | `paper`, `card`, `card-raised` | 4.5 |
| `warn-dot` | `paper`, `card-raised` | 3.0 |
| `warn-dot` | `canvas` | 2.5 |
| `err` | `paper`, `card`, `card-raised` | 4.5 |
| `deny` | `paper`, `card`, `card-raised` | 4.5 |
| `diff-add-ink` | `diff-add` | 4.5 |
| `diff-del-ink` | `diff-del` | 4.5 |

`ink-3` is faint by design and is below 4.5 everywhere: use it only for text a reader can skip. Status text belongs on `paper`, `card` or `card-raised`.

## 4. Geometry, type and layout tokens

| Token | Default | Min | Max | Note |
|---|---|---|---|---|
| `radius-overlay` | 14 px | 12 | 18 | The run dock and the command palette. |
| `radius-card` | 10 px | 8 | 12 | Prompt blocks, cards, member cards, error and approval cards. |
| `radius-block` | 6 px | 4 | 8 | Buttons, chips, step rows, tags and list rows. Controls in the run dock are concentric with it. |
| `space-unit` | 4 px | 3 | 6 | All paddings and gaps are multiples of this unit. |
| `font-sans` | `system-ui, -apple-system, "SF Pro Text", "Segoe UI", Roboto, sans-serif` |  |  | At most 8 families. The host always appends system-ui, sans-serif. |
| `font-mono` | `ui-monospace, "SF Mono", SFMono-Regular, Menlo, Consolas, monospace` |  |  | At most 8 families. The host always appends ui-monospace, monospace. |
| `text-base` | 13 px | 12 | 16 | Interface text size. Every type_scale step scales by text-base / 13. |
| `host-island-height` | 40 px | 40 | 40 | Locked. The Ring 0 topbar and the static bar of the boot page and Recovery are never resized by an override. |
| `sidebar-left-width` | 232 px | 200 | 420 | Default width of the run rail. User drag is clamped to the same range. |
| `sidebar-right-width` | 420 px | 420 | 560 | Default width of the right stage. User drag is clamped to the same range. |
| `panel-bottom-height` | 220 px | 120 | 60 percent of (viewport height - 56) | Max is 60 percent of the viewport height below the topbar. |

`panel-bottom-height` is clamped to 60 percent of the viewport height below the topbar (`0.6 * (viewport_height - 56)`).

On macOS, Chrome skips `ui-monospace` and `SF Mono` and falls back to `Menlo` (0.602x advance), while the native desktop shell resolves `SF Mono` (0.618x advance), so code right-edge fades and inline code wraps differ slightly in width between them.

The radius ranges do not overlap, so an override keeps the ladder in order: 6 for buttons, chips, step rows and list rows, 8 for buttons inside the run dock and palette rows (14 minus 6, `GeometryTokens::concentric`), 10 for prompt blocks and cards, 14 for the run dock and the command palette. Status badges and switches are capsules (radius is half the height).

Canvas structural lines and outlines use `HAIRLINE` (0.5 logical px). The renderer rounds the width to whole device pixels with a minimum of one and centers axis-aligned odd widths on half-device-pixel coordinates. Focus rings, status rings and tree guides keep their own widths.

The workbench uses these fixed text roles in logical pixels.

| Role | Size / line | Use |
|---|---|---|
| `Meta` | 11 / 16 | Group labels, receipts and keycaps |
| `Mono` | 12 / 20 | Paths, commands, code and numbers that change in place or align by digit, at every width |
| `Ui` | 13 / 18 | Interface labels and controls |
| `Prompt` | 14.5 / 22 | Prompts and the input |
| `Prose` | 15 / 24 | Transcript prose and Markdown headings from level 3 |
| `Title` | 16 / 24 | Card and dialog titles and level 2 Markdown headings |
| `Heading` | 18 / 26 | Level 1 Markdown headings |
| `WorkspaceTitle` | 20 / 28 | Workspace name on the empty screen |

Monospace is for machine values (paths, commands, hashes, seeds, model IDs, tool arguments, code and key names) and for numbers that change in place or align by digit (timers, speeds, fractions, percentages and diff counts). Words, static counts and relative times use the sans roles.

Theme type scale at the default `text-base` of 13 px. Every step scales by `text-base / 13`, and line heights round to whole pixels. The topbar keeps a fixed 13 px base. Numbers that change while a run streams always use the monospaced stack.

| Step | Size / line | Use |
|---|---|---|
| `xs` | 11 / 16 | Group labels, meta, receipts, shortcut keys |
| `sm` | 12 / 16 | Rail rows and tool card details |
| `base` | 13 / 18 | Interface labels, buttons |
| `body` | 14.5 / 22 | Prompt blocks and the input |
| `lg` | 15 / 24 | Transcript prose |
| `xl` | 20 / 28 | Empty state workspace name |
| `code` | 12 / 20, monospaced | Code, paths, commands, numbers |

The web client can set a font scale from 1.0 to 1.5. It multiplies `text-base` after resolving theme tokens, so layout, wrapping and hit regions follow that scale.

The browser language guides system font fallback for Han glyphs on both the drawing and measuring canvases. Mixed Chinese and English text may wrap between Han characters. Keep ASCII words and model names such as `Qwen3.8` whole when they fit. Keep `，。、；：？！）」』》】”’…—` with the preceding text and `（「『《【“‘` with the following text at soft breaks.

The workbench uses weight 400 for body text and weight 500 for titles, names, the current item, prompt blocks and live readings. Markdown uses 600 for bold text, headings and table headers. The empty state workspace name also uses 600.

A metadata row places short text items 12 px apart. A tooltip or other single text string uses two spaces between items.

Spacing in units of `space-unit` (u): 0.5u, 1u, 1.5u, 2u, 3u, 4u, 6u, 8u (2, 4, 6, 8, 12, 16, 24, 32 px at default).

The stream keeps one vertical rhythm. Turns sit 24 px apart. Body text, a card or an image starts 12 px below a prompt block. A step row starts 6 px below it, since the row carries 6 px of its own. A card keeps 12 px above and below it, and other neighbors keep 8 px, or 0 px between two rows. The Team stage uses the same values: 24 px above a user message, 12 px above a post from another author, a Lead block or a run event, and 8 px above a post that continues the same author. Right drawer content starts 16 px below the nearest visible edge above it, cards in a list sit 12 px apart, and a list scrolled to its end leaves 16 px below the last item.

A modal dialog takes one of two tiers by its body. A confirm dialog holds a title, a few sentences or a short list and its buttons. Confirm dialogs are up to 420 px wide, or 560 px when the body lists paths or the footer holds three buttons, keeping 16 px margin from each viewport edge. The rightmost button is the confirm action, using the primary fill when applying changes to the workspace and the reversed fill otherwise. The text sits 20 px in from the sides and 16 px from the top and bottom, with 6 px from the title to the body, 4 px between body lines and 16 px from the body to the buttons. Its 28 px buttons end on the right edge of the text, 8 px apart, and wrap into rows 8 px apart with the confirm action alone on the bottom row. On a coarse pointer each button takes a 44 px target and wrapped rows keep 8 px between their targets. A review dialog holds structured blocks, tables or a body that scrolls and uses the frame in section 13, sharing the same coarse pointer targets and wrapped row gap for its footer buttons.

Hover and press come in four classes. Icon keys, chips, menu rows, list rows and outlined buttons fill with `hover`, then `selected` on press. The primary button (`accent-fill`) keeps its white label at 4.5 or more in every state. In the light theme it darkens with 20/255 black on hover and 41/255 black on press. In the dark theme it takes 13/255 white on hover and 26/255 black on press. Other solid buttons take 10 percent white on hover and 10 percent black on press. Controls that draw their own hover fill with `selected` on press. All three follow the control's own radius and draw no outline. Regions such as scrims, scroll areas and whole cards show nothing. A pointer hit with no style of its own gets the first class at a 6 px radius.

Motion uses critically damped springs that can reverse from their current position and velocity. Hover takes 120 ms and press takes 80 ms. Menus, popovers, dialogs and toasts fade in with `OVERLAY` and out with `OVERLAY_EXIT`. They move up to 8 px or scale from 0.98. Tooltips only fade in and move immediately between nearby targets. A closing surface releases input in its first frame. Narrow drawers slide with `PANEL_UNIT`. The status bar uses `OVERLAY` to expand and `OVERLAY_EXIT` to retract. The first message moves the run dock from the center to the bottom with `PANEL_PX`. The Launchpad content fades out as the first prompt fades in. A touch drag scrolls with the finger and ends in a `FLING` that stops at the edge without a bounce. The first load, a session or branch switch, history backfill, reconnect, returning to the tab, and a viewport or theme change place their results immediately. `prefers-reduced-motion` places every result immediately. The running spinner rotates once per second and stops under reduced motion.

The run dock floats on a soft shadow and a 150 px fade above it. Raised controls use `SHADOW_XS` (1 px offset and 3 px blur). Menus, popovers and toasts use `SHADOW_MENU` (2 px and 8 px). Panels and dialogs use `SHADOW_PANEL` (6 px and 20 px). The light floating shadow uses black at 28 of 255 alpha. In dark mode the surface ladder goes from canvas to paper, prompt blocks, raised cards, floats and nested floats. An opaque fade stop uses the parent surface blended with `well`.

Menus share 30 px rows on desktop and 44 px rows for touch. The approval menu opens above its button when the space below ends at the Deck or viewport edge. The session rail uses an 8 px neutral spinner while a session runs. Its static status marks are 6 px. An amber dot marks a request for attention and a red cross marks failure. Background processes use a terminal icon and their count to the left of the right-aligned session age. An unread session keeps its filled text color dot. Chips for branches and labels use a 22 px face with a 6 px radius. Text fields and the Deck keep the native input for editing and share one focus frame: a 1 px `accent` line on the field and a 2 px halo of `accent` at 22 percent that starts where the line ends, centered 1.5 px outside the field with the field's radius plus 1.5. An invalid text field draws the same frame in `err`. Thumbnails reserve space from the image aspect and open the viewer from the same bounds.

Touch targets expand around their center to at least 44 by 44 CSS px. An expanded target stops at a covering surface or where a neighboring control is closer. Closely stacked rows can therefore offer less than 44 px of effective height. The `pg8_coarse_pointer_targets` gate samples the live hit resolver at 390×844, 640×844 and 1024×768 CSS px and requires zero undersized visible targets in each scene and viewport. It allows two named exceptions. Run Rail workspace and Team group headers are 34 px tall and at least 200 px wide. Unified diff code rows use 20 px spacing and have targets at least 19 px tall and 160 px wide. The gate also checks that touch cannot reach targets behind a covering surface. The host reports the primary pointer before the first touch, so stacked menu rows have room as soon as they open.

## 5. Theme override safety clamp

User themes override tokens through `ThemeTokenStore`. The host validates every override in one pass before it reaches a frame. Overrides never fail silently and never produce an unreadable screen.

`host-island-height` is locked for every origin. `ok`, `warn`, `warn-dot`, `err` and `deny` are locked for project and session origins. A user global theme may move them within 20 degrees of hue and must pass every contrast constraint. An alpha below 1 on a token other than a separator, `hover` or `selected` is rejected with `invalid_color`.

**Color rules.**

1. Accept `#RRGGBB` or `oklch(L C H)`. Anything else is rejected with `invalid_color`.
2. Only separator, `hover` and `selected` tokens accept alpha, as stated above.
3. Colors outside sRGB map into sRGB by lowering OKLCH chroma at fixed lightness and hue.
4. Each token carries its constraint list in `theme-tokens.json` (`override_clamp.color.constraints`) with the minimums of section 3.5.
5. If a pair fails, the host moves the OKLCH lightness of the foreground away from its background in steps of 0.005 until the ratio reaches the minimum plus 0.05. Hue stays fixed. If only the background came from the override, the host moves the background instead.
6. The applied value is used and a diagnostic is emitted:

```json
{"code": "contrast_clamped", "token": "ink-2", "theme": "dark",
 "requested": "#4A4B48", "applied": "#7F807C", "pair": "ink-2 on card",
 "ratio_before": 2.1, "ratio_after": 4.55, "plugin_id": "example.theme"}
```

The search always ends: black or white reaches at least 4.58 against any opaque background, above both thresholds.

**Geometry rules.** Values outside the range in section 4 clamp to the nearest bound and emit `geometry_clamped`. Non numeric values are rejected. Nothing can collapse a column to 0 px or move plugin content above the 56 px line below the host islands.

## 6. Shell layout and slots

### 6.1 Frame

The workbench is one column of work with its controls around it. Every part below is drawn on the canvas, except the composer text area, the palette query and the rename field, which are DOM inputs that the canvas positions every frame.

```text
+-- Run Rail 232 px --+-- Topbar 40 px (44 px coarse) --------------------------------+-- Right Stage --+
| workspace           |  workspace / session   [branch v]  [+A -D]      [⌘K]  [i] [=] | Details | Changes |
| sessions by group   +-----------------------------------------------------------------+ Changes | Team  |
| [...] row menu      |                                                                 |                 |
|                     |   Work Stream: prompts, work rows, replies, cards               | drawer 360 to   |
|                     |                                                  toast [Undo] × | max, resizable  |
|                     |   +-- Command Deck ------------------------------------------+  |                 |
|                     |   | Pulse Bar (while a run works)                            |  |                 |
|                     |   | tray: queue rows, then attachments                       |  |                 |
|                     |   | composer text area                                       |  |                 |
|                     |   | [+] model  permission  context ruler     hints [Stop esc]|  |                 |
|                     |   +----------------------------------------------------------+  |                 |
+---------------------+-----------------------------------------------------------------+-----------------+
```

| Part | Spec |
|---|---|
| Run Rail | 232 px on the left. Worktrees share their source workspace group. Workspace headings use the last directory name, with the parent directory added when names repeat. Hover shows the full path with `~` for home. Workspaces keep their order by displayed name when the selection changes. The `Active` group stays open above them. Click a workspace heading to fold its rows. The browser remembers the choice. A folded group with unread sessions shows an unread dot beside its chevron. Row status follows this order: `Asks you`, running, failed, unread, background processes, then age alone. The unread status is a filled dot next to the age. The row `···` menu holds `Rename`, `Copy as Markdown`, `Export Markdown` and `Archive`. When there are archived sessions, the last group is `Archived`. It starts folded on each load and reads its rows on expansion. Archived rows offer `Unarchive`, `Copy as Markdown` and `Export Markdown`. A rail the user opens docks when the viewport leaves at least 352 px for the stage (584 px alone). The rail opens by default only when the Command Deck beside it stays wider than 480 px, so the deck keeps its permission label. That starts at 733 px. When a docked Right Stage leaves less than 352 px for both panes, the rail yields without changing the user preference and toggles as an overlay drawer over a scrim. Below 584 px it always opens as an overlay drawer over a scrim. |
| Topbar | 40 px, 44 px with a coarse pointer. Breadcrumb of workspace and session, the branch chip that opens the session tree, the `+A −D` chip that opens Changes, the `⌘K` chip, the drawer button and the host menu button. An archived session shows a 12 px `Box` before its title with the tooltip `Archived`. The bar measures its own width. When the title would get less than 120 px, it drops the `⌘K` keycap, the worktree label, the branch name, the `+A −D` counts and the workspace name in that order. With no room left it turns compact: the `Full access` / `Safe mode` danger pill keeps its icon with a tooltip, and the changes and branch chips can drop their counts. A phone bar is compact. |
| Work Stream | One axis, centered in the stage, the width of the Command Deck. It scrolls under the deck, which keeps a 150 px fade above it. Section 9.3. |
| Command Deck | Floats 16 px above the stage bottom (10 px narrow), radius 14. From the top: the Pulse Bar while a run works, the tray, the composer text area and a 40 px control row (44 px with a coarse pointer). The tray and the Pulse Bar grow the deck upward, so the text area never moves. Section 9.6. |
| Right Stage | A drawer under the Topbar with the `Details`, `Changes` and `Team` tabs. At 712 px and wider (minimum 360 px drawer plus 352 px stage), the panel docks, the stage changes width in one frame and the panel fades in. Below 712 px the panel slides over a scrim as an overlay drawer. Section 9.8. |
| Toasts | Align the right edge with the bottom Deck and leave 8 px above the Deck or its `/btw` card. The transcript keeps 48 px of space above that anchor whether a toast is present or absent. Pages without a bottom Deck and overlay drawers place the toast 16 px above the bottom edge. An open plugin page footer leaves a 12 px gap below the toast. Actions such as `Undo`, `Retry` and `Open` have face widths measured from their labels. An actionable toast takes the slot over a plain one and stays for its own time. The archive toast shows `Archived` with `Undo` for 6 s. |
| Hidden page | While the page is hidden, a run that waits for the reader or ends marks the tab: the title gets a `● ` or `✓ ` prefix and the site icon a 6 px amber or green dot in its lower right. Coming back to the page clears both. Section 9.9. |

The left and right panels resize the stage in one frame on wide viewports. Narrow drawers use `PANEL_UNIT` to drive the fraction of the panel on screen and the scrim opacity. See the motion rules in section 4. A settled transition stops requesting frames. `PathSnapshot.stage_layout` remains on the wire for compatibility.

Below 480 px, the rail toggle, Details and host menu each take 44 px. The Safe mode or Full access badge and the process count each take 44 px when present. The title gets at least 40% of the row at 390 px and yields space to these controls on smaller screens. The changed file count can use the slot when both controls are absent and the title has room. Open Changes from the right drawer, find the branch in the prompt's action menu and open search beside New session in the rail drawer. While a blocking dialog is open on a phone, the drawer close button yields to the host menu button.

With a coarse pointer, stacked stream, question card option, plugin page, rail, Deck, rollback, host menu and Launchpad controls use at least 44 px of row height. Right Stage header tabs and controls also expand to at least 44 px tall targets. Each touch rail row keeps its `···` button visible. The sidebar, search, details, and host menu keys have at least 44 by 44 px targets. The Changes and branch chips also get 44 px tall targets. Tree filter segments, branch rows and footer controls, command palette results and close, and Changes file headers and Copy patch all have targets at least 44 by 44 px. The file actions and the controls revealed by tapping a diff line meet the same minimum. Each cell of the prompt branch switcher is at least 44 by 44 px. Prompts place the switcher in a 44 px footer below the text on phones or when the inline controls leave too little room.

### 6.2 Plugin pages

The Right Stage groups extra top level plugin pages in an overflow menu. The header shows
up to two plugin tabs. The active page takes the second slot when it is outside the first
two. Tab tooltips name the plugin. The header shortens titles to 64 px, reduces the number
of visible plugin tabs and then moves them all into the menu as space runs out.

Maximizing a plugin page fills the stage between the top bar and the Command Deck, keeping
the Pulse Bar visible. It takes effect in one frame. Escape restores the split view and
then closes it. Pages with tiles fill the available width and their form controls use at most
680 px. Other pages use a centered column up to 680 px. On narrow screens Compose closes
the drawer before focusing the draft. Read-only `text` blocks wrap to the column width
with prose line spacing. A choice menu may cover its trigger when neither side can fit an option.

The 28 px service notice shows startup, lost updates, restarts or isolation. During isolation
the notice offers Reset. Offline and unavailable services disable tool controls. Live patches
wait during manual editing, slider drags and single-select menus. Debounced fields and open
multi-select menus can show the results of accepted changes. Clicking another control first
commits the active editor. If a run depends on a saved edit, it waits for fresh view data.
Keyed rows retain their scroll position when updates apply. Receipt lists load older results within 120 px of the bottom. Record lists
show `Showing the latest 64` when they reach the display limit.

A confirmed action opens a centered dialog with the action and its target as the title.
For controls without a button label, the title starts with `Change` and the action is `Confirm`.
The dialog includes the plugin name and the host reason. Cancel has initial focus and Escape
also dismisses the dialog. The reversed button and `Mod+Enter` submit the original arguments.

Plugins declare pages in the `page` slot. A workbench splits into a sidebar with its own scroll
region and the results beside it when the page itself is at least 660 px wide. The sidebar takes
420 px when at least 420 px remain for the results, or 360 px while at least 300 px remain for the
results. A narrower page puts the sidebar above the results in the same scroll region, whatever the
window width. A 56 px footer stays in view under the sidebar in
the two-column layout and spans the page in the single-column layout. A choice among its controls
makes it two rows, 84 px tall or 96 px with touch input, with the copy above the controls. It shows the summary,
optional detail and actions. Detail segments are 12 px apart. A run in progress adds its status
to the summary when the page has no active task data. Stop stays available while the run can be canceled.
The sidebar leaves 8 px between sections. The boundary at the fixed footer uses a hairline. Workbench cards fill `card_well` before drawing their controls, which use their own well. Notices use a soft fill and a status icon.
Tile lists use an explicit aspect for cover. Without an explicit aspect they fit the full image
when its aspect is outside 2:3 to 3:2.

A stage layout keeps a resizable right inspector from 760 px and stacks it beneath the canvas below that width.
In the stacked form each stage is at most 160 px high and the canvas grows to hold its captions and filmstrip.
A three pane layout moves navigation to one horizontally scrollable row below 1100 px and opens details with Back below 720 px.
The stage drawer has its own scroll and a fixed close button. Its `stage_drawer_key` can bind the target identity,
and the required `stage_drawer_on_dismiss` clears the plugin's open state.

Flat list rows can show labels, settings, compact actions and notices. Each indentation level
adds 14 px and a guide line. A label that cannot fit beside its control moves to the line above
it. On touch, adjacent fields have 8 px between them. A collapsible section can show whole summary segments 12 px
apart, open or closed, with a dot before each modified value.
A modified field, item or tile shows a neutral marker dot.
The dot sits after the label without moving it or its control. When it resets the value, the
dot uses a 20 px desktop target or a 44 px touch target. An unset number or choice shows
its placeholder in muted text. Short choices fit as segments or inline pills, with an Options
button when they have badges or menu actions. A choice menu opens beside its trigger with a
scrolling list capped at ten rows. Search appears above eight options and starts unfocused on
touch. Declared actions stay pinned below the scrolling rows.
A 28 px offline notice sits below the page header in a recessed surface and stays fixed while
the content scrolls. A canvas page uses a sandboxed HTML entry under `surfaces/`.

## 7. Primitive specifications

| Primitive | Placement and behavior |
|---|---|
| `section` | A page has one or more sections. A section may fold and can put up to four controls beside its heading. |
| `list` | A section can contain a list of rows or tiles. The item template has a bound title. Lists can group by title and show an empty message. Tile images fit entirely in a square recess. A waiting image of a global task has a cancel button in its corner. |
| `item` | A section or list can contain items with status, progress and trailing toggles, numbers, buttons or choices. The row target ends before them. A slider or two or more controls move to a second row on touch, or when they leave the title less than 120 px. That row starts at the title, sliders fill it, and trailing icon buttons and the More menu stay beside the title. Rows of a query list have a fixed height and keep their controls on one line. A row can show a leading icon, a right-aligned value and a step count. The value uses sans, and a reading such as `02:18`, `3/5` or `60%` uses monospace. When the template specifies status, all titles reserve the same status space. An external link shows the external arrow. |
| `field` | A section can contain a label paired with a toggle, choice, number, input or button. On narrow pages a choice, number or input sits 4 px below its label. A toggle or button stays on the same line if it fits. On touch, adjacent fields have 8 px between them. |
| `image` | A section can contain an image with its own aspect ratio. Clicking it opens the viewer. |
| `toggle` | A switch shows a Boolean value. |
| Plugin actions | Headers retain primary actions first and put the rest in the same row’s More menu. A split button has a separate menu trigger, with left-aligned rows. When a section runs out of room, buttons without a menu move to More before split buttons and choices. A button with only a menu shows one `…` target. A close icon in a notice stays at the top right beside the first line. A footer menu opens above its trigger. Menus use the height of the whole page, even from a fixed 44 px header. |
| Form details | Tags wrap across rows and use a separate removal target. Wrapped tags align with the first tag after a group button. Number marks snap on drag before a single release commit. On touch the whole slider is their target. A slider with marks in a row keeps a track of at least 72 px. Field and item origins yield space to the main name and can appear with a modified marker. An origin without room for its first word moves to the tooltip of the name. |
| `choice` | Up to six single select options use segments when their measured widths fit. Longer or multiple choices open a menu with a proportional trigger label. The menu aligns to the right edge of the trigger and keeps at least 8 px from the panel edge. |
| `number` | A bounded value with at most 200 steps uses the Deck track marker. Dragging previews the value and releasing commits it. The right-aligned readout is 40 to 56 px wide, shows the decimals of the step and optional units, and accepts direct entry in a native monospace field. A disabled track keeps its fill in a muted color. |
| `input` | A native input handles text editing. A changed draft commits on blur, and Enter submits a single line. |
| `button` | A page can have one primary button. Other buttons use the secondary face. |

At 390 px the page uses 44 px control targets. Offline pages keep local changes, navigation and composing available. Plugin calls are disabled.

### 7.1 Global pages

The run rail ends in a fixed, divided list of user-installed plugin pages and Settings, with 16 px icons and rows of 32 px or 44 px for touch. Sort plugins by title. With five or more entries show three and a More row with the remaining count. Promote the active plugin into the third slot. Safe mode dims plugin entries and uses the same status treatment for the entire plugin list.
While a plugin has global tasks, its row shows the turning dot and, at the end, the steps of the running task such as `12/28` or the number of tasks that wait. When the last one ends while another page is open, the row shows a still attention dot until its page opens. The More row shows the dot of the plugins it hides. A list at rest draws no frames.
If one label cannot fit the Safe mode suffix, each entry shows the reason on hover and the
top bar keeps the shield. The list scrolls independently of the fixed rows.

A global page takes the central and right stage. Its topbar shows the sidebar key, page owner, top-level tabs, search and the host menu. Phones put search in the rail and tabs in a second 44 px row. When space is short the search button first drops its `⌘K` keycap and keeps the shortcut in its tooltip. Tabs use the page overflow menu only when they still do not fit. The return row below the topbar shows the originating session and its current run state. Click it, press Esc with no surface or text field active, or use browser Back to return to the same session, branch, scroll position and inspector. The session stream stays connected. An archived origin no longer appears. The page and session addresses can share a URL.

General shows Theme and Notify when away. Plugins shows Everywhere and the originating workspace, with status, version, a short hash, capabilities and manage actions. Center settings and form rows in the 680 px reading column. A page action that replaces draft text offers Undo for six seconds. A primary Compose action with a session origin also offers In new session.

## 8. Ring 0 host islands and plugin health

### 8.1 Ring 0 host islands

Ring 0 is two host islands. Only the host draws them, after every other layer, in the built-in colors of the active theme with a fixed 13 px type, so no override reaches them. The left island holds the sidebar toggle, the session title (its own title, else the first line of the first message, else a muted `New session`), the branch capsule when the session has more than one branch, and a running capsule for another branch. While the event stream reconnects, a `warn` capsule with the retry countdown takes the place of the branch capsule. The right island holds the permission capsule (`Ask`, `Read only`, `Sandbox auto`, or amber `Full access`, with a globe when the network is open), or an amber `Safe mode` capsule, the inspector toggle and the host menu button. The menu button carries a dot in `warn` or `err` while a plugin needs attention. Below 640 px the left island keeps the toggle and title and the permission capsule keeps its icon. The host menu (section 8.2) uses the built-in palette too. While a security dialog is open only the menu button reacts, above the dialog's scrim, and the menu shows its rows without the plugin list above the dialog. Without Wasm the static bar of `index.html` still links Safe mode and Recovery.

### 8.2 Host menu and plugin health

The host menu button on the right island carries the plugin health. It shows a 7 px dot in `err` while a plugin is isolated, else in `warn` while one is rolled back, degraded or needs trust. Healthy plugins and Safe mode show no dot. The button never grows, so no other island item moves. When a state gets worse, screen readers get a polite live region: "repo.check isolated after 3 failures". There is no pulse and no sound, and focus stays where it is.

Host menu:

```text
+--------------------------------------+
| Safe mode                      (o )  |  30
| Open Recovery                     ↗  |  30
| ------------------------------------ |   9
| All plugins                          |  30
+--------------------------------------+
```

The host menu, the session row menu and the Deck menus share a solid `float` material with a `shadow_float` shadow (2 px offset and 8 px blur), a `HAIRLINE` `line2` border with radius 10, 4 px padding, 30 px rows with a `hover` fill of radius 6, `Ui` 13/18 labels in `fg1`, and separators of `HAIRLINE` `line` inset 8 px on each side with 4 px above and below. Check marks are 16 px and labels start 32 px into a row that has an icon. The menus use opaque fills. A menu over another float uses `float_2`. A tooltip uses `float_2` wherever its bounds overlap another float.

| Part | Spec |
|---|---|
| Surface | Width 256 (420 with plugin records, at most viewport width - 16), right aligned to the menu button, 4 px below the topbar, down to at most 16 px above the viewport bottom with internal scroll. Colors come from the built-in `Palette2026`, so no theme override reaches it. Height 107 in the common case, 146 with `Hand off`. The menu rests on a solid CSS plate in the primary layer. Above a dialog or overlay drawer it draws a solid surface on the overlay canvas. While a security dialog is open the menu button is drawn above its scrim so Safe mode and Recovery stay one click away. Plugin rows use the built-in colors too. Closes on `Esc`, outside click or a click on the menu button. While it is open every plugin `surface` iframe gets `pointer-events: none` and `inert`, so an iframe can neither take the click that closes the menu nor take focus. Both are removed on close. |
| Rows | Labels start 12 px into the menu. With a single session open that the user writes to, `Hand off` comes first under its own separator and hands off like `Hand off now` (section 9.6). Safe mode is a switch. Open Recovery has a 12 px External icon. All plugins opens Settings › Plugins. Each row takes clicks over its whole width. |
| Switch | 28 by 16 with radius 8. The off track uses the same recess and a `HAIRLINE` `line2` border. Its 12 px knob uses the parent surface color. The on track uses neutral `fg1` with a `bg1` knob. The knob slides over `M_HOVER`. |
| Conditional rows | Each under its own separator, after the rows above. Use a 6 px status dot. Reconnecting uses `amber_dot` and a `Reconnect` key. Sign in uses `red` and a `Sign in` key that opens Recovery. An unavailable session or team uses `red` and a label naming that target. Other errors use `red`, the error message and a `Reconnect` key. The read-only status for an unavailable target has no key. With `can_sign_out`, show `Sign out` in `red`. A healthy connection takes no row. |
| Plugins | Only outside Safe mode and only when plugins need attention. Under a separator: "Plugins" `Meta` weight 500 `fg3`, then the counts with their state colors, in a 28 px row. |
| Groups | Isolated, Rolled back, Degraded and Needs trust. Group labels in `Meta` 11 `fg3`, like the rail's group labels. |
| Row | Line 1, 28 px: light icon in state color, plugin id `sm` weight 500, hash = first 7 hex of `content_hash` in mono `xs` `ink-3` (hidden below 400 px menu width to give the plugin id room), state words `sm` in state color. Line 2, 20 px: failure reason `sm` `ink-3`: slot, diagnostic code, JSON pointer and strike count with time span. Line 3: actions, right aligned, 24 px buttons, gap 2u. Rows separate with a 1 px `line`, omitted after the last visible row. |
| Reset (isolated) | Clears the 3 strikes for this exact `(plugin_id, content_hash)` and loads it again. If it fails 3 more times it is isolated again. Outline button. |
| Reload (isolated, rolled back) | Reads the plugin files again and runs the 4 stage `plugin_reload`. A new content hash starts with zero strikes. A new hash that needs trust goes to Needs trust instead. Secondary button (`well` fill). |
| Overflow `[...]` | Disable for this session, Copy diagnostics, Copy plugin path. The browser client never asks the host to open a folder. |
| Review trust | Opens the trust modal (section 13.1) for that plugin. |
| Details (rolled back) | Expands the 4 stage result (section 8.4) in place. |
| Live update | Rows update in place while open. A row that becomes healthy fades out after 1 s into the folded group. |

The host menu offers no control to relax a host limit. Permissions and the sandbox show in the Deck's permission menu, and the context hard cap shows on hover over the used figure of the context popover. When the branch snapshot reports `can_sign_out: true`, the menu includes an in-app `Sign out` action that posts `POST /auth/logout?app=true` to revoke only the current browser lease (`Revoke all` remains on `/recovery`). Both explicit sign-out and `401` responses immediately close and fence the active event stream so stale SSE events cannot mutate state while preserving any in-progress composer draft in memory across re-authentication and stream reconnection. Sign out removes the drafts the browser stored (section 9.6).

Service health uses the existing groups. Healthy services show `service running` or
`on demand`. A degraded service shows `restarting after 1 crash` or
`restarting after N crashes`. An isolated service shows `isolated after 5 service crashes`.
A stopped service can also show `disabled` or `read-only preview`. The host shows the exit
reason and the span of an isolation. **Details** shows the last 12 lines under `Plugin stderr`.
**Copy diagnostics** retains the full captured stderr.

Approval uses `lock always asks` for that domain and
`target domain could not be verified, always asks` for a target the host cannot verify.
A session rule reads `Allow <tool> on <domain>.* in this session`.

Image progress shows `Queued`, `Loading model`, `Preparing`, `Generating`, `Finishing`,
or `Upscaling`. An unknown stage shows `Working`. Generation shows a step count such as
`12/50`. The queue shows the number of jobs ahead as `2 ahead`.

### 8.3 Slot error boundary

#### 8.3.1 Per slot fallback strip

When one contribution fails to validate, evaluate or render, only that contribution falls back. The strip below sits at the top of the fallback, inside the slot.

```text
1 of 3   + (!) Lint from repo.check failed. Showing the default view.   * o o  [Details] [Plugin health] +
2 of 3   + (!) Lint from repo.check failed again. One more failure isolates it.  * * o  [Details] [Plugin health] +
3 of 3   + (x) repo.check is isolated after 3 failures. Its views are off.       * * *  [Plugin health] +
```

| Part | Spec |
|---|---|
| Geometry | 24 px, padding 0 2u, gap 2u, `card` fill, 2 px left rule in the state color, bottom 1 px `sep`. Buttons 20 px ghost. |
| Strike 1 and 2 | `(!)` icon and the first sentence `sm` weight 500 `warn` (4.63 Light, 8.62 Dark on `card`), rest `sm` `ink`. Rule `warn`. |
| Strike 3 (isolated) | `(x)` icon and text in `err` (4.96 Light, 6.65 Dark on `card`). Rule `err`. `Details` moves into the host menu. Every slot of that plugin hash shows this strip in place of its content. |
| Strike meter | Three 6 px dots, gap 1u. Filled dots in the state color, empty dots as a 1 px ring in `ink-3` (4.94 Light, 5.13 Dark on `card`). Accessible name "2 of 3 failures". Tooltip "The plugin is isolated after 3 failures in a row." The meter is part of the `Plugin health` hit area. |
| Counting | Strikes count consecutive failed render passes for one `(plugin_id, content_hash)`. One pass that fails in many instances counts once. The count resets to 0 only when the state is not `breaker_open` and the pass evaluated at least one instance of the plugin and none failed (`evaluated > 0` and `failed == 0`). A pass that evaluated nothing (hidden tabs, `breaker_open`, `needs_trust`, `rolled_back`) leaves the count as it is. |
| Details | Expands the strip downward (160 ms) to show the diagnostic: stage, code, JSON pointer and message in `code`, plus "First failed 12:03, last 12:04". |
| Text width | The plugin title truncates first, then the second sentence. Icon, meter and buttons never truncate. |

Nested and repeated failures:

| Case | Rule |
|---|---|
| Nested in one plugin | The boundary is the outermost failing node of a contribution. One strip per contribution instance. Strips never stack inside one another. |
| One plugin failing in many instances | The first visible page shows the full strip with "and 12 more" after the first sentence. The other instances show only a 16 px `(!)` icon in their card header in the state color, with the same tooltip and click target. |
| Inline bar slots | `statusbar.items`, `topbar.items` and `tool.card.actions` have no room for a strip. A failed item becomes a 16 px icon button in the state color with the tooltip "<plugin_id> failed. Open plugin health." |

#### 8.3.2 Jump to plugin health

| Action | Result |
|---|---|
| `Plugin health`, the strike meter, a failed inline icon | Opens the host menu (section 8.2) under the right island, scrolls to the row of that `(plugin_id, content_hash)`, and highlights it with a `bubble` fill that fades out over 600 ms (none under reduced motion). Focus moves to the first action of the row: `Reset` for isolated, `Details` for rolled back, `Reload` for degraded. |
| Menu already open | It scrolls and highlights without closing. |
| Row gone | When the plugin recovered before the click, the host menu opens at the top with the toast "repo.check is healthy again." |
| Close | `Esc` closes the host menu and returns focus to the strip button that opened it. |

#### 8.3.3 Data contract

```json
{"slot_fallbacks": [
   {"slot": "render.tool", "plugin_id": "repo.check",
    "content_hash": "3f9a1c2b...", "strikes": 2, "max_strikes": 3, "state": "degraded",
    "more_instances": 0,
    "diagnostic": {"stage": "eval", "code": "eval_limit", "message": "max_ops exceeded",
                   "pointer": "/root/children/2"},
    "first_ms": 1796940180000, "last_ms": 1796940240000}]}
```

| Field | Values |
|---|---|
| `presentation` | `docked`, `drawer`, `sheet` |
| `size` | Width in px for sidebars, height in px for `panel.bottom`, within the section 4 ranges |
| `owner` | `host` or `plugin` |
| `tab_id` | `host:<name>` for host tabs (`host:sessions`, `host:tree`), `<plugin_id>/<view_id>` for plugin tabs |
| `health` | `healthy`, `degraded`, `rolled_back`, `needs_trust`, `breaker_open`, the wire names of `PluginHealthState`. The interface word for `breaker_open` is "isolated". |
| `state` (fallback) | `degraded` or `breaker_open` |
| `more_instances` | Count of other instances failing in the same pass (8.3.1 "and 12 more") |

| Client action | Input |
|---|---|
| `select_slot_tab` | `{"slot", "tab_id"}` |
| `hide_slot_tab`, `show_slot_tab` | `{"slot", "tab_id"}`, stored per workspace |
| `toggle_slot` | `{"slot"}` |
| `open_plugin_health` | `{"plugin_id", "content_hash"}` |
| `toggle_fallback_details` | `{"slot", "tab_id"}` |

| Key | Context | Action |
|---|---|---|
| `Left`, `Right` | Panel tab list | Move between tabs (section 7 `tabs`) |
| `Home`, `End` | Panel tab list | First or last visible tab |
| `Enter`, `Space` | `+N` button | Open the overflow menu |
| `Mod+B`, `Mod+Alt+B`, ``Ctrl+` `` | Global | Toggle the slots |

### 8.4 Reload failed strip (last known good kept)

When `plugin_reload` fails at any stage and the host keeps the last known good snapshot, a non blocking strip appears at the top of the Work Stream, right below the host islands. The transcript rows start below it. It never overlays content, never takes focus, and does not stop a run.

```text
+ ! canvas-view reload failed at stage 3 of 4 (self test). Still running 9d40e8a.   [Details] [Reload] [x] +
```

| Part | Spec |
|---|---|
| Geometry | Height 32 px, padding 0 3u, full stage width, radius 0, bottom 1 px `sep`. Same visual family as the slot fallback strip (section 8.3): `well` fill, 2 px left rule `warn`. |
| Text | Icon and "canvas-view reload failed" `sm` weight 500 `warn` (4.34 Light, 9.78 Dark on `well`, below 4.5 in Light, see 3.5). Rest `sm` `ink`. Hash in mono. Truncates the middle part first, buttons never truncate. |
| Several failures | One strip only: "2 plugin reloads failed. Still running the last good versions." Details lists them. |
| Details | Expands the strip downward (animate 160 ms) to show the 4 stages as a row of steps: `Validate`, `Handshake`, `Self test`, `Swap`. Passed steps: `ok` check. Failed step: `err` cross and the diagnostic with its JSON pointer in `code`. Not reached steps: `ink-3` dot. |
| Reload | Runs `plugin_reload` again. While running, the strip shows a 12 px spinner and "Reloading", buttons disabled. |
| Dismiss `[x]` | Hides the strip until the next failure of a different hash. The host menu keeps the plugin under Rolled back until a reload succeeds. |
| Clears | On a successful reload of that plugin, the strip turns to "canvas-view reloaded. Now running 2be91f0." with an `ok` rule for 3 s, then collapses (160 ms). |
| Agent self repair | A reload started by the agent mid run uses the same strip. It shows "started by the agent" in `xs` `ink-3` after the hash. |

## 9. Web client screens

### 9.1 Recovery page (`/recovery`)

Static HTML and CSS served by the harness before any plugin loads. No Wasm. Every action is a plain form `POST` so the page works with scripts disabled. It links `recovery-theme.css`, which carries the same tokens, and follows the system color scheme.

`recovery-theme.css` is generated from `theme-tokens.json`. It defines every color token for both schemes, `--scrim`, the radius ladder and the Ring 0 values `--ring0-surface`, `--ring0-ink`, `--ring0-accent` and `--ring0-on-accent`, which stay the same in both schemes. The browser and the recovery page share the file under `web/assets/`.

```text
+----------------------------------------------------------------------------------+
| [V] VF Harness recovery                                        Open app  Safe app |  <- static Ring 0 bar
+----------------------------------------------------------------------------------+
|   max width 880 px, centered, padding 6u                                         |
|                                                                                  |
|   Recovery                                                          (xl, 600)    |
|   Core is running. Plugins are not loaded on this page.             (muted)      |
|                                                                                  |
|   +-- Status ---------------------------------------------------------------+    |
|   | Core            (o) running    v0.0.0   uptime 3 h 12 m                  |    |
|   | Database        (o) ok         WAL checkpoint 2 s ago                    |    |
|   | Plugins         6 installed    4 healthy  1 degraded  1 breaker open     |    |
|   +-------------------------------------------------------------------------+    |
|                                                                                  |
|   +-- Safe mode ------------------------------------------------------------+    |
|   | Open the app with every plugin UI contribution ignored.                  |    |
|   | [ Open in safe mode ]   [ Disable all project plugins ]                  |    |
|   +-------------------------------------------------------------------------+    |
|                                                                                  |
|   +-- Plugins --------------------------------------------------------------+    |
|   | Plugin        Scope     Hash      State          Last error    Enabled   |    |
|   | repo.check    project   3f9a1c2   healthy        none          [on ]     |    |
|   | canvas-view   global    9d40e8a   degraded       slot render   [on ]     |    |
|   | lint-panel    project   c21f7b0   breaker open   selftest      [off]     |    |
|   +-------------------------------------------------------------------------+    |
|                                                                                  |
|   +-- Breaker log (latest 50) ----------------------------------------------+    |
|   | 12:04:31  lint-panel  c21f7b0  selftest  unknown_field /rows/field       |    |
|   | 12:04:29  lint-panel  c21f7b0  selftest  unknown_field /rows/field       |    |
|   +-------------------------------------------------------------------------+    |
|                                                                                  |
|   [ Reset layout to default ]   [ Download diagnostics ]                         |
+----------------------------------------------------------------------------------+
```

| Element | Spec |
|---|---|
| Static bar | `host-island-height` and the `--ring0-*` values. It is its own static element, not the runtime islands. Shows the app mark, the title and two links: `Open app` (`/`) and `Safe app` (`/?safe=1`). |
| Section cards | `card` fill, 1 px `sep`, `radius-card`, padding 4u, title `lg` weight 600 |
| Status rows | Label `ink-3`, value `ink`, lights in status colors with a word next to each |
| Plugin table | Rows 36 px, mono hash, state word in its status color. Enabled column is a native checkbox styled as a toggle inside a form with a submit button labelled `Apply` per row (works without scripts). |
| Breaker log | `code` block, newest first, 50 entries, horizontal scroll |
| Buttons | Primary `Open in safe mode`. Secondary for the rest. `Disable all project plugins` asks for confirmation on a second page (no scripts). |

States: empty ("No plugins installed. Nothing to recover." with `Open app`), registry unreadable (`err` card: "The plugin registry could not be read. Core features keep working without plugins." plus `Download diagnostics`), action done (top banner in `ok`, for example "lint-panel disabled. Reload the app to apply."), action failed (banner in `err` with the server message).

Keyboard: native tab order only, visible focus ring `accent` 2 px. No custom shortcuts on this page.

### 9.2 Ring 0 host islands

Specified in section 8.1. It is the first host element painted after boot and the last one removed.

### 9.3 Work Stream

The stream shows the turns on the path from the root to the head of the active branch. A turn is the prompt and the reply the run produced, in the order it produced it.

The prompt is a `bg2` block with radius 10. Pointing at it shows the action keys at its top right, each 22 by 22 with a 14 px icon: Copy, Details, Rewind and Show in tree. Below 640 px they fold into a `···` key. Copy puts the whole turn on the clipboard as Markdown, the prompt as a quote and the reply text after it, and the copy icon turns into a check for 1.2 s with no toast. Rewind is section 9.5. A prompt the queue tray handed to the run fades in over `M_ENTER`, 80 ms after its tray row starts to fade out.

In a turn, a run of steps folds into one work row. Steps are thoughts and tool calls. Any non-empty reply text, outgoing team message (truncated after 6 lines with an inline `+N lines` toggle) or milestone ends the current run and renders in full on the prose axis, splitting the steps around it into separate work rows. The work row has the same 28 px geometry as a step row and shows the step count, a red cross for failed steps, and a `+A −D` pill that opens Changes. Each finished turn with figures, including interrupted and failed ones, ends with one receipt line 6 px below its last block on the prose axis: mono 11/16 in `fg3`, items 12 px apart, in the order turn time, `prefill 1.9k tok/s`, `decode 47.3 tok/s` and `cached 94%`. A missing item is left out. `cached` shows only above zero and drops below 640 px. A turn without figures has no line. The rates come from each reply's node meta. Both rates are weighted by tokens across the turn's calls. A call that reports its tokens and its rate (`prefill_tokens` and `prefill_tok_s`, or `decode_tokens` and `decode_tok_s` or `tok_s`) counts at that rate, so one call shows its own rate. A call with tokens and time but no rate counts when it is long enough to measure: at least 1 token in 20 ms for prefill, and at least 2 tokens in 50 ms for decode, which leaves out the first token. A call with a rate alone sets the rate when no call is weighted. `out` in the hover is the turn's decoded tokens, else the last call's output tokens. The receipt opens Details and shows a `Details` tooltip on hover. The newest turn's line fades in over `M_ENTER` as its run ends. While the run streams it names the current step, changing the name at most every 200 ms. In solo mode a work row starts closed and stays open when the reader opens it. Opened, a work row lists its steps on a 1 px rail in path order, and each step row opens its own output, the last 14 lines for a command. An expanded thought caps its height to `floor((stage_h * 0.40) / line_h)` clamped to 4 to 12 whole lines, opens at the bottom, follows streaming text until the reader scrolls up by at least one line, fades overflowing edges by 16 px, and shows its scrollbar only while scrolling on fine pointers. Coarse pointers show the trailing lines without nested scroll and open Details on tap. A run of one step shows that step's own row. When the final turn or wave ends without text, its last step shows in full once. Approval and error cards never fold. A hand off or a rewind that carries a summary adds a 28 px `Summary` row between turns with the `Handoff` icon and the summary's first line in `fg2`, even when no turn comes before it. A hand off checkpoint records the context before and after it (`meta.before`, `meta.after`), and its row shows them at the right edge in mono 11 `fg3`, such as `19k → 2.1k`. Opening it shows the whole summary.

A tool row shows the tool, its main argument and, once the tool returned, how long it ran in mono `fg3` at its right edge. The time comes from `duration_ms` in the meta of the tool result, which the kernel measures around the tool call. A running step shows a spinner, and a foreground `bash` step also shows its elapsed time to the left of the spinner once it has run for at least 1 s. A foreground `bash` step keeps its single step row from start to finish and reveals a recessed live tail of up to 5 lines below the row only after 400 ms with non-empty output, holding it open for at least 600 ms before collapsing back to the settled step row.

Successful tool image results appear on the prose axis 8 px below their step or folded work row. A single image fits its original aspect within the prose width and 320 px height without upscaling. Multiple images fit entirely in square cells with 6 px gaps and use one row on desktop or two columns below the 900 px workbench breakpoint. The fourth cell shows the count of additional images with the same dark scrim and white text in both themes. The metadata line sits 6 px below the preview and shows elapsed time, the image count for multiple images and common dimensions when known. Clicking a thumbnail opens the viewer on that image and includes all images from the result. Decoded network images fade in over 120 ms and appear immediately with reduced motion.

Opening a work or step row reveals its body from the top down over 140 ms ease out, and the content below moves down with it. Closing reverses the reveal over `M_EXIT`. A body taller than the viewport skips the reveal. The row the reader clicked keeps its place on screen.

The stream follows the end while the reader is at the bottom. Opening or closing a row stops following. When content above the viewport changes height, the scroll offset moves by the same amount in the same frame, so what the reader sees does not jump. The anchor is the last drawn piece that starts at or above the viewport top: a prompt, a work row, a step row, a block of text or a card.

Assistant replies lay out Markdown on the stream column. Headings, lists, inline code, fenced code and tables use the same line breaks for measurement and painting. Markdown headings keep weight 600. A card uses `Title` for a level 1 Markdown heading and `Prose` for deeper headings. Fenced code uses the code face and syntax colors, and a copy key copies its contents. Explicit HTTP and HTTPS links use `accent` and open in a new tab with no opener. The renderer paints HTML as text.

Use the pointer to drag across prompt text, replies, code and expanded output. The stream auto-scrolls when the drag crosses its top or bottom edge. Touch selection is unavailable on the canvas. Links and controls keep their pointer cursor and click behavior. The canvas text highlight follows the system convention of a blue selection, as an exception to the neutral selection palette. It follows the text during scrolling and stays between the Topbar and Command Deck.

`Mod+C` or the browser's Copy command copies plain text with the original spacing across soft wraps and newlines between paragraphs and code lines. Focusing the composer or an inline input, switching sessions or branches, and opening a modal over the stream clear the canvas selection. Copy in the composer uses the native draft selection.

### 9.4 Cards in the stream

| Card | Spec |
|---|---|
| Diff | The file of an `edit` or `write` that ended a turn: status letter, path, `+A −D` and a preview of the changed lines. The card head opens Changes at that file. |
| Command | A background command stays in its own card at its call, and a finished foreground `bash` that ended the final turn without text expands into a command card once the turn settles. A 6 px accent dot, elapsed time and a Stop key mark a running process. A green check marks exit 0, a red cross with the exit code marks failure, and `stopped` or `ended` mark other terminal states. Running and failed cards show the last five lines. Expand the tail to see up to 20 lines at once, or 12 on narrow screens. Scroll up to pause following and return to the bottom to resume. |
| Approval | Dynamic height on an `amber_bg` wash with a shield icon. The tool, a structured multiline preview of the frozen arguments (wrapped without ellipsis, 24-line cap with inline `N more lines` expand except `memory_write`, selectable text, `fg2` verbs, two-column key/value fields for MCP and plugins), and `Deny`, `Allow once` (plus session-rule split menu when eligible, including exact MCP `server + tool` rules, never on `memory_write`) and, while the draft is not empty, `Deny and steer`. On narrow viewports all four buttons keep 44 px hit height. `Allow once` arms after 500 ms. `Mod+Enter` allows the focused card. Ordinary `Enter`, IME composition and key repeat never resolve an approval. |
| Plan | Uses the `pause_card` surface. Shows the `Checklist` icon, title (or `Plan`), optional Markdown summary, pending step list, and `Implement` (with platform keycap when a keyboard is present and both buttons fit, armed after 500 ms, restoring the prior permission mode) beside `Revise`. Collapses over 220 ms into a 28 px Plan row with `n/m` progress once handled. |
| Question | Uses the `pause_card` surface for `ask_user`. Shows the `Chat` icon, question, `X` skip key, 2 to 4 options (single-select number keycaps or multi-select checkboxes with `Submit`, armed after 500 ms), and optional `Other` row. Option details wrap across full lines below the label without truncation. Collapses over 220 ms into a 28 px record row once answered or skipped. |
| Error | A warning icon on a borderless `red_bg` wash, a full-width summary in `Ui` Medium `fg1`, technical detail wrapped full width in `mono_meta` `fg2` with the status code in `fg3` leading the detail line by 8 px (or following the summary when there is no detail), and 28 px recovery keys with at most one primary blue key (`Retry` for retryable errors, `Switch model` for non-retryable errors) and secondary keys for the rest (`Switch model`, `Remove image and retry`, `Edit prompt`). Read-only views omit the button row and its hit targets. |

`Deny and steer` binds to the session, branch, run, turn key and approval fingerprint, re-arms for 500 ms when it appears or rebinds, sends `ResolveApproval(Deny)` and steers only after the denial succeeds on the same run. With a draft, the first `↵` in the composer sends nothing. It moves the focus to `Deny and steer`, scrolls the card into view with at least 16 px above it and above the Deck when it is out of view, and shows `↵ deny and steer` left of `Stop`. The focused `Deny and steer` draws the accent focus ring and, with a keyboard, a `↵` key cap. `Allow once` stays the only accent key. The second `↵` denies and then steers. A click or tap on `Deny and steer` denies and steers at once. Editing the draft, `esc` or an empty draft drops the focus, the ring, the key cap and the hint together.

A settled Plan row sits on the stream axis at 28 px with the `Checklist` icon, plan title, and `n/m` progress. Expanding it lists every step with its glyph (pending hollow ring, in-progress spinner while live or hollow ring while idle, completed check, skipped dash) and reveals a `+N lines` summary toggle whenever a summary is present. When a turn starts from `Implement` (`meta["plan_action"] == "implement"`), its prompt bubble is hidden and the Plan row at the top of that turn acts as its proxy with Copy, Rewind and Show in tree (and a `···` menu with a coarse or non-hovering pointer). While that turn scrolls past the viewport top, the sticky header shows the `Checklist` icon, plan title and `n/m` at its right edge. A tool step blocked by Plan mode (`ToolResult.meta["policy_blocked"] == "plan"`) renders a 12 px `Eye` marker in `fg3` instead of a red cross, does not increment the work row failure count, and omits `+A -D` change counts.

A background event starts a turn with a 28 px wake row. It shows the command and the event reason. Click it to locate the command card. Rewind and Show in tree appear with the row actions. `job_wait` shows a Clock icon, the target and the time spent waiting. The Pulse Bar shows the same static icon, `Waiting`, the target and the timer.

The Topbar shows a process count beside Changes while the session has live processes. Open it for the session's processes, their elapsed times and Stop controls. With a coarse pointer, each process row and its Stop target are 44 px tall. Select a row to locate its command on its branch. Use Up and Down to select a row, Enter to locate the selection, Backspace to stop the selection, and Escape to close. `Stop all` appears when at least two processes are live. Elapsed times update once per second. An approval for a background command carries the `background` scope tag.

Whole-range file rollback shows the number of processes blocking it in this or other sessions. `Stop them` stops this session's processes and checks the range again. Hunk and file reverts in Changes stay available while only background processes run. Archive and worktree removal confirmations name how many processes the operation stops.

### 9.5 Session tree and rewind

The stream shows the current causal path. The session tree keeps named branches and the paths left behind by a rewind. Open it with `/tree`, `Mod+Shift+T`, `Mod+Shift+B`, the topbar branch chip, or **Session tree** in the command palette. **Show in tree** on a prompt or in turn details selects that prompt.

The tree never leaves the stage, so a docked rail stays beside it under the scrim. It floats centered over the stage at up to 720 px, leaves at least 24 px on each side, and uses the command palette's search input and floating material. A stage narrower than 560 px gets a sheet that fills the stage beneath the topbar instead. The sheet puts the filter on its own row and stacks its footer. A floating panel keeps search, filter and close on one header row at every width. Its footer keeps one row while the turns line and every switch label fit beside the commit button at full width, and stacks otherwise. The commit button shows the return key whenever the pointer can hover. With a coarse pointer its rows and stacked controls expand to 44 px. Long-press a row for **Label** and **Details**.

The active path starts in the first column. Side paths appear directly below their fork, indented one column, with the parent line visible beside them. A collapsed side path shows its first prompt and the number of hidden turns. **Prompts** lists questions and terminal replies, **All** adds each turn's replies and tools one level in from its prompt, and **Labeled** lists bookmarks. **All** folds a turn's tool calls into one `⌄ N steps` row between the prompt and its reply. A click, `Enter`, `Space` or the arrow keys open it, and a fold row is never a rewind target. A summary row reads `Summary` and its first line after a short rule instead of an icon, since it replaced everything above it. The tree opens scrolled to its end with the latest prompt on the active path selected. Search matches the visible summaries, branch names and labels across the session. While loading, the tree starts with the path already in the stream.

Selecting a prompt moves the head before it and returns the text and images to the composer. Selecting a reply or tool call places the head after it. The footer previews the turns left behind and shows controls for file restore and summary when available. The previous preview stays in place and dims while the next one loads. Enter waits for the preview of the selected row before applying the move. File restore defaults on and uses the existing comparison drawer for conflicts. It restores abandoned changes and leaves the target path's file changes alone. **Carry a summary** defaults off, is remembered on this browser, and starts an asynchronous summary at the new head. An active run leaves the tree available to browse and blocks navigation.

**Rewind** on a prompt, `z`, and `/rewind` act immediately when there are no tracked file changes, and otherwise select the prompt in the tree for confirmation. A successful move offers **Undo** for six seconds. The previous line also remains available in the tree.

The stream's sibling counter uses the server's sibling list. Its arrows move to the neighboring line's tip while leaving the workspace files as they are. The central counter opens the tree at the fork. The arrows are 22 px on desktop and 44 px with a coarse pointer. The Team stage and member views have no tree, sibling controls, or rewind actions.

### 9.6 Command Deck

The composer is a native DOM `<textarea>` that GPUI positions and sizes every frame inside the deck. GPUI draws the deck, the tray and the control row around it.

| Part | Spec |
|---|---|
| Pulse Bar | Shown while a run works: the phase (`Queued`, `Loading weights`, `Prefilling`, `Decoding`). A Solo queued run shows a single-line brand-blue spinner and the kernel-provided detail (such as `Waiting for memory`, defaulting to `Queued`) beside the elapsed timer. Prefill and decode share one phrase: phase, rate in 13 px mono Medium, `tok/s` and a speed line. Prefill with chunk progress shows `1.9k tok/s` (rates from 1000 up as `1.9k`, below as whole numbers) from the last two progress events, then `64k of 140k`, `cached 54%` and the timer on the right with a 2 px progress line. Prefill without chunk progress shows only `Prefilling` with its stage segment solid, `cached` and the timer, and nothing in it moves but the timer. A run that writes a branch summary shows `Summarizing` and the timer for its whole length. The timer counts from the run's start on the server, also after a reload. Decoding shows the rate counted from stream delta frames between the first and the newest frame of the window, from the second frame on, then `prefill 1.9k tok/s` (the final prefill rate of the call), `cached 94%` and the timer. The 64 by 14 speed line slot stays while a rate shows: below two samples it draws a 1.5 px `line2` baseline, and the first sample is taken at the first rate. A tool step, or a prefill without chunk counts, starts the rates of the next model call. `cached` shows only above zero. The Pulse Bar measures its own width and both groups of text. As it runs out of room, it drops the secondary prefill figure, then `cached`, then the speed line. The phase, current rate and timer stay separated. A bar no wider than a compact Deck puts 9 px between its readouts. The rates belong to the branch on screen and its current run. In Team mode, the bottom 28 px Team Pulse Bar shows `N of M running` on the left and aggregates live telemetry across running members on the right: summed `prefill` rate (across actively prefilling members only), summed `decode` rate, a brand-blue team decode sparkline and wave elapsed time, with a 2 px brand-blue bottom progress line when any member is prefilling with a known prompt total. Narrowing drops the sparkline, then `prefill`, then `decode`, then the timer so text never overlaps. When running members are queued with no active prefill or decode, it shows a single-line blue `Queued` or `N queued` status. When a pending `ask_user` card scrolls out of view, the whole Pulse Bar shows its question and scrolls back to the card on click (never shown for Plan cards). When every pending approval card on the path scrolls out of view, the Pulse Bar shows `Awaiting approval` and `Jump`, which scrolls back to that card (the focused one first) and follows the tail again when the card ends the stream. A `bash` or `job_start` call also shows its command. The bar offers `Allow once` only for a `bash` call of the branch on screen with no reason and no scope beyond its tool, and only when the whole command fits on one line. A card scrolled out of view keeps the Deck's primary key as it was in view: `Send` for a question and `Stop` for an approval. A question out of view takes the bar first. A spring opens it and pushes the deck top up in the same frame that the stream updates its bottom padding. |
| Tray | Between the Pulse Bar and the text area. The queue rows come first, then the attachment thumbnails. Its height tweens over `M_ENTER` when it grows and `M_EXIT` when it shrinks. |
| Text area | `Prompt` text. Placeholder is `Ask, or type / for commands` by default, `Plan, or type / for commands` in Plan mode, `Revise the plan` while revising a pending Plan card, `Answer` when a pending `ask_user` allows custom text, or `Steer or queue` while a run works. When a pending `ask_user` disallows custom text, the `Send` button is disabled. A draft that wraps grows the deck upward a whole line at a time with no height motion. The text area holds every line until it reaches half the stage height, rounded down to whole lines and never fewer than five. Only then does it scroll, with no visible scroll bar, keeping the caret line in view and fading each clipped edge over 12 px. The deck counts the more of its own wrap and the wrap the host's text field reports, so the field never scrolls before the limit. |
| Control row | 40 px (44 px with a coarse pointer). Left: `+` attachment picker, model and effort, permission, the 34 by 4 context ruler. Right: `Send ↵` in `accent_bg`, or `Stop esc` in `fg1` while a run works. While a solo run works and the draft is not empty, the primary key turns into `Steer ↵` in `accent_bg` and stop moves to a square icon key on its left, as in a team. `⌥↵ queue` shows left of the stop icon in 12 px `fg3` with a key cap, and drops when it would reach the controls on the left. A branch summary run cannot be steered, so the key reads `Queue ↵` and queues the draft until the summary lands. An open queue edit reads `Save ↵` with `esc cancel`. An empty draft brings `Stop esc` back, and a run whose turn cannot be steered keeps it. While an approval waits, the deck keeps `Stop esc` whatever the draft holds, so no key steers past the card. The Deck measures its own width and drops the effort label, the context ruler and then the primary button's keycap before it truncates the model name. A Deck wider than 480 px always keeps the permission label, because it is the one safety fact on the row. A Deck 480 px wide or narrower drops the permission label before the model name loses its room, keeps at least 48 px of the name, hides the workspace label and shortens the recipient. A Team row without model controls gives way the same way: a wide row drops the ruler and then the keycap, a compact row drops the permission label and the keycap and then the ruler, and the recipient shortens to leave room for the permission selector. A collapsed permission selector keeps its icon, chevron and tooltip. Keycaps and key hints follow the keyboard, not the width: they hide when the pointer cannot hover. |

The queue tray holds two kinds of rows for the active session and branch: steers sent to the running turn that the kernel has not picked up yet, and follow-ups that wait for the run to end.

| Part | Spec |
|---|---|
| Rows | 26 px, inset 9 px from the deck edges, radius 6, 6 px above the first row. A 16 px icon on the left: a clock in `fg3` for a queued follow-up, a check in `fg3` with the text in `fg2` for a sent steer, a pause icon in `amber` for a held queue. The first line of the message in `Ui` 13, cut at the end. A message with images adds a 12 px image icon and the count. |
| Fold | At most 3 rows, 2 on narrow screens. A longer queue shows one row fewer and a 22 px `+N` row with a down chevron that unfolds it to 6 rows, 4 on narrow screens, which scroll inside the tray. An unfolded queue ends in a 22 px row that folds it again. The row open for editing always stays in view. |
| Actions | Pointing at a queued row, or a click or tap on it, shows three 22 px keys at its right: steer now (an up arrow, which sends now when the queue is held or no run works), edit and delete, each named by its tooltip. Their width stays reserved, so the text never moves. A sent steer has no keys. |
| Edit | The row takes the `sel` fill and its text and images move into the composer. `↵` puts the edit back in its place, `Esc` drops it. While it is open the control row hints `↵ save` and `esc cancel`, and with no run the primary button reads `Save`. The row open for editing is skipped when the run ends. |
| Delete | Removes the row and shows `Removed` with `Undo` for 6 s. `Undo` puts the row back at its index. |
| Motion | A new row rises 8 px and fades in over `M_ENTER` while the text area clears in the same frame. A row the run picked up or sent fades out over 240 ms, a deleted row over `M_EXIT`, then the tray closes the gap. Leaving rows take no clicks. |

Input rules:

- `↵` hands the draft to the model now: it sends when no run works and steers the running turn otherwise. While an approval waits, the first `↵` only moves the focus to `Deny and steer` (section 9.4). `⌥↵` while a run works puts the draft in the queue. `⇧↵` inserts a newline. During IME composition (`isComposing` or key code 229) `↵` confirms the candidate and never sends.
- `↑` in an empty composer edits the last queued item. With no queue it brings back the newest of your own prompts on this branch path (your own posts in a team) as the text of a new message, with the caret at the end. Sending it adds a turn at the head and never forks. While the draft still equals the item brought back and no text is selected, `↑` on the first line goes one older and stops at the oldest, and `↓` on the last line goes one newer and past the newest leaves the draft empty. Lines count by newline, so on a multiline item the keys first move the caret. History holds text only, with repeats in a row counted once, and skips the input a background job wake wrote and the `Implement` turn. A draft that is not empty and not such an item keeps the native caret moves. IME composition, an open `/` or `@` menu, any modifier key, a focused card and an answer to `Other` leave the keys to the text area. To redo the last turn, rewind it (section 9.5).
- `Esc` closes the current layer, clears a text selection, leaves an edit, or stops a run. With none of these active it blurs the composer. A second press within 400 ms opens the tree at the last prompt when the draft is empty and nothing is running (section 9.5).
- Queued follow-ups go strictly one at a time after the run ends with `Done` while connected. A cancelled or failed run, or a failed queued send, holds the queue and turns its first key into send now. Offline and snapshot reloads never guess that a run succeeded.
- `/` at the start opens the command menu above the deck: up to 16 rows of 30 px on desktop or 44 px for touch, built-in commands first, then project commands from the active registration by name and plugin ID. Arrow keys move, `Tab` completes the name and `↵` runs a built-in command or expands a project command into the composer. The built-in commands are `/tree`, `/fork`, `/safe`, `/recovery`, `/clear`, `/new`, `/model`, `/plan`, `/memory`, `/rewind`, `/handoff` and `/btw`. `/memory` stages a prompt to show project memory and is hidden in team and read-only member views.
- Paste or drop of an image creates an upload lease and shows its thumbnail in the tray at once. Send waits for pending uploads.
- The draft and the queue live per session and branch and survive branch switches and layout changes.
- The browser keeps the draft text, never attachments, the queue or a retry, in `localStorage` under `vf.draft:<session_uid>:<branch_id>` (a team uses its composer key) as `{"t": text, "at": ms}`. It writes 400 ms after typing stops, at once when the page hides or unloads and when the view moves to another session, and removes the key for an empty draft once the server confirms its send. Before the first frame it reads every key back without replacing a draft already in memory, and drops one equal to the last prompt of its branch, since that send went through. An entry over 64 KiB is not kept, at most 50 entries stay with the oldest dropped first, and entries older than 30 days go at load. A full storage drops the oldest half once and then gives up without a message. Archiving keeps the entries. Sign out removes every `vf.draft:` key. Tabs do not sync live, the last write wins. No saved notice, restore banner or rail mark shows.

One submit path handles every message from the composer. The run and wait state of the branch pick the command: an idle branch starts a prompt with a fresh `turn_key`, a running branch or one parked on an approval steers with the run's known `turn_key`, and a branch parked for user input replies by steering with its `resume_turn_key`. When a running turn has no known `turn_key`, or a parent run waits on a subtask, the composer does not steer. Submitting never resolves a pending approval, and `↵` never steers past one.

`/btw question` asks a side question about the branch without writing it. It works while the branch is idle and while a run works, and the Deck clears in the same frame and keeps the focus.

| Part | Spec |
|---|---|
| Card | The Deck's x and width, its bottom 8 px above the Deck top, so it sits above the Pulse Bar and the tray. `float` fill, `HAIRLINE` `line2`, `radius-card` and the popover shadow. It is drawn on the content layer after the Deck and the tray and before the Deck menus, so the menus, the `@` and `/` popovers and the overlay drawers cover it and the `Mod+K` palette covers it. |
| Height | Grows with the answer from 96 px up to `min(0.4 x stage height, stage height - Deck stack height - 200)`, then scrolls inside. While it streams the body follows the end until the reader scrolls up. |
| Head | 32 px: a 14 px `Chat` icon in `fg3`, a spinner until the first token, the question in `Ui` 13 `fg2` cut at the end, and three 22 px keys at the right named by their tooltips: `Copy` once the answer is done, `Keep as branch` (active once the answer is done) and `Discard` with the `esc` keycap. |
| Body | The answer in the stream's Markdown, 12 px padding, text only. A body scrolled away from its top shows a `HAIRLINE` `line` under the head, and one with more text below fades into `float` over its last 16 px. A refused or broken stream shows a 14 px `Warning` in `amber`, the reason and a `Retry` key. |
| Room | The stream keeps the card height plus 8 px of room below its end, so the newest output and an approval card stay above the card. The approval split menu flips up from the card top. |
| Keep | Makes the question and its answer a named branch at the complete turn boundary the answer read from, at once, whether the branch is idle or a run works. The keep key turns into a spinner until the kernel answers. Then the card leaves, the branch joins the branch count and the toast reads `Kept as branch` with `Open`. The view stays on its branch. A refused keep leaves the card and its answer in place with the reason in a toast. |
| Discard | `X`, or `Esc` before it stops the run. Nothing stays. A new `/btw` replaces the card and cancels its stream. |
| Motion | Enters with a fade and an 8 px rise using `OVERLAY`. Leaves with the same movement in reverse using `OVERLAY_EXIT` and releases input in the first frame. The stream reserves space as soon as the card opens and frees it as soon as the card closes. Incoming text grows the card immediately. |

The card belongs to the session and branch it was asked on. It hides on another branch, shows again on the way back and does not survive a reload.

The model menu lists the models of the endpoint with the efforts of the selected one and sends `SelectModel`. The permission menu switches between `Plan` (read-only sandbox), `Ask`, `Sandbox auto` and `Full access`. The Deck uses neutral permission icons. The Ring 0 Topbar shows the amber `Full access` badge. The menu shows under a rule the sandbox a call runs under: plan reads only and sandbox auto writes the workspace at most, both without network, whatever the host allows. `Details` and the Ring 0 capsule show the same boundary. Each choice carries one sentence in `Meta` `fg2` right of its label: `Plans without changing files`, `Asks before commands and edits`, `Asks only to leave the sandbox` and `Runs without asking`. The sandbox fact stays `fg3`. A host without an OS sandbox reports `sandbox_available: false`: the capsule and `Details` show the `Ask` that runs, `Details` shows `Sandbox  Unavailable`, the sandbox fact reads `unavailable`, and the `Sandbox auto` row is `fg3` with `No sandbox on this platform`, no hover and no click target. Only `Full access` and `Safe mode` light the Topbar danger pill. Every Deck menu row is 44 px tall below 900 px or with a coarse pointer. A team keeps its three presets and never shows a session mode. The context ruler opens a 300 px popover with the used share, the hand off row and the `Cached` row. The hand off row reads `Hand off at` in `Meta` `fg3`, the `40%`, `60%` and `80%` presets that send `SetConfig` under the `context` key, and a ghost text key `Hand off now` at the right edge. The key has no tooltip, so nothing covers the figures above it. While a run works it is disabled and its hover reads `Wait for the current run to finish`. `Hand off now`, `/handoff` and `Hand off` in the host menu send `Compact`, close the popover and follow the stream end. In the same frame the stream ends with a `Writing handoff` row and the run spinner, and the context ruler fills in `progress`. When the checkpoint lands the row becomes its `Summary` row. When the request fails the row reads `Hand off failed`, the reason in `fg2` and a `Retry` key, and the branch keeps its context. Hovering `18k of 262k` names the host hard cap (`Hard cap 245k`). The `Cached` row has a 6 by 6 swatch with radius 1.5 in the color of the bar's cached part, `Cached` in `Meta` `fg3`, the share in mono 12 and the cached tokens at the right edge. It has four states. Hit: `Cached 94%` in `fg1` and `17k`, with the hover `Prompt tokens already in the KV cache`. Zero, after at least one model call: `Cached 0%` in `fg3` with no token figure and no cached part on the bar, with the hover `Nothing to reuse. The next request prefills everything.` Off, when the probe reports the cache disabled, which wins over usage counts: `Cached off` in `fg3` with a `line2` swatch, with the hover `The engine runs without --context-cache`. Before the first model call and while the cache is unknown the row is absent and the context group is 86 px tall. A window size the model does not report hides the bar and the presets. Under a `HAIRLINE` `line` an 88 px `Speed` group follows in every state: a header row with `Speed` and the column heads `Session` and `Last turn`, then `Prefill`, `Decode` and `Tokens`. Labels are `Meta` in `fg3`. Figures are right aligned mono 11 in `fg1` under their column head, such as `1.9k tok/s`, `47.3 tok/s` and `41.2k / 3.2k` (prefilled over output tokens). The group uses no accent color and no middle dot. A cell without a measured call shows `–` in `fg3`, never `0`, and a new session shows four dashes. `Session` is token weighted over every model call of the session, compacted and rolled back turns included: prefilled tokens over prefill time and output tokens over decode time, never a mean of turn rates. In a team it adds every member, the Lead and retired members included. `Last turn` reads the newest turn on the path with a measured call, from the same sums as that turn's receipt, so its rates match the receipt letter for letter. When the columns do not fit beside the labels, `Last turn` leaves first.

On an empty Launchpad session, clicking the workspace identity row replaces it in place with a 32 px mono path editor (`min(axis width, 480)`) and an overlay completion list (`GET /v1/fs/dirs`, up to 8 rows, recent workspaces before editing). Non-selectable ancestor entries render in `fg3` and drill down with `/` on click, `Tab` or `Enter` instead of sending `PATCH /v1/sessions/{uid}`. Validation errors render in `red` above the input so the Deck stays unobstructed. When `/v1/models` reports an empty catalog or an unreachable engine, Launchpad replaces the model bar with one concise status line (plus a `Copy` key for `models_dir` or `config_path`), the Deck hides the model capsule and context ruler while dimming `Send` (`No model` or `Engine unreachable`), and foreground polling every 5 s restores the controls automatically once models appear.

### 9.7 Launchpad team mode

The Launchpad places the model bar and idle starter chips on `card_well`. A raised tile marks the selected model, with hairlines between model columns. The tile uses `bg1` in Light and `float` in Dark. Starter chips use hover and selection fills.

Every empty session starts as a team with `Workspace write`: a new session, `Mod+N` and the first
launch alike. The composer reads `Brief the team` and `Send` carries the team icon. No starter chip
or sentence names the mode. A host that cannot run a team, such as an isolated worktree session,
starts a single agent and offers no switch. An edited prompt carried to a new session and a plugin
run stay with a single agent.

The model and effort stay selectable. The permission menu offers `Read-only`, `Workspace write`
and `Full` when the host allows it. The sandbox row describes the selected preset. On an empty
session the menu ends with one more row under its own rule, with no check column and no icon: its
label in `Ui` `fg1` and its sentence in `Meta` `fg2`, 30 px tall and 44 px with a coarse pointer.
A team shows `Single agent` with `One agent with Plan and Ask modes`, and a single agent shows `Team`
with `A lead hands work to members`. When the sentence does not fit beside the label it wraps under
it and the row grows. Clicking the row closes the menu and switches the deck in the same frame
with no motion. The draft, its files and the focus stay. A team starts again from `Workspace
write` and a single agent from the host's mode. The choice holds only for this empty session, and
the row leaves with the first message. `Esc` never leaves team mode. The `/` menu and the command
palette of a team, its Launchpad and a read only member view leave out the commands only a single
agent runs: `/tree`, `/fork`, `/rewind`, `/handoff`, `/review`, `/btw`, `/plan` and `/memory`. A
project command fills the brief from its template before the brief goes out.

A brief and a team post take files like a prompt: the `+` key, paste and drop work on every
editable deck and hide only on a read only view. The tray shows the thumbnails above the text. A
brief that carries an image the Lead's model cannot read, or a post whose recipients all run models
that read text only, keeps `Send` dimmed with `<model> reads text only`. `@everyone` sends while
the Lead or any member reads images. Sending the brief uses the empty session as the Lead and
opens the Team stage. A rejected brief or post returns to the composer with its draft, files and
preset.

A long draft grows the hero deck by whole lines with no height motion. First the group keeps its
top where the empty draft rests and the deck grows down, pushing the starter chips and the model
bar with their 14 px gap kept, clipped by the window instead of scrolled. When the deck bottom
reaches 24 px above the stage bottom, the bottom holds and the whole group moves up until the
workspace name is 24 px below the top bar. Only when both edges are reached does the text area
scroll, keeping the caret line in view and fading each clipped edge over 12 px. Removing lines
walks the same path back.

### 9.8 Team stream and Right Stage

Opening a team shows only the conversation with the person on the main canvas: the person's posts, messages addressed to the person (including question cards) and status rows for stopped, failed or retired members. Lead thoughts, tool calls and unpublished Lead prose stay in the Right Stage rather than weaving into the main canvas. The main canvas has no top Bento strip or sticky member bar, and its first message starts at the standard 16 px top offset. A failed member run row is 28 px tall with a red cross, `{member} failed` and a single truncated line of error summary in `fg2`, clicking it opens that member in the Right Stage. While the Lead is running or waiting, a single 28 px live stage line sits at the tail of the main canvas showing the Lead's current action (such as `Waiting for resources-analyst-3`) and selects the Lead when clicked. When the Lead is idle, the live stage line is omitted. A post's files show as the prompt's thumbnails 8 px under its text, the person's pending posts included, and an image opens the viewer like a prompt's. Answered questions become ordinary posts and the answer links back to its question.

At 712 px and wider, entering a team opens the docked Right Stage on `Team` by default with the Lead selected. Teams that the person explicitly closed stay closed when revisited. Below 712 px the Right Stage starts closed and opens as an overlay drawer when invoked from the topbar.

The `Team` Right Stage uses a two-tier vertical layout. The upper section caps at 40 percent of the drawer height and lists the team roster in join order with the Lead first, followed by a collapsible `Retired` group. Each roster row is a single 28 px line (44 px with a coarse pointer) showing the status shape, name (with a `lead` badge for the Lead), a truncated activity phrase and a right-aligned 34 px context ruler. While a member is actively prefilling or decoding, a right-aligned monospace rate readout and a 48 by 16 px brand-blue sparkline sit between the activity phrase and the context ruler, driven by that member's 24-point 250 ms rate ring. Idle, waiting, failed, queued and retired members omit the sparkline. When the drawer narrows, the row drops the 48 by 16 px sparkline first and the live rate second so the member name and context ruler never squeeze. The selected member row uses `sel`. The context ruler sits inside a 44 by 28 px hit target (44 by 44 px with a coarse pointer) layered above the row click target with hover highlight and a pointer cursor. Clicking a member's context ruler opens the `ContextPopover` directly from the team snapshot with a member name header (plus `lead` badge for the Lead). The popover opens below the ruler right-aligned to its right edge, flips above when near the bottom edge and keeps at least 8 px margin from all viewport edges. Active members support handoff threshold presets and `Hand off now` when idle, while retired or archived members show only the read-only context and speed sections. Active members also show a `Model` row that opens the model menu when idle, turns read-only while a run is active, and stays hidden for retired or archived members. Clicking outside, pressing `Esc`, switching members or scrolling the roster closes the popover.

The lower section takes at least 60 percent of the drawer height and shows the selected member's header (`Stop` while running, `Message`, patch actions and `Retire` when applicable) and `[Activity | Changes]` tabs. A member with measured calls shows token-weighted `Prefill` and `Decode` rows under the header, using the cells of the context popover's `Session` column. The rows sit 8 px below the header and 8 px above a separator that closes the block 4 px above the control row. `Activity` opens with work rows expanded by default and follows the latest step until the reader manually toggles a step or scrolls away, showing incoming team mail (`From X`) and outgoing mail (`To Y`) with resolved member names. Clicking a member name link switches the selected member directly in the Right Stage, and clicking the enlarge icon on any step opens a read-only `TurnDetail` view in place inside the Right Stage (full viewport width below 712 px) with `Copy`, `Show all` and drag selection while omitting rewind and tree actions. Returning via the header back key or `Esc` restores the two-tier `Team` view with the member's activity scroll offset and fold state intact. It reads the Lead branch already on the canvas and follows one additional branch for another member. Switching members, backing out or closing the drawer releases that branch. `Changes` shows the member's workspace diff and the file count when present. A pending copy can be applied from the preview. Retiring a member with unapplied files asks whether to apply or discard the patch. Archiving the team stops live members before archiving the Lead and its team. The archive toast offers `Undo`.

`Message` selects the member in the composer, focuses the field and shows `Message {name}`.
The recipient capsule flashes with a 150 ms rise and a 250 ms fade on each click. When the Right
Stage is an overlay drawer it closes before focus moves.

The team composer accepts text. Its recipient menu holds `Posts from other teams` and the
permission capsule shows the team's preset. With members running, the primary button is
`Stop all` for an empty draft. Typing makes `Send` the primary action and moves stop to a
separate icon.

Below 712 px the Right Stage opens as a full height overlay drawer (`min(viewport width - 44, 420)`, square corners, no maximize or resize handle) on the `Overlay` layer over a `scrim` that uses `CursorKind::Default` and swallows wheel events. At 712 px and wider the Right Stage docks beside the stage while keeping at least 352 px for the stage, and the Run Rail yields first when both panes do not fit together. With a coarse pointer, the Right Stage header grows to 48 px with 44 px tall tab targets, and the docked panel keeps its maximize button while giving both close and maximize 44 by 44 px hit targets. Overlay left and right drawers are mutually exclusive, while toggling the Run Rail when auto-collapsed beside a docked Right Stage opens the rail as an overlay drawer without closing the Right Stage. Exiting renders `with_hits_inert` from the first frame with the scrim removed, and crossing 712 px switches between docked and overlay forms without animation. Isolated worktree sessions place `+A −D`, `Copy patch` and `Apply` in a sub-bar below the narrow header. The bar is 40 px tall with a fine pointer and 44 px with a coarse pointer. In overlay drawers, revertable file headers group `@` and revert under `···`, and non-revertable headers show `@` directly. On a coarse pointer, tapping a diff line focuses it and reveals `@` in the gutter and the hunk revert key on the right.

In `Changes`, reverting a file or a single hunk executes directly against the workspace baseline and shows a 6 s `Reverted` toast with `Undo` (`Mod+Z` triggers it while visible. Conflicts show `File changed on disk. Nothing reverted.` and stale restores show `File changed on disk. Nothing restored.`). Hovering a hunk reveals its revert key on the first line. On a coarse pointer, the key appears beside the focused line with a 44 by 44 px target. Hovering a revert key draws a 2 px `accent` range bar down the affected lines (extending through `+N lines` when the hunk continues into folded lines). While a run holds a write lease, revert keys render at 40 percent opacity with a `Running` tooltip. When the kernel cannot record an undo snapshot, it returns `needs_confirm` and opens the 3-line Ring 0 `Revert <path>?` dialog (section 13).

A solo turn opens under `Details` from its receipt, prompt actions or an expanded step. The drawer shows the turn's wall time, measured usage, full step text, tool results and historical diffs. Reasoning and reply headers show generation measurements on hover. Use `Show all` to fetch a large stored result and drag to select text in the drawer. A standalone read-only member session offers the same inspection and copy actions. Team and its member preview stay on their own tabs.

### 9.9 Copy, export and away notices

A right click on the canvas, or a 500 ms touch press, opens a context menu in place of the browser menu. `Shift` with a right click keeps the browser menu, and DOM fields such as the composer and search inputs keep theirs. The right button never presses: it keeps the text selection and never runs the action under it. The menu lists only what applies, in groups split by a separator, and opens nothing when nothing applies (blank space, the topbar, dividers and plain controls).

| Under the pointer | Items |
|---|---|
| Selected text | `Copy` with the platform `Mod+C` keycap. Nothing else, so no other item copies the wrong thing. |
| A reply block | `Copy message` (the block's Markdown), then `Rewind to here…` when the tree is available and no run works |
| A prompt bubble | `Copy message`, then `Rewind to here…` |
| A code block | `Copy code` |
| A table | `Copy table` as GFM Markdown |
| A link | `Open link`, `Copy link` |
| A tool row | `Copy command`, `Copy output` |
| An image, a thumbnail or the viewer image | `Open` (not inside the viewer), then `Copy image` and `Save image…` |
| A session row | The menu of the row's `···` key |
| A team member card or row | `Message {name}`, then `Stop` while it runs |

A press outside the selection clears it first. Replies, code blocks and tables are passive context areas of the scene, kept apart from the hit regions so they never become a touch barrier or block a text drag. An area counts only where no hit region drawn above it covers the point. The menu is a solid `float` like the other menus, 160 to 280 px wide, opening 4 px right of and below the pointer and flipping at an edge so it stays in the viewport. Keycaps sit at the right in mono `fg3`. Arrow keys move, `Enter` runs the row, and `Esc`, a scroll, an outside press or the page going hidden close it. A right click elsewhere opens the new menu there. `Copy image` writes the blob as PNG, converting other formats through a canvas, and `Save image…` downloads the blob.

`Copy as Markdown` and `Export Markdown` sit in the Rail row menu between `Rename` and `Archive`, and in `Mod+K` for the open session. Both write the conversation of the branch as Markdown: the title as a heading, then each turn with its prompt as a quote and its reply text. Copy puts it on the clipboard. Export saves a `.md` file named after the title with no dialog. A session that is not open is read from its `main` branch snapshot first.

Settings › General has a `Notify when away` switch, off by default. Turning it on asks the browser for permission the first time, and a refusal turns it off again. While it is on and the page is hidden, the same events that mark the tab also show a system notification with the marked title. The choice is kept in the browser.

### 9.10 Message search in `Mod+K`

A query without a prefix of at least two ASCII characters, or one other character, also searches user messages, replies and summaries across sessions with `GET /v1/search`. Local groups still filter on every key. The search goes out 120 ms after the last key with a sequence number, and only the answer to the newest request is kept.

| Part | Spec |
|---|---|
| Group | `Messages`, after every local group. A session title hit joins `Sessions` once per session. With message hits the local groups keep at most 5 rows and `Messages` takes the rest of the 9 rows, so it gets at least 4. Alone it takes all 9. |
| Row | 36 px. A role icon (`User`, `Spark` for a reply, `Handoff` for a summary), the excerpt with line breaks folded and its matches in `fg1`, then the session title in `fg3` up to 140 px and the relative time in mono 11 `fg3`. A narrow palette keeps only the time. An archived session shows a 12 px `Box` before the time. |
| Preview | While a message row is selected, a 96 px read-only strip under a 1 px `line`: the session title, a branch other than `main` and the date in `Meta` 11 `fg3` with 12 px gaps, then up to 3 lines of context in `Ui` 13/18 `fg2` with the matches in `fg1`, wrapped at the strip width around the first match. Rows keep their height, so moving the selection never shifts a row. |
| Waiting | The previous message rows stay until the answer arrives. The empty line `No matching items` shows only after the search for the current query answered. |
| Indexing | A 10 px spinner after the `Messages` label. Hits show as usual. |
| Unavailable | No `Messages` group. With no other match the empty line reads `Message search is unavailable`. |

The command palette and completion menus use Regular for matched and surrounding text. Matched characters use `fg1` and surrounding text uses `fg2`. Message highlights arrive as UTF-8 byte spans. A span that does not start and end on a character boundary inside the text is dropped, so a cut excerpt never breaks drawing.

`Enter` on a message row closes the palette, opens its session and the branch that holds it, opens the work row or step that folds it, scrolls it to the upper quarter of the viewport and lays a `sel` wash over it, 8 px past the axis on each side with radius 6. The wash is drawn over the stream, so a prompt block shows it too. The wash holds for 1200 ms on one timer and fades over 240 ms. A message that no longer exists shows the toast `Message no longer exists`.

### 9.11 Review of the changes

`/review`, the review key in the `Changes` head and `r` in `Changes` start one clean-context review of the diff (`POST .../review`, an optional focus after `/review`). The findings sit on the lines they name, never in a separate list.

| Part | Spec |
|---|---|
| Key | 28 by 28 left of the maximize key, only in `Changes` and only with changes. `CheckCircle` in `fg2` with the tooltip `Review changes` and keycap `r`. A running session dims it to 40 percent with `Running`, and `r` or `/review` then shows `Wait for the run to finish` and keeps a typed focus in the Deck. A running review shows a 12 px `accent` spinner that turns into `Stop` on hover (`Stop review`). A completed review without findings turns it `green` until the diff or the review changes. When `diff_truncated` is set it stays `fg2` with `Review covered part of the diff`, with or without findings, and no `No findings`. |
| Narrow head | Under 480 px in a worktree, `Apply` and the copy key move to the 40 px sub-bar, so the head keeps only the review key, maximize and close. In an overlay drawer the key sits left of the copy key in the sub-bar, or left of close without one. |
| Topbar | While a review runs and `Changes` is not open, the spinner takes the place of the `±` icon in the changes chip. |
| Gutter dot | 6 px at the left of the line number gutter: `amber_dot` for an issue, `fg3` for a suggestion. A steered finding draws it hollow. A click folds or opens the cards of that line. |
| File head | A dot of the same color and the count of findings not dismissed, left of `+A −D`. Any issue makes it amber. |
| Card | Under its line in the new file, the full code width, not scrolled with the code. `raised` with `HAIRLINE` `line` above and below and a 2 px bar in the dot color. `Ui` 13/18 `fg1` (`fg2` once steered) with 8 px above and below, 14 px left. At most 6 lines, 4 on a narrow viewport, then `+N lines` opens the rest. Hover or focus shows the 24 px `Steer` (`ArrowUp`) and `Dismiss` (`X`) keys at the bottom right. A narrow viewport always shows them. Cards open over `M_ENTER` and close over `M_EXIT`. |
| Placement | A finding on a line the card does not show sits under the file head. A finding without a file of the changes sits above the first file card with its place in mono 11 `fg3`. A file with findings opens in full. When a review ends with the drawer at its top, the drawer scrolls to the first finding. |
| Steer | Appends a line reference and the finding text to the Deck draft as a new paragraph, moves the focus and the caret to the end of the Deck and sends nothing. The finding stays as steered. |
| Dismiss | Hides the card and its dot and shows `Dismissed` with `Undo` for 6 s. Undo opens it again. |
| End | `No findings` when nothing was found on a full diff. A failed review shows its error as a red toast. A cancelled one shows nothing and keeps its findings. |

A finding whose file diff hash no longer matches `file_hashes` of the current diff, or whose file has no changes left, drops at once, and so does its count. When no finding is left the key looks as before any review. While a review runs, the page reads `GET .../review` again when the event stream reopens or the page becomes visible, so a missed end event never leaves a spinner. An answer or event never steps the review back: an older review, fewer findings or a running state after an end are ignored, and a finding change still in flight keeps its status over every review the page takes in until the server answers it. The drawer keys do nothing while a palette, menu or dialog is open above it.

## 10. Core OS sandbox denial, elevation modal and runner failure

### 10.1 The two classes

The kernel sends one structured object in `ui_details.sandbox`. The client never classifies from stderr text. Contract:

```json
{"kind": "policy_denied",
 "policy": {"mode": "workspace-write", "workspace_root": "/home/lin/demo-repo",
            "additional_writable_roots": [], "denied_read_paths": ["/home/lin/.ssh", "/home/lin/.aws", "/home/lin/.gnupg"],
            "allow_network": false},
 "denials": [{"backend": "seatbelt", "denied_op": "filesystem", "access": "write",
              "target_hint": "/home/lin/.cache/demo-tool/index.db", "exit_code": 1,
              "stderr_excerpt": "open: /home/lin/.cache/demo-tool/index.db: Operation not permitted",
              "protected": false}],
 "grant": {"adds": [{"kind": "write", "path": "/home/lin/.cache/demo-tool"}],
           "fingerprint": "7c1e90ab44d2e8f1"}}
```

```json
{"kind": "sandbox_failure", "error": "unavailable",
 "message": "sandbox unavailable: this platform has no sandbox backend", "backend": "unavailable"}
```

| Field | Rule |
|---|---|
| Wire values | `policy.mode` is `read-only`, `workspace-write` or `danger-full-access` (`SandboxMode`, kebab case). `backend` is `seatbelt`, `landlock-seccomp`, `container`, `ssh`, `vm` or `unavailable` (`SandboxKind`, kebab case). |
| `denials[]` | One entry per `DenialEvidence`. `access` is `read`, `write` or absent. The kernel sets `access` only when the tool semantics fix it (for example the `write` and `edit` tools). An advisory filesystem denial classified from the stderr of a process such as `bash` has no `access`. `protected` is true when the target is under `denied_read_paths` (the defaults `~/.ssh`, `~/.aws`, `~/.gnupg` plus user and project additions). The kernel sets it. |
| `grant` | The narrowest grant that would let this exact call pass. Absent when no denial has a concrete target (`denied_op` is `unknown`, or a filesystem denial without `target_hint`), when a filesystem denial has no `access`, or when the kernel rules below refuse it. Then no elevation is offered. |
| `error` | `unavailable`, `policy_invalid` or `runner_crashed`. |

Kernel rules for `protected` and `grant`. The client trusts these fields and never derives them. `stderr_excerpt` and `target_hint` are advisory text from an untrusted child process and are display only.

1. `protected` and every grant path are computed from both the lexical and the canonical form of the target (`resolve_existing_or_lexical`). A target is protected when either form is inside a denied read path. A grant is checked against both forms.
2. A write grant is the parent directory of the refused file. It is refused when that directory is `/`, a system root (`/System`, `/usr`, `/bin`, `/sbin`, `/etc`, `/var`, `/private`, `/Library`, `/opt`, `/dev`, `/proc`, `/sys`), the home directory, the workspace root or any ancestor of it, or when it equals, contains or lies inside any denied read path. A filesystem denial without `access` never yields a write grant.
3. `grant.fingerprint` binds principal, call node, frozen arguments, the grant, `run_id`, run epoch and the policy revision. A grant is consumed once by the single rerun it approves. It never changes the session, project or user `SandboxPolicy`. The rerun still passes `prepare_tool_args` and `tool_guard`. A changed epoch or policy revision invalidates it.
4. When `policy.mode` is `read-only`, no write grant is offered. Policy composition only tightens, so a read only session cannot gain a write once. Read and network grants follow their own rules.

| | PolicyDenied | SandboxFailure |
|---|---|---|
| Capsule | "(#) Blocked by sandbox", `deny`, shield | "(x) Sandbox failed", `err`, cross |
| Left rule | 2 px `deny` | 2 px `err` |
| Command ran | Partly, up to the refused operation | Unknown when a container, SSH or VM runner loses the outcome. Startup failures prevent execution. |
| Card actions | `Keep denied`, `Allow once...` (opens 10.3), `Copy details` | `View diagnostics`, `Retry`, `Open recovery` |
| Elevation | Once, for this call and these exact arguments | Never. No button, no shortcut, no link to a policy setting. |

### 10.2 Denial card body (`PolicyDenied`)

```text
+-- [shield] bash  ./scripts/sync.sh              2.3 s   (#) Blocked by sandbox  [Raw] --+
|  The sandbox refused 1 operation.                                                      |
|  write    ~/.cache/demo-tool/index.db                              Operation not permitted
|  Policy   Workspace write   network off   3 protected paths                            |
|  > Details                                                                             |
|  ------------------------------------------------------------------------------------  |
|                                  [Copy details]  [Keep denied]  [Allow once...]        |
+----------------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Summary | `base` `ink`. "The sandbox refused 1 operation." or "The sandbox refused 3 operations." |
| Denial rows | Up to 5 rows, 24 px. Column 1 (64 px): `read`, `write`, `network` or `unknown`, `sm` weight 500 `deny`. Column 2: target in mono `sm`, home shown as `~`, middle truncated. Column 3 right aligned: the OS message (`Operation not permitted`, `Permission denied`, `Read-only file system`) in `sm` `ink-3`. A protected target adds the tag "protected" in `err` `xs` weight 500 before column 3. More than 5 rows collapse into "and 4 more" (`sm`, `accent`). |
| Policy row | Label "Policy" `sm` `ink-3`. Values `sm` `ink` separated by 3u: mode word (Read only, Workspace write, Full access), "network off" or "network on", "N protected paths". Hover on the last shows the list. |
| Details | Disclosure, closed by default. Shows backend (Seatbelt or Landlock with seccomp), exit code and each `stderr_excerpt` in `code` (`well`, mono `sm`, max 6 lines). |
| Footer | 40 px, top divider 1 px `sep`, buttons 24 px high, capsules, `xs` weight 500, gap 2u, right aligned. `Copy details` ghost. `Keep denied` outline (`sep`, `ink`). `Allow once...` `accent` fill. The trailing dots mean it opens a review dialog. It never allows directly. |
| No grant | When `grant` is absent the footer shows only `Copy details`, and the summary gets a second line "No single permission would fix this, so allow once is not offered." in `sm` `ink-3`. |
| Keep denied | Records the decision, removes `Keep denied` and `Allow once...`, and shows a badge "Kept denied" in `ink-3` next to the capsule. The capsule stays Blocked by sandbox. |

### 10.3 Allow once modal

Uses the shared dialog contract (section 13). Three variants by the most sensitive denial in `grant.adds`.

```text
   +-- Allow once? -----------------------------------------------------------+
   |  bash wants one extra permission for this exact call.                    |
   |                                                                          |
   |  Command      ./scripts/sync.sh --full                                   |
   |  Directory    ~/demo-repo                                                |
   |  Refused      write  ~/.cache/demo-tool/index.db                         |
   |  Adds         write  ~/.cache/demo-tool/                                 |
   |  Keeps        Workspace write. Network off. 3 protected paths hidden.    |
   |  Fingerprint  sha256 7c1e 90ab 44d2 e8f1                                 |
   |                                                                          |
   |  Applies to this call with these exact arguments only.                   |
   |  Any change to the arguments needs a new approval.                       |
   |                                                                          |
   |                                     [ Keep denied ]   [ Allow once  ⌘↵ ] |
   +--------------------------------------------------------------------------+
```

Protected read variant:

```text
   +-- Allow reading a protected path? ---------------------------------------+
   |  | High risk. This path holds credentials.                              |
   |  | bash would be able to read ~/.ssh/id_ed25519 and send it anywhere    |
   |  | its output goes, including the model.                                |
   |                                                                          |
   |  Command      cat ~/.ssh/id_ed25519.pub ~/.ssh/id_ed25519                 |
   |  Refused      read   ~/.ssh/id_ed25519                                   |
   |  Adds         read   ~/.ssh/id_ed25519                                   |
   |  Keeps        Workspace write. Network off.                              |
   |  Fingerprint  sha256 a41d 0c9e 7f22 3b18                                 |
   |                                                                          |
   |  [ ] I understand this call can read ~/.ssh/id_ed25519                   |
   |                                                                          |
   |                                [ Keep denied ]   [ Allow read once  ⌘↵ ] |
   +--------------------------------------------------------------------------+
```

| Variant | Title | Adds lines | Approving button | Arm delay | Extra gate |
|---|---|---|---|---|---|
| Write outside the writable roots | Allow once? | `deny` | "Allow once", `accent-fill` | 500 ms | None |
| Network | Allow network once? | "network on" in `deny`, plus "Reaches any host" `sm` `ink-3` | "Allow once", `accent` | 500 ms | None |
| Protected read | Allow reading a protected path? | `err` | "Allow read once", `err` fill, `on-accent` (5.33 Light, 6.77 Dark) | 1500 ms | Checkbox must be ticked. `Mod+Enter` does nothing until it is. |

| Part | Spec |
|---|---|
| High risk callout | `well` fill, `radius-block`, 2 px left rule `err`, padding 2u 3u. First line `sm` weight 500 `err` (4.65 Light, 7.54 Dark on `well`). Body `sm` `ink`. |
| Grant scope | `Adds` lists exactly `grant.adds`. A write grant is the parent directory of the refused file, never a parent of the workspace and never `~`. A read grant on a protected path is the exact file, never its directory. The kernel computes both. The dialog shows them unedited. |
| Keeps | What stays restricted, in `ink-3`, from `policy`. |
| Fingerprint | First 16 hex of `grant.fingerprint` in 4 groups. The fingerprint binds the fields in kernel rule 3 (10.1), so the approval is single use. |
| Checkbox | 16 px box, 1 px `ink-3` outline on Light (5.31 on `card-raised`). Dark uses `ink` at 60 percent for the outline (5.80 on `card-raised`). Label `sm` `ink`. Tick with `Space` or click. |
| Several denials | One dialog lists every `grant.adds` row. It grants all or none. The most sensitive row picks the variant. |
| Result | Allow: the call reruns with the grant, the card shows the badge "Allowed once" (`deny` text, 1 px outline) and the new outcome. Keep denied, `Esc`, `Enter`: same as the card button. |

State machine:

```text
 RUNNING --policy_denied, grant--> BLOCKED --Allow once...--> DIALOG --keep denied / Esc / Enter--> KEPT_DENIED
 RUNNING --policy_denied, no grant--> BLOCKED_FINAL                |
                                                                   +--approve (armed)--> RERUN --> DONE | FAILED | BLOCKED
 RUNNING --sandbox_failure--> SANDBOX_FAILED --Retry--> RUNNING (same policy, no path to allow)
```

### 10.4 Runner failure card (`SandboxFailure`)

```text
+-- [x] bash  ./scripts/sync.sh                               (x) Sandbox failed   [Raw] --+
|  The sandbox could not start, so the command did not run.                               |
|  Cause    No sandbox backend on this platform                                           |
|  Next     Use Linux 6.2 or newer (Landlock ABI 3), or macOS. Then retry.              |
|  ------------------------------------------------------------------------------------   |
|                                  [View diagnostics]  [Retry]  [Open recovery]           |
+-----------------------------------------------------------------------------------------+
```

| `error` | Cause copy | Next copy |
|---|---|---|
| `unavailable` | No sandbox backend on this platform | Linux: needs a kernel with Landlock ABI 3 or newer (Linux 6.2 and later) with Landlock enabled. macOS: Seatbelt (`sandbox-exec`) must be present. Then retry. |
| `policy_invalid` | The sandbox policy is invalid | Fix the path named in the diagnostics. Paths must be absolute, UTF-8 and without "..". |
| `runner_crashed` | The sandbox runner exited before the command started | Open diagnostics. If it repeats, open recovery. |

For a container, SSH or VM backend, `runner_crashed` means the provider could not report the command outcome. The card says to check whether the command ran and verify its effects before retrying. If that provider is `unavailable`, the next step is to check the provider and its connection.

| Rule | Spec |
|---|---|
| Text | The outcome message wraps in `base` weight 500 `err` (4.96 Light, 6.65 Dark on `card`). Cause and Next use the field grid. |
| Forbidden | No `Allow once`, no "run without sandbox", no "change policy" link, no `Mod+Enter` binding on this card. Card `decorate` and `replace` contributions cannot reach the footer. The host hides `tool.card.actions` contributions while the card is in this state. |
| View diagnostics | Expands the full `message`, backend and the policy JSON in `code`. |
| Retry | Reruns with the same policy. Disabled while a run streams on this branch. |
| Open recovery | Opens `/recovery` in the same tab. |

## 11. Keyboard map

`Mod+,` opens Settings. On a global page, `Esc` returns to the originating session after menus and text fields release it.

`Mod` is `Cmd` on macOS and `Ctrl` elsewhere. A keycap drawn in the interface shows the platform form: `⌘` on macOS and `Ctrl+` on other platforms, so `Mod+Enter` draws as `⌘↵` or `Ctrl+↵`. This document draws the macOS form. Reserved keys are handled before any plugin keymap and cannot be rebound.

Buttons omit shortcut keycaps when the primary pointer cannot hover. Keyboard shortcuts still work. With a coarse or non-hovering pointer, each prompt keeps a 44 by 44 px `···` button visible. Tap it for Copy, Details, Rewind and Show in tree. When more than one image is open, the image viewer shows previous and next buttons, a position counter and a Single and Compare switch.

| Key | Action | Reserved |
|---|---|---|
| `Esc` | Close the image viewer, close the top popover, return from turn details to session details, drop an edit, exit `Other` back to the question card, skip a focused question card, drop the `/btw` card, stop the run on the active branch or choose the safe answer in a security dialog | Yes |
| `←`, `→` | In the image viewer, show the previous or next image | Yes while the viewer is open |
| `←`, `→` | Run the previous or next action of a plugin stage | Yes when the stage accepts keys |
| `C` | Switch between cells and Wipe in a two-image plugin stage | Yes when the stage accepts keys |
| `Esc` `Esc` | Open the tree at the last prompt when the presses are within 400 ms, the draft is empty, no run is active, and no run was stopped by `Esc` in the last second | No |
| `↵`, `⌥↵` | In the composer: send, or steer a running turn (`↵` queues during a branch summary, and while an approval waits the first `↵` focuses `Deny and steer`). Queue the draft while a run works. On a focused question card: confirm the cursor option or submit selected options | No |
| `Tab` | Move focus between the composer and a pending Plan or Question card, or drill down into the selected directory with `/` in the Launchpad workspace path editor | No |
| `Up`, `Down` | In the composer: edit the last queued item, or step through your own prompts on this branch path (section 9.6) | No |
| `Up`, `Down`, `1` to `4`, `Space` | On a focused Question card: move the option cursor, pick or toggle options 1 to 4, or toggle the focused multi-select option. In the Launchpad workspace path editor: `Up` and `Down` move the candidate cursor, `Enter` confirms a selectable directory or drills down into a non-selectable ancestor | No |
| `Mod+Alt+S` | Toggle Safe mode | Yes |
| `Mod+Enter` | Approve in an armed security dialog or focused approval card, implement an armed pending Plan card, or send in the composer | Yes in security dialogs |
| `Mod+C` | Copy the selected canvas text or the native selection in an input | Yes, host owned |
| `Shift+Click` | Extend the current canvas text selection | No |
| Double-click | Select the word under the pointer in the stream | No |
| Triple-click | Select a visual line in the stream | No |
| `Mod+K` | Command palette | No |
| `Mod+P` | Session switcher | No |
| `Mod+Shift+B`, `Mod+Shift+T` | Open the session tree | No |
| `Mod+B` | Toggle the Run Rail or its overlay drawer. | No |
| `Mod+Alt+B` | Toggle Right Stage | No |
| `Mod+Up`, `Mod+Down` | Previous or next user turn. Follow that turn in the open Details drawer | No |
| `End` | Jump to latest | No |
| `Mod+Z` | Activate the visible file-revert or navigation Undo, or the six-second plugin Undo outside text editing | No |
| `z` | Rewind to before the focused prompt, roll back files to before the focused step, or in `Changes` revert the focused hunk or file | No |
| `r` | Toggle Raw on the focused tool card, or in `Changes` review the changes | Yes, host owned |
| `i` | Open Details for the focused prompt or step outside text input | Yes, host owned |
| `j`, `k` | In turn details, focus the next or previous step | No |
| `↵`, `e`, `c` | In turn details, toggle the focused step, toggle all steps, or copy the focused step output | No |
| `n`, `p` | In `Changes`: focus the next or previous review finding | No |
| `↵`, `⌫` | In `Changes` on a focused finding: steer it into the Deck, or dismiss it | No |

In a focused collection, `↑` and `↓` move focus, `Enter` opens the row, and `/` focuses search.
`/` works before a collection has focus. It prefers the search field in the section of the focused collection, then one in the section or column of any collection. `↑` and `↓` skip headings and waiting rows. A click on a stage gives it the arrow keys.
The row checkbox, Space and `Mod+Click` toggle batch selection. `Shift+Click` selects a range without headings and waiting rows, and a plain click opens the row. The batch bar shows the selection count and a clear button, and moves actions that do not fit into a More menu.
Changing filters or a successful batch `invoke` clears it. Local state actions, cancelled or failed invocations, group folds and refreshes preserve it. Other batch actions, including `run`, clear it on activation.
Batch actions receive the selected keys in `$item.keys`.
In a picker, `/` focuses search, `↑` and `↓` move the highlight, and Enter picks the highlighted row.
Escape closes the picker and returns focus to its trigger. Composition suspends search and selection.
Escape can close the drawer, clear search or batch selection, and return to the list from details. Escape turns an active batch local switch off before clearing the selection. A control with a selected expression counts as active only while it shows as selected.

| Tree key | Action |
|---|---|
| `↑`, `↓` | Select the previous or next row |
| `←`, `→` | Fold or expand a side line, or move to the previous or next fork |
| `Home`, `End` | Select the first row or the current head |
| `Tab`, `Shift+Tab` | Cycle the filters forward or back |
| `Enter` | Rewind or switch to the selection, or close at the current head |
| `Mod+Enter` | Navigate on a new named branch |
| `Space` | Open turn details when the search is empty |
| `Mod+L` | Edit the bookmark. Enter saves, Esc cancels, and saving an empty label removes it |
| `Esc` | Clear the search or close the tree |

| Team key | Action |
|---|---|
| `Enter` | Send a post, start the team from the Launchpad, or confirm the focused question option |
| `Esc` | Close the open menu or clear a reply binding. It never leaves team mode |
| `Tab` | Move between the composer and the latest unanswered question |
| `Up`, `Down` | In the composer: step through your own posts in this team |
| `Up`, `Down`, `1` to `4`, `Space` | Move the question cursor and choose or toggle options |
| `End` | Return to the latest post |
| `Mod+Alt+B` | Open the Team drawer or close it |
| `Mod+Enter` | Apply the patch and retire a member in the retirement confirmation |
| `Esc Esc`, `z`, `Mod+Z`, `Mod+Shift+B`, `Mod+Shift+T`, `Mod+Up`, `Mod+Down` | Inactive on the Team canvas. In the composer, `Mod+Z` undoes text editing. On the canvas it can activate a visible `Undo` toast |

The Deck menus and completion popovers take pointer input where they cover the composer. While completion is open, the composer keeps keyboard focus and accepts text and IME input.

When the soft keyboard opens, the Topbar stays at the top of the visible area and the Deck rests 10 px above the keyboard. The Launchpad recenters, and menus, dialogs and drawers use the visible bounds. A stream following the end keeps its latest line above the Deck as the keyboard opens and closes. On iOS, focusing an input keeps the current zoom. A pinch zoom keeps the workspace layout fixed.

Plugin bindings that collide with a reserved key are dropped at load with a `keybinding_conflict` diagnostic naming both sources.

## 12. Surface index

- [Slot fallback strip](#83-slot-error-boundary)
- [Controlled file rollback and conflict dialog](#15-controlled-file-rollback-and-conflict-dialog)

## 13. Security dialogs and workspace plugin trust

Both security dialogs (workspace plugin trust in section 13.1 and sandbox allow once in section 10.3), plus the 3-line irreversible diff revert confirmation (`Revert <path>?` / `This cannot be undone.` / `Cancel` / `Revert ⌘↵`), are Ring 0 dialogs. They follow one contract so a user learns it once.

| Rule | Spec |
|---|---|
| Layer | Top layer together with the host islands (section 8.1). The `scrim` covers the whole viewport and the islands stay above it, so the host menu button stays clickable for Safe mode and Recovery. Nothing a plugin draws can sit above the dialog. |
| Plugin iframes | On open, every `surface` iframe is hidden (`display: none`, not just covered) and its slot shows the placeholder "Paused while a security dialog is open" (`xs`, `ink-3` on `card`). Its `MessagePort` queue is held, not delivered, and is bounded at 64 messages per instance. On overflow the host drops the oldest messages and marks the instance as overflowed. On close, iframes are shown again and the held messages are delivered in order. An overflowed instance first receives one `{"kind": "resync"}` message so it reloads its state from `$doc` instead of trusting a partial stream. |
| Plugin input | Plugin keybindings, `ViewSpec` actions are suspended while open. Host reserved keys still work. |
| Surface | `float`, radius 14, a `HAIRLINE` `line2` border and a shadow with 6 px offset and 20 px blur. Width is at most 560 px with a viewport margin. The body scrolls within its 24 px padding while the title and footer stay fixed. |
| Title | `Title` (16/24), weight 500, `ink`. |
| Field grid | Two columns. Label column 96 px, `sm` (12/18) `ink-3`. Value column mono `sm` `ink`, middle truncated with the full value in a tooltip and in Copy. Row height 24 px, row gap 1u. |
| Footer | Right aligned buttons, 28 px high with radius 8, gap 2u and `base` weight 500. Footer top margin 6u. The safe button is on the left of the pair and holds default focus. |
| Arm delay | The approving button is disabled for 500 ms after open (1500 ms for a protected read, 10.3) and shows a left to right fill sweep of `progress` at 24 percent alpha over the same time. Under `prefers-reduced-motion` the sweep is replaced by the label "Ready in 0.5 s" counting down, the delay stays. |
| Keys | `Esc` and `Enter` (on the default button or anywhere outside the approving button) choose the safe answer. `Enter` or `Space` on the focused approving button does not approve. When a fine pointer is active and the approving button omits its keycap, it shows the inline hint "Press ⌘↵ to confirm" (`xs`, `ink-2`, under the button) for 2 s. Only a pointer click on the armed approving button or `Mod+Enter` after arming approves. Key repeat events are ignored. |
| Focus | Focus is trapped inside the dialog. Tab order follows reading order. On close, focus returns to the element that opened the dialog, or to the transcript if that element is gone. |
| Queue | One dialog at a time. Further requests queue and the title row shows "1 of 3" (`xs`, `ink-3`, right aligned). There is no "apply to all" button in either dialog. |

### 13.1 Workspace plugin trust modal

#### When it opens

| Trigger | Result |
|---|---|
| A `.vf/` plugin declares Tier B (`entry = "plugin.js"`) or Tier C1 (`run = [...]` or `[[cli_tool]]`) and `(workspace, plugin_id, content_hash)` is not in the trust table | Plugin loads in read-only preview. Modal variant "New plugin". |
| The plugin id is trusted for this workspace but its `content_hash` changed | Plugin loads in read-only preview. The old hash is not used either. Modal variant "Changed plugin". |
| Tier A only (`[[rule]]`, `[[command]]`, `[[view]]`) | No modal. |

Read-only preview shows static `ViewSpec` contributions. Registered project key bindings and slash commands use the active content hash. The host clears them when their registration loses trust, is disabled or is removed. The host also clears them in Safe mode. No process or MCP server starts in preview.

Opening policy: the modal opens on its own once, at session load, for each pending `(plugin_id, content_hash)`. It never opens while a text input has focus and a non empty draft. In that case, and after `Keep read-only preview`, the request stays in the host menu (section 8.2, group "Needs trust") and opens from there. A hash change during a running session (for example the agent edits `.vf/plugins/*`) does not open the modal mid run. It updates the host menu and its dot only.

#### Layout

```text
                      scrim over the whole viewport (host islands stay above)
   +-- Trust this plugin? -------------------------------------------- 1 of 2 --+
   |                                                                            |
   |  repo.check                                                                |
   |  .vf/plugins/repo-check/plugin.toml                                        |
   |  [Project command]  [tools] [hooks] [views]                       |
   |                                                                            |
   |  Fingerprint  sha256 3f9a 1c2b 7e40 d1aa                         [Copy]    |
   |                                                                            |
   |  Permissions                                                               |
   |  [!] Runs      ./tools/check.sh --json                        high          |
   |  [!] Rewrites  prepare_tool_args                              elevated     |
   |  [.] Adds      repo_check                                                  |
   |  [.] Renders   render.tool:edit                                            |
   |  Runs inside the OS sandbox. Workspace write. Network off.                 |
   |                                                                            |
   |  Trust applies to this workspace and this exact content.                   |
   |  Any change to the plugin files asks again.                                |
   |                                                                            |
   |                          [ Keep read-only preview ]   [ Trust this hash  ⌘↵ ]
   +----------------------------------------------------------------------------+
```

Changed plugin variant inserts a callout under the identity block and changes the title:

```text
   +-- Plugin changed. Trust the new version? -------------------------------+
   |  repo.check                                                             |
   |  ...                                                                    |
   |  | Changed since you trusted it                                         |
   |  | Trusted     sha256 71be 04d9 aa03 5c11   on 2026-11-30              |
   |  | Now         sha256 3f9a 1c2b 7e40 d1aa                              |
   |  | Adds        network on                                    high       |
   |  | Removes     tool repo_fix                                            |
   |  ...                                                                    |
```

#### Parts

| Part | Spec |
|---|---|
| Title | New: "Trust this plugin?" Changed: "Plugin changed. Trust the new version?" |
| Plugin id | Mono `base` (13/20) weight 500 `ink`. Never truncated. Wraps if longer than the dialog. |
| Manifest path | `sm` `ink-3`, relative to the workspace root. |
| Plugin type badge | Height 20 px, radius 10, padding 2u on each side and `xs` (11/16) weight 500. "JS worker", "Declarative" and "Global service" use `sep` and `ink`. "Project command" uses `warn` for the outline and text. |
| Capability badges | Show one pill per enabled category in kernel order `commands`, `tools`, `hooks`, `views`, `state`, `services`, `network`, `documents`, `records`, `backend tasks`. Pill 20 px, padding 0 1.5u, `xs` weight 500, `well` fill and `ink` text. Permission rows show risk. The sandbox line shows the effective policy. Gap 1u, wraps. |
| Fingerprint | Label "Fingerprint". Value "sha256 " plus the first 16 hex digits of `content_hash` in 4 groups of 4, lower case, mono `sm`. `[Copy]` is a 24 px ghost icon button that copies the full 64 digit hash and shows "Copied" for 1.5 s. Tooltip shows the full hash. |
| Changed callout | `well` fill, `radius-block`, 2 px left rule `warn`, padding 2u 3u. Heading "Changed since you trusted it" `sm` weight 500 `warn` (4.34 Light, 9.78 Dark on `well`, below 4.5 in Light, see 3.5). Rows use the field grid. `Trusted` shows the previous 16 digit fingerprint and trust date. `Adds` and `Removes` list the capability and permission diff from the reload handshake (stage 2). `Adds` values in `ink` with the risk tag, `Removes` values in `ink-3`. With no permission change the callout says "Same permissions. Only the content changed." |
| Permissions | Section label "Permissions" `sm` weight 500 `ink`. One row per manifest entry, 28 px, icon column 16 px, verb column 72 px (`sm` `ink-3`), detail in mono `sm` `ink`, risk tag right aligned. Sorted high, then elevated, then plain. Show at most 8 rows. More collapse behind "Show 5 more" (`sm`, `ink`). |
| Risk tag | `high`: icon `[!]` and word in `err`. `elevated`: icon `[!]` and word in `warn`. Plain rows show an `ink-3` dot and no word. Color is never the only signal: the word is always present for high and elevated. |
| Sandbox line | One `sm` `ink-3` line under the rows, from the effective `SandboxPolicy` for Tier C1 and the worker caps for Tier B: "Runs inside the OS sandbox. Workspace write. Network off." or "Runs in a JS worker. 64 MB memory, 2 s per call." with the real values from the worker caps, never hardcoded in the client |
| Scope note | `sm` `ink-3`. Fixed copy as in the layout. Trust applies to one workspace, plugin ID and content hash (`workspace`, `plugin_id`, `content_hash`). |
| Buttons | The safe action "Keep read-only preview" uses `Secondary` with a `line2` outline. "Trust this hash" uses `Primary` and shows the shortcut at 70 percent alpha. The arm delay is 500 ms. |

The kernel maps each contribution to a permission row.

| Manifest entry | Verb | Risk |
|---|---|---|
| Command carrier or CLI tool | Runs | high |
| `driver` | Drives | high |
| JavaScript worker or isolated browser surface | Runs | elevated |
| `prepare_tool_args` or `pre_request` | Rewrites | elevated |
| `tool_guard` or `pre_tool` | Votes on | elevated |
| Slash command or worker tool | Adds | plain |
| Other hooks | Hooks | plain |
| Branch and session state | Stores | plain |
| View slot | Renders | plain |
| Service | Runs | elevated for JavaScript, high for a native command |
| Declared network endpoints | Connects to | elevated |
| Raw sockets | Connects to | high |
| Device control tool | Controls | high |
| Record streams | Records | plain |
| Local image task | Uses the local image service | high |

The service row replaces its carrier row and names its entry or command. Use "in the background while this workspace is open", "in the background while the harness is running" for a global plugin, or "in the background after its first use".

List every endpoint. For raw sockets, say "any address on the network and the internet". The sandbox line uses "Network off.", "Network only to the addresses above." or "Network unrestricted.". Device rows say "devices with <tool>" and append ", asks every time for <domains>" for declared confirmation domains. A record row says "<streams> for <N> days, up to <M> MB".

#### Outcomes

| Action | Result |
|---|---|
| Trust this hash | The host runs the 4 stage `plugin_reload` with the pending trust attached. The trust entry `(workspace, plugin_id, content_hash)` is written in the same transaction as the stage 4 swap and never earlier. A reload that fails or is cancelled leaves no trust entry. The host menu shows the plugin as healthy, or as rolled back if reload fails (section 8.4). The dialog closes or advances to the next queued plugin. |
| Keep read-only preview, `Esc`, `Enter` | Nothing is written. The plugin stays in preview for this session. The capsule keeps "Needs trust". The modal does not reopen on its own in this session. |
| Click on the scrim | Ignored. A security dialog never closes from a stray click. |

States: Default, Arming (approving button disabled with sweep), Armed, Applying (approving button shows a 12 px spinner and "Trusting", both buttons disabled, `Esc` still closes and cancels the reload), Error (reload stage error appears as an `err` line above the footer with the failed stage, no trust entry is written, the plugin stays in read-only preview, the footer offers "Close" and "Retry", and the capsule keeps Needs trust). `Esc` during Applying cancels the reload before stage 4, so it can never leave a persisted trust entry.

## 15. Controlled file rollback and conflict dialog

### 15.1 What can roll back

The kernel captures a before image and an after image for every `exec` of class `fs_write` (`edit`, `write`). It does not capture them for `shell`, `plugin` or `mcp` calls. A rollback restores files from these images only.

A rollback has a range: an anchor node and a tip node on one path. It restores every file that `fs_write` calls in the range changed to its state at the anchor. For each file:

| Image | Meaning |
|---|---|
| `before` | The before image of the earliest call in the range that touched the file. The restore target. Absent when a call in the range created the file. |
| `after` | The after image of the latest call in the range that touched the file. What the agent left. Absent when a call in the range deleted the file. |
| `current` | The file on disk, hashed by the kernel at preflight. Absent when the file does not exist now. |

| Change | Meaning | Restore means |
|---|---|---|
| `modified` | Existed before and after | Write the before content |
| `added` | Created in the range | Delete the file |
| `deleted` | Deleted in the range | Recreate the file with the before content |

| Status | Condition | Default choice |
|---|---|---|
| `clean` | `current` equals `after`, and every call after the first in the range found the file as the previous call left it | Restore before |
| `conflict` | Any other case with a before image (15.4 conflict kinds) | Keep current |
| `already_restored` | `current` equals `before` | None. Listed folded as "2 already match". |
| `no_saved_copy` | The before image is missing (capture failed or the file exceeded the capture limit) | Keep current, locked |

| Conflict kind | Condition | Shown as |
|---|---|---|
| `edited_after` | The file changed on disk after the last call in the range | "Changed after step 7" |
| `edited_between` | Between two calls in the range the file changed outside them | "Changed between steps 3 and 5" |
| `recreated` | `deleted` in the range, but the file exists now | "Created again after step 7" |
| `removed` | `modified` or `added`, but the file is gone now | "Deleted after step 7" |

Scope. A rollback touches only paths inside the normalized `workspace_root` of the session. An `fs_write` call that wrote outside it (after an allow once grant, section 10.3) is listed under `untracked` and never touched. A path under `default_denied_read_paths` is never read for compare and never written.

The kernel computes the plan. The client renders it and never classifies files itself.

### 15.2 Triggers

| Trigger | Range |
|---|---|
| Roll back in the header of a successful built-in edit or write | The call's parent through the active head. |
| Roll back files in a turn's file summary | The turn's user message through its last committed step. |
| `z` with a step focused | Same as above for that node. |
| **Restore files** in the session tree | From the common ancestor to the current head. The tree shows the preview and opens the comparison drawer for conflicts. |
| Command palette "Roll back files" | Uses the focused node, or asks for a node with the tree focused. |

Every trigger opens the preflight first. No trigger writes a file.

Blocked states. While any run of any session with the same normalized `workspace_root` is `running` or `parked`, the entries stay visible, disabled, with the tooltip "Stop the run first. A running tool can write the same files." A parked run counts because its approval can start a write at any time. When the range has no `fs_write` call, entries are hidden on that node and the toast shows no action.

### 15.3 Rollback dialog

The dialog is a Ring 0 security dialog and follows section 13 in full: scrim over the whole viewport under the host islands, iframes hidden, plugin input suspended, safe default focus, arm delay 500 ms, `Mod+Enter` only, no scrim close, focus trap and return. It writes to disk, so it gets the same protection as the other approvals.

Two sizes. Without conflicts it is the 560 px dialog. With at least one conflict it opens as the compare drawer (15.4).

```text
   +-- Roll back files? -------------------------------------------------------+
   |  Restore 4 files to how they were before step 3.                          |
   |                                                                           |
   |  Range        6 steps, "Add a retry with backoff" to HEAD                 |
   |  Restore      2 modified   1 added (delete)   1 deleted (recreate)        |
   |  Conflicts    none                                                        |
   |                                                                           |
   |  [x] M  src/net.rs                          +12 -40   Restore before      |
   |  [x] M  src/lib.rs                           +1 -3    Restore before      |
   |  [x] A  src/retry.rs                        -58       Delete              |
   |  [x] D  tests/old_net.rs                    +31       Recreate            |
   |  > 2 already match                                                        |
   |  (!) 1 file changed by commands is not restored.                          |
   |                                                                           |
   |  What happens                                                             |
   |  Writes 4 files. Saves each file it overwrites first.                     |
   |  The conversation stays. The 6 steps are marked Files rolled back.        |
   |  Every branch shares this folder and sees these files.                    |
   |  The agent is told about this rollback in its next turn.                  |
   |                                                                           |
   |                                     [ Cancel ]   [ Roll back 4 files  ⌘↵ ] |
   +---------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Title | "Roll back files?". Queue counter as in section 13. |
| Lead | `base` `ink`: "Restore N files to how they were before step K." K is the step index of the anchor child in the transcript. |
| Field grid | Section 13 grid. All fields stack when any value needs the full width. `Range`: step count and the summary of the first and last node. `Restore`: counts by change, with the word for what restore does. `Conflicts`: "none", or "2 files changed outside these steps" in `warn` (on `float`). |
| Not restored | When the range has calls the rollback cannot undo (shell, plugin and MCP calls), one line below the file list: a 14 px `warn` warning icon and "N files changed by commands are not restored." It is the only sentence about them. |
| File list | Rows 28 px. Checkbox 16 px (outline rule of section 10.3: `ink-3` on Light at 5.31, `ink` at 60 percent on Dark at 5.80). Change letter `M`, `A` or `D` in mono `xs` weight 500 `ink-3` in a 16 px column. Path mono `sm` `ink`, middle truncated. Diff stat mono `xs`: added count in `diff-add-ink` (6.42 Light, 7.05 Dark), removed count in `diff-del-ink` (6.04 Light, 6.05 Dark), both on `float`. Action word right aligned `sm` `ink-3`: "Restore before", "Delete", "Recreate", or "Keep current" when unchecked. Click on a row opens its diff inline below the row (unified `diff` primitive, current to before, max 240 px with scroll). |
| Locked rows | `no_saved_copy`: checkbox disabled and unchecked, action word "No saved copy" with an info icon, tooltip "This file was not captured, so it cannot be restored." |
| Folded rows | `already_restored` rows fold to "> N already match", `sm` `ink-3`. They need no write. |
| Many files | Above 200 rows the list virtualizes. The body scrolls, the title and footer stay fixed (section 13). |
| What happens | Section label `sm` weight 500 `ink`. Lines `sm` `ink`, built from the plan. Sentences wrap to the available width and are chosen by condition (15.6). |
| Buttons | "Cancel" uses `Secondary` with centered text. Approving: "Roll back N files", or for a rewind "Rewind" or "Roll back files" after the switch, `accent-fill` fill, with "⌘↵" at 70 percent alpha. N follows the checked rows. With N = 0 the button is disabled and reads "Nothing to roll back". |

### 15.4 Compare drawer (with conflicts)

```text
   +-- Roll back files?  2 conflicts ------------------------------------------------------------ 1 of 1 --+
   |  Restore 3 files to how they were before step 3.  2 files changed outside these steps.               |
   +--------------------------------+---------------------------------------------------------------------+
   | CONFLICTS                      |  src/net.rs                                    Changed after step 7  |
   | (!) M src/net.rs        Keep   |  Before  step 3   1.8 KB  a41d0c9e  |  After  step 7  2.4 KB  71be04d9 |
   | (!) A src/retry.rs      Keep   |  Now on disk  2.5 KB  3f9a1c2b, changed 2 min ago                     |
   | READY                          |                                                                      |
   | [x] M src/lib.rs     Restore   |  [ If restored ] [ Since the agent ] [ Agent's change ]               |
   | [x] D tests/old.rs  Recreate   |  ------------------------------------------------------------------  |
   | > 2 already match              |   41   fn fetch(url: &str) -> Result<Body> {                          |
   |                                |   42 - let timeout = Duration::from_secs(5)                          |
   |                                |   43 - with_retry(3, || get(url, timeout))                           |
   |                                |   42 + get(url)                                                      |
   |                                |                                                                      |
   |                                |  (o) Keep current      Leave the file as it is now.                  |
   |                                |  ( ) Restore before    Overwrite with the step 3 version.            |
   |                                |                        The current version is saved first.           |
   +--------------------------------+---------------------------------------------------------------------+
   |  What happens  Writes 3 files. Keeps 1. Saves each overwritten file first.  [Details]                 |
   |                                                              [ Cancel ]   [ Roll back 3 files  ⌘↵ ]   |
   +------------------------------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Surface | Same layer, scrim, padding and rules as section 13. Width min(1040, viewport width - 32). Height viewport height - 56 - 2 x 32. Title row and footer fixed. |
| Header | Title "Roll back files?" plus "2 conflicts" in `sm` weight 500 `warn`. Lead line as in 15.3 with the conflict sentence in `warn`. |
| File list | Left column 280 px, `card` fill, right 1 px `sep`. Groups "CONFLICTS" first, then "READY", then folded "already match" and "No saved copy". Group labels as in 14.3. Rows 28 px: conflict rows carry a `warn` triangle and the choice word ("Keep" or "Restore") right aligned in `sm` `ink-3` (4.94 Light, 5.13 Dark on `card`). Selected row `bubble` fill with `ink` text. Ready rows keep the checkbox of 15.3. |
| Compare pane | The right side uses the dialog’s `float` with padding 3u. The file list uses a `well` overlay on that same surface. File path mono `base` weight 500 with the conflict kind right aligned in `sm` `warn`. |
| Versions row | Three chips, 24 px capsules, `well` fill, `ink` text (15.28 Light, 16.83 Dark): "Before step K", "After step M", "Now on disk", each with size and the first 8 hex of the content hash in mono `xs`. An absent image reads "None" ("Now on disk  None" for a deleted file). Click on a chip copies its full hash. |
| Diff tabs | `tabs` primitive. "If restored": `current` to `before`, the exact change the rollback writes. Default tab. "Since the agent": `after` to `current`, what changed outside the steps. "Agent's change": `before` to `after`, what the steps did. Each is the unified `diff` primitive. Side by side is not used in the drawer. |
| Limits | Text diff for files up to 2 MB and 20,000 lines. Larger or binary files show "No text compare for this file." with the three sizes and hashes only. The choice still works. |
| Choice | Radio group under the diff, 28 px rows, 16 px radio with the outline rule of the checkbox. Label `base` weight 500 `ink`, consequence `sm` `ink-3` (on `float`). The two options are in 15.5. |
| Summary bar | Footer left: "What happens" plus one sentence with the counts. `Details` expands the full 15.6 sentence list above the footer (160 ms). |
| Narrow | Under 900 px viewport the drawer fills the width minus 32 px. The file list takes the full width. Selecting a file replaces the list with the compare pane and a `Back` ghost button. |
| Arm | The approving button arms 500 ms after open. Changing a choice does not re-arm it, because every overwrite is saved (15.5) and the kernel checks the choices against the plan on apply (15.6). |

### 15.5 Choices per file

Every file has exactly two choices.

| Choice | Wire value | Effect on disk | Can be undone |
|---|---|---|---|
| Keep current | `keep_current` | Nothing. | Nothing to undo. |
| Restore before | `restore_before` | Writes the before content, deletes an `added` file, or recreates a `deleted` file. The kernel first stores the current content (when it exists) as a blob in the rollback record. | Yes. `Undo rollback` on the record (15.6) restores the saved current content. |

The rollback record keeps the reviewed version and any distinct version displaced by an atomic edit during rollback. The branch snapshot exposes hashes for downloading those copies.

### 15.6 Apply, result and the record

Preflight is a read. It holds the plan in harness memory for 10 minutes and returns `plan_fp`, which binds `session_uid`, `branch_id`, `anchor_node_id`, `tip_node_id`, the branch `head_node_id` at preflight, and for every file the path with its `before`, `after` and preflight `current` hashes and recorded permission bits. A plan is consumed by its first apply. An expired or unknown plan is refused with `plan_expired` and the dialog offers "Check again".

Apply runs these steps in the kernel:

1. It checks `plan_fp` and consumes the plan. It refuses the apply with `plan_mismatch` when a choice names a path outside the plan, when a `no_saved_copy` file has `restore_before`, or when the branch head moved since preflight.
2. For each `restore_before` file it reads the file on disk and compares its hash and known permission bits with the preflight `current` image. A mismatch gets the outcome `stale`. When an existing file matches, the kernel saves its content and permission bits for undo.
3. In one `BEGIN IMMEDIATE` transaction it checks for runs in the same workspace, an ancestor workspace or a nested workspace and for active writes to the same absolute path or inode (else `run_active`). It inserts the `file_rollback` node with the current `head_node_id` as its parent, moves the branch head to it with `cas_head`, and inserts one `file_rollback_file` row per planned file: `intent` for files to write, final rows for `kept` and `stale`. It emits `NodeCommitted` and `BranchMoved`, the same way `record_config` does. While a workspace has `intent` rows, the kernel refuses prompts in overlapping workspaces and tracked writes to an intent's target or inode with `rollback_active`. A refused tracked write fails only its own tool call. A retry checks the target its call recorded before it starts a run.
4. Outside the transaction, the kernel settles each `intent` while holding the same per-file lock used by tracked tool writes from before-image capture through after-image storage. The kernel acquires locks in key order for the canonical absolute entry path and, on Unix, the device and inode of an existing entry. The path key names an entry the way its volume does. On macOS it takes the decomposed Unicode form, so composed and decomposed spellings of a name share a lock at any depth before any part of the path exists. On a case-insensitive volume it also folds case, so `Foo.txt` and `foo.txt` share a lock. The rollback plan treats such spellings as one file. It checks the keys again after locking and starts over if it needs a new key. POSIX `flock` waits outside the Tokio blocking pool. Lock files live under `file-locks/` beside the harness database. The kernel opens the parent and target with `O_NOFOLLOW` and rejects symlinks. It checks the live image again under the lock before any change. It restores the saved permission bits and uses `0600` for older images without recorded permissions.
   - Creation uses macOS `RENAME_EXCL` or Linux `RENAME_NOREPLACE`. A concurrent creation stays at the target and the rollback reports a conflict.
   - Overwrite uses macOS `RENAME_SWAP` or Linux `RENAME_EXCHANGE` to exchange the staged and target entries. Deletion moves the target to an unused staging name with a no-replace rename. The kernel hashes what the operation actually displaced. If it differs from the reviewed image, the kernel saves the bytes and permission bits in the record before trying to restore the displaced entry. A deleted entry returns only if the target is still absent. An exchanged entry swaps back only while the target matches the staged image. If a further replacement races with that swap, the record also keeps the newly displaced image.
   - Before and after each successful rename, the kernel walks the parent path from the workspace directory using no-follow opens. It verifies the device and inode of the workspace and the parent against their identities when it opened them. If the check fails before the first rename, the kernel skips the rename and cleans up the staged restore. If it fails after a rename, the outcome reports that rollback may have changed the opened directory and names the recovery entry when one remains there.
   - The kernel reports a conflict if the filesystem lacks the required atomic rename, or if a different version takes part in the operation. If it cannot capture or store a displaced entry, it leaves that entry under the staging name and reports the name. It records settled outcomes and emits `FileRollbackSettled`.
5. Startup recovery (`recover_dead_runs`) sets `intent` rows of a dead owner to `unknown` in the same transaction that recovers its runs. The record card shows them as "unknown after a crash".

The atomic operations cover edits that save by renaming directory entries. Each rename is atomic relative to the opened directory descriptor. POSIX cannot make the rename and the workspace path check one atomic operation. A directory can move between verification and rename, or after the final check. POSIX also supplies no content compare-and-swap for external processes that modify an open inode with unsynchronized in-place truncation or writes. Such writes can race with the reads used for capture and checking. Rollback replaces or removes the selected directory entry. Other hard links keep referring to the original inode.

The record moves the head forward by one node, the same as a config record. It never moves the head back, never removes nodes and never starts a run.

The `file_rollback` node renders as a host card in the transcript. The rollback record uses the same card frame as a tool result. Its header shows the outcome, step and time. The body lists one file per row with its outcome and wraps any recovery details below that row. Undo rollback and Save replaced version as remain in the footer and wrap as the available space narrows.

```text
+-- (o) Files rolled back  to before step 3 --------------------------- 12:04 ---+
|  Restored 3   Kept 1   Not tracked 1                                           |
|  M src/net.rs   restored      A src/retry.rs   kept (changed after step 7)     |
|  D tests/old.rs recreated                                                      |
|                               [Undo rollback]  [Save replaced version as] [...]|
+--------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Capsule | Done: `(o)` in `ok`, word "Files rolled back". Partial (any `stale`, `failed` or unknown row): `(!)` in `warn`, word "Partly rolled back". |
| Rows | One per file with its outcome word: `restored`, `deleted`, `recreated`, `kept`, `stale` after a precheck shows that rollback left the file untouched. A `stale` result with an error shows the write conflict and the full recovery detail (`warn`), including any staged filename. A `failed` row shows the error (`err`), `unknown after a crash` (`warn`). Rows come from `file_rollback_file`, which the snapshot carries for each record node. |
| Undo rollback | Opens the same dialog with the reverse plan from the undo preflight: target is the saved current content, `after` is the restored content, `current` is hashed again. Conflicts are detected the same way. Undo appends its own `file_rollback` node. Imported records offer their saved versions for download. |
| Save replaced version as | Lists the pre-rollback version from `saved_blob_hash` and every version in `preserved`. Each version has its own label, short hash and download action using `GET /blob/{hash}`. The `preserved` list also carries the captured permission bits. |
| Steps in the range | Their tool cards gain the badge "Files rolled back" (`badge`, tone `muted`) that links to the record. The steps, their results and the tree do not change. |
| Model | The projector sends the record to the model as one short text block in the next request: the range and each file with its outcome. It is never sent while a run streams, because rollback is blocked during a run. |
| Toast | "Rolling back files" while settlement is pending. After settlement, "3 files rolled back" offers `Undo` for 6 s. A partial outcome offers `View` to open the record and check the details. |

"What happens" sentences (15.3 and 15.4), each shown only when its condition holds:

| Condition | Sentence |
|---|---|
| Always | "Writes N files. Saves each file it overwrites first." |
| Any `keep_current` | "Keeps N files as they are now." |
| Always | "The conversation stays. The K steps are marked Files rolled back." |
| Always | "Every branch shares this folder and sees these files." |
| Any not tracked call | "The shell command above is not undone." or "These N calls are not undone." |
| Any `added` restored | "N files created in these steps are deleted." |
| Always | "The agent is told about this rollback in its next turn." |

### 15.7 States

```text
 IDLE --trigger--> PREFLIGHT --plan--> DIALOG --cancel / Esc / Enter--> IDLE
                        |                 |
                        | error           +--approve (armed)--> APPLYING --> DONE | PARTIAL
                        v                                          |
                   PREFLIGHT_FAILED                                +--Esc--> refused, apply is not cancellable
```

| State | Spec |
|---|---|
| Preflight | Spinner chip in the tool card or tree row: "Checking files". Under 300 ms no chip shows. The dialog opens when the plan arrives. |
| Preflight failed | Toast in `err`: "Could not check the files: <message>." with `Retry`. |
| Plan refused | `plan_expired`, `plan_mismatch`, `run_active` or `rollback_active` on apply: the dialog stays open, shows the reason as an `err` line above the footer and offers "Check again", which runs a new preflight. Nothing was written. |
| Applying | Approving button shows a 12 px spinner and "Rolling back", both buttons disabled. `Esc` does nothing. Writes are short and each file is atomic, so a half cancelled apply is never offered. |
| Done, Partial | Dialog closes. Focus goes to the record card. |

A preflight blocked by running work can open a read-only review listing each blocking run's session, branch, run ID and epoch. Close dismisses the review. Check again requests a new preflight. The review cannot write files.

### 15.8 Data contract

```json
{"kind": "file_rollback_plan",
 "plan_id": "rbp_7c1e90ab", "plan_fp": "c2d40e81a7f93b55",
 "range": {"anchor_node_id": 812, "tip_node_id": 845, "steps": 6, "first_step": 3},
 "files": [
   {"path": "src/net.rs", "change": "modified", "status": "conflict", "conflict": "edited_after",
    "default_choice": "keep_current", "call_node_ids": [815, 830], "binary": false,
    "before": {"hash": "a41d0c9e...", "bytes": 1843, "lines": 61},
    "after": {"hash": "71be04d9...", "bytes": 2410, "lines": 79},
    "current": {"hash": "3f9a1c2b...", "bytes": 2502, "lines": 82, "modified_ms": 1796940000000}},
   {"path": "src/retry.rs", "change": "added", "status": "clean", "default_choice": "restore_before",
    "call_node_ids": [818], "binary": false, "before": null,
    "after": {"hash": "0b8e...", "bytes": 1520, "lines": 58},
    "current": {"hash": "0b8e...", "bytes": 1520, "lines": 58, "modified_ms": 1796939000000}}],
 "untracked": [{"call_node_id": 820, "tool": "bash", "summary": "cargo fmt"}],
 "blocked": null}
```

| Field | Values |
|---|---|
| `change` | `modified`, `added`, `deleted` |
| `status` | `clean`, `conflict`, `already_restored`, `no_saved_copy` |
| `conflict` | `edited_after`, `edited_between`, `recreated`, `removed`. Present only when `status` is `conflict`. |
| `default_choice` | `restore_before` or `keep_current`. Absent for `already_restored`. |
| `before`, `after`, `current` | Image summary or null when the file does not exist in that version. |
| `blocked` | Null, `run_active` or `no_tracked_files`. When set, `files` is empty and no dialog opens. |
| `blockers` | The runs behind `run_active`, ordered by run ID. Each entry has `addr` (`session` and `branch`), `run_id` and `epoch`. Absent when nothing blocks. The apply step checks again and cancels none of them. |

Reads are HTTP queries. They write nothing to `op_receipt` or `change_log`.

| Read route | Query | Result |
|---|---|---|
| `GET /v1/sessions/{session}/branches/{branch}/rollback/preflight` | `anchor`, `tip` (node ids) | The plan above. |
| `GET /v1/sessions/{session}/branches/{branch}/rollback/diff` | `plan`, `path`, `from`, `to` (each `before`, `after` or `current`) | An object with `lines` for the compare pane, or `{"too_large": true}`. |
| `GET /v1/sessions/{session}/branches/{branch}/rollback/undo-preflight` | `record` (the `file_rollback` node id) | A plan in the same shape. |

| Kernel command | Input | Result |
|---|---|---|
| `KernelCommand::FileRollback` (`"type": "file_rollback"`) | `{"addr": {"session", "branch"}, "op", "plan_id", "plan_fp", "choices": [{"path", "choice"}]}` | `{"record_node_id", "outcomes": [{"path", "outcome", "saved_blob_hash", "error", "preserved"}]}`. `outcome` is `restored`, `deleted`, `recreated`, `kept`, `stale`, `failed` or `pending` (written after the reply, settled by `FileRollbackSettled`). `saved_blob_hash` is present when the kernel saved the replaced content. Both `stale` and `failed` can carry an `error` and multiple `preserved` images. A `stale` outcome without an error means rollback skipped the write after a precheck. The same `op` returns the first receipt. |

A diff line holds `kind` and `text`. A `context` line carries both `old_ln` and `new_ln`, an `add` line carries `new_ln`, and a `del` line carries `old_ln`.

The `file_rollback` node `meta` holds `{"range", "plan_fp", "files": [{"path", "change", "choice", "saved_blob_hash"}]}`. The node is immutable. Outcomes live in `file_rollback_file`. Each projected row carries `node_id`, `path`, `state` and its outcome, if known. `FileRollbackSettled` carries `session_uid`, `branch_id`, `node_id` and `outcomes`.

| Key | Context | Action |
|---|---|---|
| `z` | Focused tool card or tree node | Open rollback to before this step |
| `Up`, `Down` | Drawer file list | Move between files |
| `Space` | Ready row | Toggle restore |
| `1`, `2` | Conflict file selected, focus not in a text field, no IME composition | Keep current, Restore before |
| `Left`, `Right` | Diff tabs | Switch tab |
| `Mod+Enter` | Dialog, armed | Roll back. Pointer click on the armed button does the same. |
| `Enter`, `Space` | Focused approving button | Does not approve. Shows "Press ⌘↵ to confirm" for 2 s (section 13). Key repeat events are ignored. |
| `Enter` | File row, diff tab or choice radio | Acts on that control: opens the file, picks the tab or the choice. It never cancels there, so a review is not lost to a stray key. |
| `Esc`, `Enter` | Anywhere else outside the approving button | Cancel (section 13) |
