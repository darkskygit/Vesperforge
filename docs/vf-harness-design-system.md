# VF Harness design system

This document specifies the visual language, the design tokens, the component geometry and the Phase 0 screens of the VF Harness web client (`web/crates/vf-web` on `web/crates/vf-gpui`). It is the contract between design and code. `theme-tokens.json` is the machine readable source for every value below. `ThemeTokenStore` embeds it, and the zero Wasm `/recovery` page uses the generated `recovery-theme.css`.

Rule for every new screen: a screen, view, dialog or bar is designed in this document before its first line of code. A pull request that adds a new surface links the section that specifies it.

## 1. Principles

1. **Density with calm.** The timeline shows many turns and tool calls at once. Chrome stays quiet so content and state carry the signal. The brand color appears on focus, selection, the active branch and primary actions only.
2. **State is never color alone.** Every status has an icon, a word and a color. Tool card status capsules and the `[Raw]` toggle are drawn by the host and no plugin can restyle or hide them.
3. **Tree first.** Revert and fork move pointers. The interface says what moved, shows that nothing reran, and never starts work on its own.
4. **Keyboard first.** Every action in this document has a shortcut or a command palette entry. Reserved keys (interrupt, Safe Mode, approval) cannot be rebound by plugins.
5. **Fail small.** A broken slot falls back to its default view with a folded warning strip. The Ring 0 bar and `/recovery` stay reachable in every state.

Interaction density, foldable tool cards and branch navigation take cues from existing terminal coding agents. Branch semantics, receipt adoption, sandbox escalation and slot isolation follow the VF Harness model and are specified here from first principles.

## 2. Brand anchor

### 2.1 Candidates

All Pantone Color of the Year light blues and blue greens were measured in OKLCH and against the surfaces of this system. Contrast uses the WCAG 2.1 formula. "Dark background" is the dark theme `background` and "dark label" is `cerulean-950`.

| Candidate | Hex | OKLCH | vs white | vs dark background | with dark label | Nearest semantic hue |
|---|---|---|---|---|---|---|
| **Cerulean**, PANTONE 15-4020 (2000) | `#9BB7D4` | `oklch(0.768 0.052 249.4)` | 2.08 | 9.06 | 7.60 | syntax-type at 49 deg |
| Aqua Sky, PANTONE 14-4811 (2003) | `#7BC4C4` | `oklch(0.773 0.073 195.7)` | 1.99 | 9.43 | 7.92 | syntax-type at 4 deg |
| Serenity, PANTONE 15-3919 (2016) | `#92A8D1` | `oklch(0.729 0.065 262.7)` | 2.40 | 7.83 | 6.57 | syntax-keyword at 37 deg |
| Blue Turquoise, PANTONE 15-5217 (2005) | `#53B0AE` | `oklch(0.701 0.088 193.4)` | 2.56 | 7.33 | 6.15 | syntax-type at 7 deg |
| Turquoise, PANTONE 15-5519 (2010) | `#45B5AA` | `oklch(0.707 0.102 186.1)` | 2.49 | 7.56 | 6.35 | syntax-type at 14 deg |

### 2.2 Decision: Cerulean, PANTONE 15-4020 (2000)

Cerulean `#9BB7D4` is the brand anchor.

1. **Hue sits in open space.** At 249.4 degrees it is a pure blue. Its nearest semantic neighbor is 49 degrees away. Aqua Sky, Blue Turquoise and Turquoise sit within 14 degrees of the cyan that every common syntax theme uses for types, and within 50 degrees of the success green and diff add color. Serenity drifts to 262.7 degrees, 37 degrees from the violet used for keywords, and reads as lavender at small sizes.
2. **Lowest chroma of the set (0.052).** A primary that sits beside syntax highlighting all day must not compete with it. Cerulean is the quietest candidate and still reads as clearly blue.
3. **Strong in dark mode as is.** The exact anchor is the dark theme `primary`, `ring` and active branch color. It reaches 9.06 against the dark background and 7.60 with a `cerulean-950` label, so the Pantone value itself ships unmodified.
4. **Honest about light mode.** No candidate reaches 3.0 against white, so every light theme use derives a darker step on the same hue. Cerulean keeps the most even lightness ladder from 50 to 950 in OKLCH without hue drift.

Pantone and the color names are trademarks of Pantone LLC. The hex value is the published sRGB approximation and serves only as a color reference.

### 2.3 Ramps

Both ramps hold the anchor hue fixed in OKLCH. The cerulean ramp places the exact anchor at step 400. Lightness follows a fixed ladder and chroma peaks at steps 600 and 700 so that light theme actions stay clearly blue. The neutral ramp is a cool gray on the same hue with chroma at or below 0.012.

| Step | Cerulean | Cerulean OKLCH | Neutral | Neutral OKLCH |
|---|---|---|---|---|
| 50 | `#F1F8FF` | `oklch(0.976 0.012 247.9)` | `#F9FAFB` | `oklch(0.985 0.002 247.8)` |
| 100 | `#E3EFFC` | `oklch(0.947 0.022 250.2)` | `#F3F4F6` | `oklch(0.967 0.003 264.5)` |
| 200 | `#CDE0F5` | `oklch(0.899 0.035 250.9)` | `#E4E6E9` | `oklch(0.924 0.005 258.3)` |
| 300 | `#B4CEE8` | `oklch(0.841 0.046 248.4)` | `#D1D5D9` | `oklch(0.871 0.007 247.9)` |
| 400 (anchor) | `#9BB7D4` | `oklch(0.768 0.052 249.4)` | `#9DA2A8` | `oklch(0.710 0.010 252.8)` |
| 500 | `#6C96C2` | `oklch(0.660 0.081 250.3)` | `#6E747A` | `oklch(0.556 0.012 248.0)` |
| 600 | `#477AAC` | `oklch(0.566 0.095 249.4)` | `#52575D` | `oklch(0.454 0.012 252.9)` |
| 700 | `#2C6192` | `oklch(0.480 0.097 249.0)` | `#3C4247` | `oklch(0.375 0.012 243.1)` |
| 800 | `#1A4A76` | `oklch(0.400 0.090 249.6)` | `#262B30` | `oklch(0.286 0.012 248.2)` |
| 900 | `#11375A` | `oklch(0.329 0.075 249.7)` | `#161A1E` | `oklch(0.215 0.010 248.3)` |
| 950 | `#0A243C` | `oklch(0.254 0.055 249.4)` | `#0B0F13` | `oklch(0.166 0.011 248.5)` |

## 3. Color tokens

### 3.1 Semantic tokens

The token set starts from the `shadcn/ui` semantic names and keeps their meaning. It adds the tokens the harness needs: elevated surfaces, the Ring 0 bar, run status, tree branches, code and diff. There are 46 color tokens and 9 geometry tokens (section 4), 55 in total.

| Token | Light | Dark |
|---|---|---|
| `background` | `#FFFFFF` `oklch(1.000 0.000 0.0)` | `#0E1216` `oklch(0.180 0.010 248.4)` |
| `foreground` | `#0B0F13` `oklch(0.166 0.011 248.5)` | `#F1F4F6` `oklch(0.965 0.004 236.5)` |
| `card` | `#F9FAFB` `oklch(0.985 0.002 247.8)` | `#15191D` `oklch(0.211 0.010 248.3)` |
| `card-foreground` | `#0B0F13` `oklch(0.166 0.011 248.5)` | `#F1F4F6` `oklch(0.965 0.004 236.5)` |
| `popover` | `#FFFFFF` `oklch(1.000 0.000 0.0)` | `#191D22` `oklch(0.229 0.011 254.1)` |
| `popover-foreground` | `#0B0F13` `oklch(0.166 0.011 248.5)` | `#F1F4F6` `oklch(0.965 0.004 236.5)` |
| `primary` | `#2C6192` `oklch(0.480 0.097 249.0)` | `#9BB7D4` `oklch(0.768 0.052 249.4)` |
| `primary-foreground` | `#FFFFFF` `oklch(1.000 0.000 0.0)` | `#0A243C` `oklch(0.254 0.055 249.4)` |
| `secondary` | `#F3F4F6` `oklch(0.967 0.003 264.5)` | `#22272C` `oklch(0.270 0.012 248.3)` |
| `secondary-foreground` | `#161A1E` `oklch(0.215 0.010 248.3)` | `#F1F4F6` `oklch(0.965 0.004 236.5)` |
| `muted` | `#F3F4F6` `oklch(0.967 0.003 264.5)` | `#1E2227` `oklch(0.250 0.011 254.0)` |
| `muted-foreground` | `#696E75` `oklch(0.536 0.013 256.7)` | `#868C92` `oklch(0.637 0.011 248.0)` |
| `accent` | `#E3EFFC` `oklch(0.947 0.022 250.2)` | `#1E354B` `oklch(0.321 0.049 248.6)` |
| `accent-foreground` | `#11375A` `oklch(0.329 0.075 249.7)` | `#E3EFFC` `oklch(0.947 0.022 250.2)` |
| `destructive` | `#D1383A` `oklch(0.574 0.190 24.9)` | `#B02A2D` `oklch(0.501 0.170 24.9)` |
| `destructive-foreground` | `#FFFFFF` `oklch(1.000 0.000 0.0)` | `#FFFFFF` `oklch(1.000 0.000 0.0)` |
| `border` | `#E4E6E9` `oklch(0.924 0.005 258.3)` | `#2F3338` `oklch(0.319 0.011 254.0)` |
| `input` | `#898F95` `oklch(0.647 0.011 248.0)` | `#62686E` `oklch(0.514 0.012 248.1)` |
| `ring` | `#477AAC` `oklch(0.566 0.095 249.4)` | `#9BB7D4` `oklch(0.768 0.052 249.4)` |
| `sidebar` | `#F9FAFB` `oklch(0.985 0.002 247.8)` | `#0B0F13` `oklch(0.166 0.011 248.5)` |
| `sidebar-foreground` | `#161A1E` `oklch(0.215 0.010 248.3)` | `#F1F4F6` `oklch(0.965 0.004 236.5)` |
| `sidebar-primary` | `#2C6192` `oklch(0.480 0.097 249.0)` | `#9BB7D4` `oklch(0.768 0.052 249.4)` |
| `sidebar-primary-foreground` | `#FFFFFF` `oklch(1.000 0.000 0.0)` | `#0A243C` `oklch(0.254 0.055 249.4)` |
| `sidebar-accent` | `#E3EFFC` `oklch(0.947 0.022 250.2)` | `#1E354B` `oklch(0.321 0.049 248.6)` |
| `sidebar-accent-foreground` | `#11375A` `oklch(0.329 0.075 249.7)` | `#E3EFFC` `oklch(0.947 0.022 250.2)` |
| `sidebar-border` | `#E4E6E9` `oklch(0.924 0.005 258.3)` | `#25292E` `oklch(0.279 0.011 254.0)` |
| `sidebar-ring` | `#477AAC` `oklch(0.566 0.095 249.4)` | `#9BB7D4` `oklch(0.768 0.052 249.4)` |
| `surface-elevated` | `#FFFFFF` `oklch(1.000 0.000 0.0)` | `#1D2126` `oklch(0.246 0.011 254.0)` |
| `overlay` | `rgba(11, 15, 19, 0.45)` | `rgba(0, 0, 0, 0.60)` |
| `ring0-bar` | `#0A243C` `oklch(0.254 0.055 249.4)` | `#0A243C` `oklch(0.254 0.055 249.4)` |
| `ring0-bar-foreground` | `#F1F8FF` `oklch(0.976 0.012 247.9)` | `#F1F8FF` `oklch(0.976 0.012 247.9)` |
| `ring0-bar-border` | `#9BB7D4` `oklch(0.768 0.052 249.4)` | `#9BB7D4` `oklch(0.768 0.052 249.4)` |
| `status-success` | `#007A36` `oklch(0.507 0.139 150.0)` | `#56AF6D` `oklch(0.682 0.130 150.1)` |
| `status-running` | `#386DA1` `oklch(0.523 0.100 249.9)` | `#7BA1C7` `oklch(0.695 0.070 248.9)` |
| `status-warning` | `#945D00` `oklch(0.527 0.114 70.0)` | `#CF9143` `oklch(0.703 0.120 69.7)` |
| `status-denial` | `#A84097` `oklch(0.544 0.170 334.6)` | `#D482C3` `oklch(0.714 0.130 334.8)` |
| `status-error` | `#BE3939` `oklch(0.542 0.170 24.8)` | `#EE7D76` `oklch(0.715 0.140 24.9)` |
| `status-skipped` | `#696E75` `oklch(0.536 0.013 256.7)` | `#868C92` `oklch(0.637 0.011 248.0)` |
| `tree-branch-active` | `#2C6192` `oklch(0.480 0.097 249.0)` | `#9BB7D4` `oklch(0.768 0.052 249.4)` |
| `tree-branch-ancestor` | `#81878E` `oklch(0.621 0.013 252.1)` | `#797F85` `oklch(0.593 0.012 248.0)` |
| `code-background` | `#F3F4F6` `oklch(0.967 0.003 264.5)` | `#080C10` `oklch(0.152 0.011 247.7)` |
| `code-foreground` | `#161A1E` `oklch(0.215 0.010 248.3)` | `#F1F4F6` `oklch(0.965 0.004 236.5)` |
| `diff-add` | `#E3FAE6` `oklch(0.963 0.036 149.1)` | `#152D1A` `oklch(0.271 0.046 149.2)` |
| `diff-add-foreground` | `#0B7E3A` `oklch(0.520 0.139 150.1)` | `#49A261` `oklch(0.641 0.129 150.1)` |
| `diff-del` | `#FFECEA` `oklch(0.958 0.021 24.8)` | `#3B1C1A` `oklch(0.269 0.049 24.7)` |
| `diff-del-foreground` | `#C13B3B` `oklch(0.549 0.171 24.7)` | `#DC6D66` `oklch(0.664 0.140 25.3)` |

Token roles beyond `shadcn/ui`:

| Token | Role |
|---|---|
| `surface-elevated` | Dialogs, the approval modal and floating panels. Draws with a shadow in light mode and with a lighter surface in dark mode. |
| `overlay` | Scrim behind modal dialogs. The only token with alpha. |
| `ring0-bar`, `ring0-bar-foreground`, `ring0-bar-border` | The Ring 0 safety bar. Identical in both themes so the bar is recognisable and hard to imitate. |
| `status-success`, `status-running`, `status-warning`, `status-denial`, `status-error`, `status-skipped` | Host drawn run and tool state. Text and icon color on any surface. |
| `tree-branch-active` | Rail, node dot and label of the active branch in the tree and in inline fork pointers. |
| `tree-branch-ancestor` | Marker of a shared ancestor where branches diverge. |
| `code-background`, `code-foreground` | `Code` and `Diff` primitives and inline code in `Markdown`. |
| `diff-add`, `diff-del` | Line backgrounds for added and removed lines. |
| `diff-add-foreground`, `diff-del-foreground` | The `+` and `-` gutter signs, line numbers of changed lines and word level emphasis. |

### 3.2 Run status semantics

| Status token | Icon | Used for | Never used for |
|---|---|---|---|
| `status-success` | check | Tool done, exit code 0, test pass, receipt adopted | Anything a plugin claims without a host receipt |
| `status-running` | spinner | Run streaming, tool executing, upload in flight | Idle states |
| `status-warning` | triangle | Awaiting approval, interrupted, unknown after a crash, degraded plugin | Errors |
| `status-denial` | shield | A guard or the OS sandbox refused the call. The refusal is reviewable and may allow a one time escalation | Sandbox runner failure |
| `status-error` | cross | Tool failed, non zero exit, sandbox runner failure, breaker open | Policy refusals |
| `status-skipped` | dashed circle | Call recorded as skipped because the user branched before it ran | Calls that are still pending |

Denial and error are separate on purpose. Denial means the system worked and said no. Error means something broke. The closest pair of status colors still differs by delta E OK 0.089 in light and 0.083 in dark, well above the visible threshold, and every capsule also carries its icon and word.

### 3.3 Tone mapping for `ViewSpec`

`ViewSpec` nodes carry a `Tone` (`default`, `muted`, `accent`, `success`, `warning`, `danger`). The host maps each tone to a token. Plugins cannot name `status-running`, `status-denial` or `status-skipped`, so a plugin view cannot imitate host owned states.

| Tone | Text, icon, badge | Button |
|---|---|---|
| `default` | `foreground` | Secondary: `secondary` fill, `secondary-foreground` label, `border` outline |
| `muted` | `muted-foreground` | Ghost: no fill, `muted-foreground` label, `muted` fill on hover |
| `accent` | `primary` | Primary: `primary` fill, `primary-foreground` label |
| `success` | `status-success` | Outline: `card` fill, `status-success` label and 1 px outline |
| `warning` | `status-warning` | Outline: `card` fill, `status-warning` label and 1 px outline |
| `danger` | `status-error` | Destructive: `destructive` fill, `destructive-foreground` label |

### 3.4 Syntax palette

Syntax colors are fixed per theme and are not part of the semantic token set. Every role reaches 4.5 against `code-background`, `card`, `diff-add` and `diff-del`. Functions use the brand hue at low chroma so code stays calm.

| Role | Light | Dark |
|---|---|---|
| keyword | `#7B5BAF` (min 4.66) | `#9E84CD` (min 4.67) |
| string | `#1B7B3C` (min 4.67) | `#58A069` (min 4.67) |
| number | `#A15900` (min 4.67) | `#C48249` (min 4.67) |
| function | `#396EA2` (min 4.70) | `#6F94BA` (min 4.66) |
| type | `#00777C` (min 4.69) | `#00A1A7` (min 4.68) |
| property | `#AE4C48` (min 4.70) | `#D07972` (min 4.68) |
| comment | `#656C74` (min 4.67) | `#8A929A` (min 4.68) |
| punctuation | `#666C72` (min 4.66) | `#8C9298` (min 4.70) |

### 3.5 Contrast verification

`theme-tokens.json` holds 208 checks (every foreground against every surface it can sit on, both themes, plus syntax roles). All pass. Text pairs need 4.5. Focus rings, input boundaries, tree markers and health lights need 3.0. The lowest ratio in each theme is a 3.0 class pair (3.11 light, 3.11 dark). Key pairs:

| Foreground | Background | Min | Light | Dark |
|---|---|---|---|---|
| `foreground` | `background` | 4.5 | 19.23 | 17.02 |
| `foreground` | `card` | 4.5 | 18.40 | 15.99 |
| `muted-foreground` | `card` | 4.5 | 4.92 | 5.20 |
| `muted-foreground` | `muted` | 4.5 | 4.67 | 4.71 |
| `muted-foreground` | `code-background` | 4.5 | 4.67 | 5.77 |
| `primary-foreground` | `primary` | 4.5 | 6.50 | 7.60 |
| `primary` | `background` | 4.5 | 6.50 | 9.06 |
| `accent-foreground` | `accent` | 4.5 | 10.49 | 10.82 |
| `destructive-foreground` | `destructive` | 4.5 | 4.84 | 6.53 |
| `ring0-bar-foreground` | `ring0-bar` | 4.5 | 14.74 | 14.74 |
| `code-foreground` | `diff-add` | 4.5 | 15.89 | 13.37 |
| `code-foreground` | `diff-del` | 4.5 | 15.36 | 13.91 |
| `diff-add-foreground` | `diff-add` | 4.5 | 4.70 | 4.66 |
| `diff-del-foreground` | `diff-del` | 4.5 | 4.66 | 4.70 |
| `status-success` | `card` | 4.5 | 5.24 | 6.52 |
| `status-running` | `card` | 4.5 | 5.19 | 6.53 |
| `status-warning` | `card` | 4.5 | 5.25 | 6.55 |
| `status-denial` | `card` | 4.5 | 5.23 | 6.55 |
| `status-error` | `card` | 4.5 | 5.24 | 6.59 |
| `status-skipped` | `muted` | 4.5 | 4.67 | 4.71 |
| `ring` | `background` | 3.0 | 4.52 | 9.06 |
| `input` | `background` | 3.0 | 3.27 | 3.34 |
| `tree-branch-active` | `sidebar` | 4.5 | 6.22 | 9.27 |
| `tree-branch-ancestor` | `sidebar` | 3.0 | 3.47 | 4.75 |
| health light `success` | `ring0-bar` | 3.0 | 5.82 | 5.82 |
| health light `warning` | `ring0-bar` | 3.0 | 5.85 | 5.85 |
| health light `error` | `ring0-bar` | 3.0 | 5.89 | 5.89 |
| `status-warning` | `surface-elevated` | 4.5 | 5.49 | 6.00 |
| `status-error` | `surface-elevated` | 4.5 | 5.48 | 6.03 |
| `status-denial` | `surface-elevated` | 4.5 | 5.46 | 6.00 |
| `muted-foreground` | `surface-elevated` | 4.5 | 5.14 | 4.76 |
| `status-warning` | `muted` | 4.5 | 4.99 | 5.93 |
| `status-error` | `muted` | 4.5 | 4.98 | 5.96 |
| `status-warning` | `popover` | 4.5 | 5.49 | 6.28 |
| `status-error` | `popover` | 4.5 | 5.48 | 6.31 |
| `status-success` | `popover` | 4.5 | 5.47 | 6.25 |
| `muted-foreground` | `accent` | 4.5 | 4.41 | 3.71 |
| `muted-foreground` | `sidebar` | 4.5 | 4.92 | 5.66 |
| `sidebar-foreground` | `sidebar` | 4.5 | 16.74 | 17.41 |
| `status-warning` | `sidebar` | 4.5 | 5.25 | 7.13 |
| `status-error` | `sidebar` | 4.5 | 5.24 | 7.17 |
| `muted-foreground` | `background` | 4.5 | 5.14 | 5.53 |
| `primary` | `surface-elevated` | 4.5 | 6.50 | 7.80 |
| `secondary-foreground` | `secondary` | 4.5 | 15.89 | 13.63 |
| `diff-add-foreground` | `surface-elevated` | 4.5 | 5.17 | 5.10 |
| `diff-del-foreground` | `surface-elevated` | 4.5 | 5.31 | 4.95 |
| `ring` | `sidebar` | 3.0 | 4.32 | 9.27 |
| `ring` | `surface-elevated` | 3.0 | 4.52 | 7.80 |
| `input` | `card` | 3.0 | 3.13 | 3.13 |
| `input` | `sidebar` | 3.0 | 3.13 | 3.41 |
| `foreground` at 60 percent | `surface-elevated` | 3.0 | 5.05 | 6.14 |

The `muted-foreground` pair on `accent` fails the text threshold. Use `accent-foreground` on `accent`.

`border` and `sidebar-border` are decorative dividers. Interactive boundaries use `input` and `ring`, which meet 3.0. In dark mode, checkboxes inside `surface-elevated` use `foreground` at 60 percent alpha for the 1 px outline because `input` alone reaches 2.87 there.

## 4. Geometry, type and layout tokens

| Token | Default | Min | Max | Note |
|---|---|---|---|---|
| `radius` | 6 px | 0 | 12 | `radius-sm` = max(radius - 2, 0), `radius-lg` = radius + 2. Pills use a full radius. |
| `space-unit` | 4 px | 3 | 6 | Every padding and gap below is a multiple of this unit. |
| `font-sans` | `system-ui, -apple-system, "Segoe UI", sans-serif` | | | At most 8 families. The host appends `system-ui, sans-serif`. |
| `font-mono` | `ui-monospace, "SF Mono", Menlo, Consolas, monospace` | | | At most 8 families. The host appends `ui-monospace, monospace`. |
| `text-base` | 13 px | 12 | 16 | Drives the type scale below. |
| `ring0-bar-height` | 28 px | 28 | 28 | Locked. |
| `sidebar-left-width` | 260 px | 200 | 420 | Drag resize uses the same range. |
| `sidebar-right-width` | 320 px | 240 | 560 | Drag resize uses the same range. |
| `panel-bottom-height` | 220 px | 120 | 60 percent of (viewport height - 28) | |

Type scale, derived from `text-base` (line height = 2 * ceil(size * 0.7)):

| Step | Size | Line | Use |
|---|---|---|---|
| `xs` | base - 2 (11) | 16 | Capsules, badges, timestamps, status bar |
| `sm` | base - 1 (12) | 18 | Code, diff, tool card meta, sidebars |
| `base` | 13 | 20 | Body text, buttons, inputs |
| `lg` | base + 2 (15) | 22 | Markdown h2 and h3, dialog titles |
| `xl` | base + 5 (18) | 26 | Markdown h1, empty state titles |
| `ring0` | 12, locked | 16 | Ring 0 bar only. Not affected by overrides. |

Weights: 400 body, 500 labels and buttons, 600 headings and the session title. Code never uses bold except syntax emphasis.

Spacing in units of `space-unit` (u): 0.5u, 1u, 1.5u, 2u, 3u, 4u, 6u, 8u (2, 4, 6, 8, 12, 16, 24, 32 px at default).

Motion: 120 ms for hover and press, 160 ms for disclosure and tab changes, 200 ms for popovers and dialogs, ease out. `prefers-reduced-motion` sets all durations to 0. The running spinner rotates once per second and stops under reduced motion (the capsule keeps its word).

Elevation: light mode uses `0 1px 2px rgba(11,15,19,0.06)` for cards on hover and `0 8px 24px rgba(11,15,19,0.16)` for popovers and dialogs. Dark mode uses no shadow and relies on the surface ladder `sidebar` < `background` < `card` < `popover` < `surface-elevated`.

## 5. U0 override safety clamp

Plugins and user themes override tokens through `ThemeTokenStore` (U0). The host validates every override in one pass before it reaches a frame. Overrides never fail silently and never produce an unreadable screen.

**Locked tokens.**

| Token | Project and session origin | User global origin |
|---|---|---|
| `ring0-bar`, `ring0-bar-foreground`, `ring0-bar-border`, `ring0-bar-height`, `overlay` | Locked | Locked |
| `status-*`, `destructive`, `destructive-foreground` | Locked | Allowed within 20 degrees of the default hue and subject to every contrast rule (for color vision needs) |

A locked override keeps the default and emits `token_locked`.

**Color rules.**

1. Accept `#RRGGBB` or `oklch(L C H)`. Anything else is rejected with `invalid_color`.
2. Every color except `overlay` is opaque. Alpha below 1 is rejected.
3. Colors outside sRGB map into sRGB by lowering OKLCH chroma at fixed lightness and hue.
4. Each token carries its constraint list in `theme-tokens.json` (`override_clamp.color.constraints`). Text pairs need 4.5. UI pairs need 3.0.
5. If a pair fails, the host moves the OKLCH lightness of the foreground away from its background in steps of 0.005 until the ratio reaches the minimum plus 0.05. Hue stays fixed. If only the background came from the override, the host moves the background instead.
6. The applied value is used and a diagnostic is emitted:

```json
{"code": "contrast_clamped", "token": "muted-foreground", "theme": "dark",
 "requested": "#4A5056", "applied": "#868C92", "pair": "muted-foreground on card",
 "ratio_before": 2.1, "ratio_after": 4.62, "plugin_id": "example.theme"}
```

The search always ends: black or white reaches at least 4.58 against any opaque background, above both thresholds.

**Geometry rules.** Values outside the range in section 4 clamp to the nearest bound and emit `geometry_clamped`. Non numeric values are rejected. Zero is legal only where the minimum is zero (`radius`). Nothing can collapse a column to 0 px or push content under the 28 px bar.

**`ViewSpec` numeric props.**

| Prop | Clamp |
|---|---|
| `row.gap`, `col.gap` | 0 to 32 px |
| `split.ratio` | Validator requires 0 < ratio < 1. The host also keeps each pane at least 160 px. |
| `scroll.max_height` | 48 px to the slot height |
| `image.max_width` | 16 px to the slot width |
| `image.max_height` | 16 to 1600 px |
| `surface.height` | 120 to 1600 px, default 320 |

Diagnostics go to the plugin health popover (section 8.2), to `plugin_reload` self check output and to the breaker log on `/recovery`. Reload and recovery check each plugin separately against the built-in light and dark themes at a 900 px reference height. Each check reports up to 32 distinct diagnostics per theme with only the code, token name and theme. Recovery shows the 50 newest diagnostic entries from successful reloads in the session, including entries for removed plugins. Theme diagnostics are advisory and leave publication and plugin failure counts unchanged.

## 6. Shell layout and slots

### 6.1 Frame

```text
+------------------------------------------------------------------------------------------+
| RING 0 BAR 28 px (host only, top z, never covered)                                       |
+----------------+------------------------------------------------------+------------------+
| sidebar.left   | stage.main                                           | sidebar.right    |
| 260 px         |  +------------------------------------------------+  | 320 px           |
|                |  | Host(Transcript)   max content width 860 px    |  | tree view        |
| sessions       |  |   render.node:<kind>                           |  | (host default)   |
| plugin panels  |  |   render.tool:<name>                           |  | plugin panels    |
|                |  |     tool.card.actions:<name>                   |  |                  |
|                |  +------------------------------------------------+  |                  |
|                |  | composer.dock  (0 px when empty)               |  |                  |
|                |  | Host(Composer)                                 |  |                  |
|                |  +------------------------------------------------+  |                  |
+----------------+------------------------------------------------------+------------------+
| panel.bottom 220 px (hidden by default)                                                  |
+------------------------------------------------------------------------------------------+
| statusbar.items 24 px                                                                    |
+------------------------------------------------------------------------------------------+
```

`topbar.items` renders inside the stage header row (32 px, below the Ring 0 bar, above the transcript). Plugin content never renders inside the Ring 0 bar.

Breakpoints: below 1180 px `sidebar.right` becomes an overlay drawer. Below 860 px `sidebar.left` does too. `stage.main` keeps at least 480 px. Drawers open over the stage with `overlay` and close with `Esc` or a click on the scrim.

### 6.2 Slot and primitive matrix

The table restates `validate_view_spec`. Y means legal, a dash means the validator rejects it.

| Primitive | stage.main | sidebar.left, sidebar.right, panel.bottom | composer.dock | render.node, render.tool, render.blob | statusbar.items, topbar.items, tool.card.actions |
|---|---|---|---|---|---|
| `row` | Y | Y | Y | Y | Y |
| `col`, `split`, `tabs`, `scroll`, `list`, `disclosure` | Y | Y | Y | Y | - |
| `text`, `badge`, `icon`, `button`, `toggle`, `progress` | Y | Y | Y | Y | Y |
| `input`, `select` | Y | Y | Y | Y | - |
| `markdown`, `code`, `diff`, `image` | Y | Y | Y | Y | - |
| `host` Transcript, TreeNav, CompareTranscript | Y | - | - | - | - |
| `host` Composer (at most one) | Y | - | - | - | - |
| `host` ToolCardDefault, ToolCardRawOutput | Y | - | - | Y | - |
| `surface` | Y | Y | - | Y | - |

Within `stage.main`, each of Transcript, TreeNav, CompareTranscript, Composer and ToolCardDefault may appear at most once and may not appear inside a list.

Inline bar slots are single row, 24 px high in the status bar and the tool card header, and 32 px in the stage header. The host truncates overflowing items from the end and shows a `+N` overflow menu.

The default shell draws the tree view in `sidebar.right` as host chrome. A plugin can move the tree only by placing `Host(TreeNav)` in a `stage.main` layout, because the validator limits that handle to `stage.main`.

### 6.3 Slot panels

#### 6.3.1 Panel header and tabs

`sidebar.left`, `sidebar.right` and `panel.bottom` hold host tabs and plugin tabs. Every slot uses the same header.

```text
+-- sidebar.right ------------------------------------------------+
| [V] Tree | Lint (!) | Coverage | +2 v        repo.check  [...] [<] |
+-----------------------------------------------------------------+
| (content of the active tab)                                     |
```

| Part | Spec |
|---|---|
| Header | 32 px, `sidebar` fill, bottom 1 px `sidebar-border`, padding 0 2u. Tab list on the left, owner label and actions on the right. |
| Tab | 32 px high, padding 0 3u, label `sm` weight 500. Inactive label `muted-foreground` (4.92 Light, 5.66 Dark on `sidebar`). Active label `sidebar-foreground` with a 2 px `sidebar-primary` underline. Hover `sidebar-foreground`. Focus 2 px `sidebar-ring`. Min width 64 px, max 160 px, label truncates at the end with the full title in a tooltip. |
| Host tabs | First in the list, in fixed order (`sidebar.left`: Sessions. `sidebar.right`: Tree, unless the stage layout moved it). A host tab starts with the 12 px app mark. A plugin tab can never draw that mark. |
| Plugin tabs | After the host tabs, ordered by plugin id, then by view id, so the order is stable across reloads. The manifest requires a nonempty `title` on every `[[view]]` entry. It reports `reserved_title` when the title equals Sessions, Tree, Chat, Compare, Inspector, Default, Focused transcript, Split compare or Workbench, regardless of case. |
| Tab health | A degraded plugin tab shows a 12 px `(!)` icon in `status-warning` after the label (5.25 Light, 7.13 Dark on `sidebar`). An isolated one shows `(x)` in `status-error` (5.24 Light, 7.17 Dark). Needs trust shows `(?)` in `muted-foreground`. The icon also carries the word in the tooltip and the accessible name ("Lint, degraded"). |
| Owner label | Right of the tabs: the plugin id of the active tab in `xs` `muted-foreground`, max 120 px with middle truncation. Click opens the health popover at that plugin (8.3.2). Host tabs show no owner label. |
| Actions | `[...]` 24 px ghost: "Hide this panel", "Show hidden panels (N)", "Plugin details", "Copy plugin path". Collapse `[<]` (sidebar.left), `[>]` (sidebar.right), `[v]` (panel.bottom), 24 px ghost, same as `Mod+B`, `Mod+Alt+B`, ``Ctrl+` ``. |
| Hidden panels | "Hide this panel" removes the tab for this workspace. The plugin keeps running. "Show hidden panels" lists them with a check to show again. A slot whose tabs are all hidden collapses like a slot with no tabs. |
| Empty slot | A slot with no visible tab and no host tab takes 0 px. Its toggle key opens it with "No panels here. Plugins can add panels to this slot." in `sm` `muted-foreground`. |
| Content | Each tab keeps its own scroll and local state while inactive. An inactive tab stays mounted only when it holds a `surface`, so its iframe does not reload. Other inactive tabs are not evaluated. |

#### 6.3.2 Overflow

| Rule | Spec |
|---|---|
| Fit | Tabs keep their natural width while they fit. When they do not, plugin tabs shrink to 96 px before any tab leaves the strip. |
| Overflow menu | Tabs that still do not fit move into a `+N` menu button, 32 px high, label `sm` weight 500 `muted-foreground` with a 12 px chevron. The active tab is never inside the menu. Host tabs never move into it. |
| Menu | `popover`, rows 28 px, each row: health icon, title `sm` `foreground`, plugin id `xs` `muted-foreground`. Max 8 visible rows then scroll. |
| Pick from menu | The picked tab becomes active and takes the last visible position. The tab that was there moves into the menu. |
| Health in the menu | When any tab inside the menu is degraded or isolated, the `+N` label carries the most severe icon of them. |

#### 6.3.3 Narrow screens

| Width | Behavior |
|---|---|
| Under 1180 px viewport | `sidebar.right` is a drawer (section 6.1). The drawer keeps the same header, with a close `[x]` in place of the collapse button. Width min(320, viewport width - 48). |
| Under 860 px viewport | `sidebar.left` is a drawer too, same rules. |
| Under 860 px viewport | `panel.bottom` becomes a bottom sheet: full width, 60 percent of the height below the bar, radius-lg on the top corners, a 4 by 32 px drag handle in `input` centered in the header. Drag down 80 px or `Esc` closes it. |
| Drawers and sheets | `overlay` scrim, open over the stage, close with `Esc` or a scrim click. Focus moves into the header on open and returns on close. Only one drawer or sheet is open at a time. |
| Tabs in a drawer | Same fit and overflow rules with the drawer width. |

## 7. Primitive specifications

All sizes at default tokens. u is `space-unit`. Taffy terms refer to the style each primitive sets on its node.

| Primitive | Taffy layout | Size and spacing | Visual | States |
|---|---|---|---|---|
| `row` | `flex_direction: row`, `align_items` from `align` (default `center`), `gap` px, `flex_wrap: no_wrap`, children `flex_shrink: 1`, text children `min_width: 0` | No padding | None | None |
| `col` | `flex_direction: column`, `align_items` from `align` (default `stretch`), `gap` px | No padding | None | None |
| `split` | Two children, `flex_basis` = ratio and 1 - ratio, 1 px divider with an 8 px hit area | Pane min 160 px | Divider `border`, `ring` while dragging | Drag preview is local. One persistence command on release. Double click resets. |
| `tabs` | Column: tab list 32 px, then content `flex_grow: 1` | Tab padding 0 3u, gap 1u | Label `muted-foreground`, active label `foreground` with a 2 px `primary` underline | Hover `foreground`. Focus `ring`. Arrow keys move between tabs. |
| `scroll` | `overflow: scroll` on the main axis, `max_size.height` from `max_height` | Scrollbar 8 px overlay | Thumb `border`, hover `input` | Wheel, keyboard page keys when focused |
| `list` | Column, virtualized above 200 items, fixed 28 px rows unless the template sets its own height | Row padding 0 2u | Hover `muted`, selected `accent` | `empty` renders when the list is empty. Up and down move selection. |
| `disclosure` | Column: header 28 px, then child | Header padding 0 2u, chevron 12 px | Title `foreground` weight 500, chevron `muted-foreground` | Open, closed. `Space` or `Enter` toggles. 160 ms height transition. |
| `text` | Inline text run, wraps | Line height from scale | Tone color, size `base` | None |
| `badge` | Row, `align_items: center` | Height 18, padding 0 1.5u, text `xs` weight 500, radius full | `card` fill, 1 px outline and label in tone color | None |
| `icon` | Fixed box | 14 px inline, 16 px in buttons and headers | Tone color, 1.5 px stroke | None |
| `button` | Row, center, `gap` 1.5u | Height 28, padding 0 2.5u, radius `radius`, label `base` weight 500. Icon only: 28 by 28. | From tone (section 3.3) | Hover: fill 8 percent toward `foreground`. Pressed: 14 percent. Focus: 2 px `ring` outside with 1 px gap. Disabled: 50 percent opacity, no pointer. |
| `toggle` | Row: 28 by 16 track, then label | Gap 2u | Off: `input` track, `background` knob. On: `primary` track, `primary-foreground` knob | Focus `ring`. `Space` toggles. |
| `input` | Fixed height 28, `flex_grow: 1` | Padding 0 2u, radius `radius`, text `base` | `background` fill, 1 px `input` border, placeholder `muted-foreground` | Focus: border `ring` plus 2 px `ring` at 40 percent alpha. `Enter` runs `on_submit`. |
| `select` | Like `input` with a 12 px chevron | Menu row 28, max 8 rows visible | Menu in `popover` with `border` and elevation | Up and down move, `Enter` picks, `Esc` closes |
| `progress` | Row: optional label, then 4 px track | Track radius full, min width 64 | Track `muted`, fill `primary` | Indeterminate when `max_expr` is absent and the value is not a number: sliding 30 percent segment |
| `markdown` | Column of blocks | Block gap 2u, paragraphs `base` | Links `primary` underlined on hover. Inline code `code-background` with radius-sm. Tables with `border`. | Code blocks inside follow `code` |
| `code` | Column, `overflow_x: scroll` | Padding 2u 3u, text `sm` mono, line height 18 | `code-background`, `code-foreground`, syntax palette, radius `radius` | Line numbers in `muted-foreground` above 3 lines. Copy button appears on hover (host chrome). |
| `diff` | Column of 18 px lines | Gutter 2 by 40 px numbers plus 16 px sign column | Unified view. Added lines `diff-add` with `diff-add-foreground` sign. Removed lines `diff-del` with `diff-del-foreground` sign. Path header 24 px in `muted`. | Unchanged runs over 6 lines fold to "N unchanged lines" rows. Side by side above 1100 px stage width. |
| `image` | Fixed box from intrinsic size within `max_width` and `max_height` | Radius `radius`, 1 px `border` | `muted` placeholder while loading | Loading skeleton, loaded, failed (icon plus `alt`). Click opens the blob viewer. |
| `host` | The host widget fills its box | Per widget (section 9) | Per widget | Per widget |
| `surface` | Fixed `height`, width fills | Radius `radius`, 1 px `border` | Opaque iframe placeholder `muted` until visible | Lazy mounted when visible. Hidden and replaced by a placeholder while any approval dialog is open. Fails to a card with the error and a reload button. |

Conditional rendering: a node whose `when` is false takes no space. Text in `value`, `label`, `title` and `content` supports `${expr}` interpolation.

## 8. Ring 0 bar and plugin health

### 8.1 Ring 0 bar

```text
+---------------------------------------------------------------------------------------------------+
| [V] demo-repo / Fix flaky fetch  >  [b] fix-timeout (2 ahead)  [~ main running]  |  [(x) 1 isolated  +2]  |  Safe mode [ ]  |  Recovery  |
+---------------------------------------------------------------------------------------------------+
  28 px high including the 1 px ring0-bar-border at the bottom
```

| Zone | Content | Behavior |
|---|---|---|
| Identity | App mark (16 px), workspace name, session title (weight 600, truncates first) | Click opens the session switcher (`Mod+P`) |
| Branch chip | Branch icon, active branch name, divergence hint ("2 ahead" of its fork point), pinned to the session | Click or `Mod+Shift+B` opens the branch menu: checkout, rename, fork here, open tree |
| Run chip | Appears only while a run streams on any branch: spinner plus "main running" or "running 14 s" | Click jumps to that branch. A run on another branch never blocks the visible branch. |
| Plugin capsule | Single state capsule showing the highest severity plugin state plus `+N` for lower non healthy states, max 136 px | Click opens the health popover (section 8.2) |
| Safe mode | Switch. On reloads with `?safe=1` and shows a `SAFE MODE` pill in `status-warning` | `Mod+Alt+S`. Reserved. Plugins cannot intercept it. |
| Recovery | Link to `/recovery` | Opens in the same tab. Always reachable without Wasm. |

Tokens: fill `ring0-bar`, text `ring0-bar-foreground`, bottom rule `ring0-bar-border`, dividers `ring0-bar-foreground` at 20 percent alpha, capsule state colors use the dark theme `status-success`, `status-warning` and `status-error` in both themes (5.82 to 5.89 against the bar). Text is 12 px, weight 500 for chips. Chips are 20 px high with radius-sm and a 12 percent `ring0-bar-foreground` hover fill. Focus uses a 2 px `ring0-bar-border` ring.

Z order from top: the Ring 0 bar and the security dialogs (section 13) share the top layer, then Ring 0 popovers, other dialogs, drawers and the page. The dialog overlay starts below the bar (y = 28 px), so neither covers the other. Nothing else draws above the bar and nothing can position content under it.

States:

| State | Bar shows |
|---|---|
| Loading (Wasm booting) | Static HTML version of the bar from `boot.js`: identity, `Loading`, Safe mode link, Recovery link |
| Disconnected | Run chip replaced by "Reconnecting" in `status-warning` with a retry countdown |
| Safe mode | `SAFE MODE` pill, plugin capsule replaced by "Plugin UI off" |
| No session | Identity plus "No session", branch chip hidden |

### 8.2 Ring 0 plugin capsule and health popover

The capsule replaces the three health counters in the same zone. It uses the existing 136 px budget and never grows past it, so no other zone moves.

| State (highest wins) | Icon and word | Color on `ring0-bar` |
|---|---|---|
| Isolated (breaker open after 3 strikes) | `(x) N isolated` | dark `status-error` (5.89) |
| Needs trust | `(?) N need trust` | `ring0-bar-foreground` (14.74) with 1 px `ring0-bar-border` outline |
| Rolled back (last reload failed, last known good runs) | `(!) N rolled back` | dark `status-warning` (5.85) |
| Degraded (slot fell back or clamp fired) | `(!) N degraded` | dark `status-warning` (5.85) |
| Healthy | `(o) N plugins` | dark `status-success` (5.82) |
| Safe mode | `Plugin UI off` | `ring0-bar-foreground` at 70 percent |

| Part | Spec |
|---|---|
| Geometry | Height 20 px, y = 4 px, radius full, padding 0 2u, gap 1u between icon and word. Ring 0 type (12/16, locked) weight 500. Width = content, max 136 px. When the content would exceed 136 px the capsule shortens in this order: the word shortens ("isolated" to "iso", "rolled back" to "rb", "need trust" to "trust", "degraded" to "deg", "plugins" dropped), then the word drops. The icon, the number and the `+N` suffix are never truncated. |
| Other states | When more than one non healthy state exists, a suffix `+N` (count of plugins in lower non healthy states) follows the word in `ring0-bar-foreground` at 70 percent. |
| Narrow bars | Below 1180 px viewport the word drops and the capsule shows icon and number only, min 40 px. |
| Fill | Non healthy states use a 12 percent fill of their own color. Healthy has no fill. Hover adds the 12 percent `ring0-bar-foreground` fill of every Ring 0 chip. Focus uses the 2 px `ring0-bar-border` ring. |
| Change cue | When the state gets worse, the capsule pulses its fill once (200 ms in, 200 ms out). No pulse under reduced motion. No sound, no focus change. Screen readers get a polite live region: "repo.check isolated after 3 failures". |
| Click | Toggles the health popover. Hit area is the full 28 px bar height across the capsule width. |

Health popover:

```text
+-- Plugins  1 isolated  1 rolled back  4 healthy ---------------- [Open recovery] --+
| ISOLATED                                                                            |
| (x) lint-panel      c21f7b0   isolated after 3 failures                             |
|     render.tool:edit  eval_limit at /root/children/2   3 times in 40 s              |
|                                                          [Reset]  [Reload]  [...]   |
| ROLLED BACK                                                                         |
| (!) canvas-view     9d40e8a   running last known good                              |
|     Reload of 2be91f0 failed at stage 3 of 4 (self test)                            |
|                                                         [Details]  [Reload]  [...]  |
| NEEDS TRUST                                                                         |
| (?) repo.check      3f9a1c2   read-only preview                    [Review trust]   |
| > 4 healthy                                                                         |
+-------------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Surface | `popover`, width 420 px (min(420, viewport width - 16)), radius-lg, padding 2u 0, max height 60 percent of the viewport with internal scroll. Opens below the bar, right aligned to the capsule. Closes on `Esc`, outside click or capsule click. Normal Ring 0 popover layer, below the security dialogs. While it is open every U4 `surface` iframe gets `pointer-events: none` and `inert`, so an iframe can neither take the click that closes the popover nor take focus. Both are removed on close. |
| Header | "Plugins" `sm` weight 600, then the counts in `xs` with their state colors (Light `popover`: warning 5.49, success 5.47. Dark `popover`: warning 6.28, error 6.31, success 6.25). `Open recovery` link on the right. |
| Groups | Isolated, Rolled back, Degraded, Needs trust, then Healthy folded as "> N healthy". Group label `xs` weight 600 `muted-foreground`, letter spacing 0.04em, padding 2u 3u 1u. |
| Row | Line 1, 28 px: light icon in state color, plugin id `sm` weight 500, hash = first 7 hex of `content_hash` in mono `xs` `muted-foreground`, state words `sm` in state color. Line 2, 20 px: failure reason `sm` `muted-foreground`: slot, diagnostic code, JSON pointer and strike count with time span. Line 3: actions, right aligned, 24 px buttons, gap 2u. Rows separate with a 1 px `border`. |
| Reset (isolated) | Clears the 3 strikes for this exact `(plugin_id, content_hash)` and loads it again. If it fails 3 more times it is isolated again. Outline button. |
| Reload (isolated, rolled back) | Reads the plugin files again and runs the 4 stage `plugin_reload`. A new content hash starts with zero strikes. A new hash that needs trust goes to Needs trust instead. `secondary` button. |
| Overflow `[...]` | Disable for this session, Copy diagnostics, Copy plugin path. The browser client never asks the host to open a folder. |
| Review trust | Opens the trust modal (section 13.1) for that plugin. |
| Details (rolled back) | Expands the 4 stage result (section 8.4) in place. |
| Live update | Rows update in place while open. A row that becomes healthy fades out after 1 s into the folded group. |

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
| Geometry | 24 px, padding 0 2u, gap 2u, `card` fill, 2 px left rule in the state color, bottom 1 px `border`. Buttons 20 px ghost. |
| Strike 1 and 2 | `(!)` icon and the first sentence `sm` weight 500 `status-warning` (5.25 Light, 6.55 Dark on `card`), rest `sm` `foreground`. Rule `status-warning`. |
| Strike 3 (isolated) | `(x)` icon and text in `status-error` (5.24 Light, 6.59 Dark on `card`). Rule `status-error`. `Details` moves into the popover. Every slot of that plugin hash shows this strip in place of its content. |
| Strike meter | Three 6 px dots, gap 1u. Filled dots in the state color, empty dots as a 1 px ring in `input` (3.13 Light, 3.13 Dark on `card`). Accessible name "2 of 3 failures". Tooltip "The plugin is isolated after 3 failures in a row." The meter is part of the `Plugin health` hit area. |
| Counting | Strikes count consecutive failed render passes for one `(plugin_id, content_hash)`. One pass that fails in many instances counts once. The count resets to 0 only when the state is not `breaker_open` and the pass evaluated at least one instance of the plugin and none failed (`evaluated > 0` and `failed == 0`). A pass that evaluated nothing (hidden tabs, `breaker_open`, `needs_trust`, `rolled_back`) leaves the count as it is. |
| Details | Expands the strip downward (160 ms) to show the diagnostic: stage, code, JSON pointer and message in `code`, plus "First failed 12:03, last 12:04". |
| Text width | The plugin title truncates first, then the second sentence. Icon, meter and buttons never truncate. |
| Slot without a host default | `sidebar.*` and `panel.bottom` tabs of a plugin have no default view. Below the strip the body shows "This panel is off until the plugin renders again." in `sm` `muted-foreground`. |
| `stage.main` | Same strip in the place of the reload strip (section 8.4), 32 px high, with `Reset layout` before `Plugin health`. The stage shows the `default` template (14.8). |

Nested and repeated failures:

| Case | Rule |
|---|---|
| Nested in one plugin | The boundary is the outermost failing node of a contribution. One strip per contribution instance. Strips never stack inside one another. |
| Nested across plugins | A contribution inside another plugin's view (a `render.tool` card inside a plugin stage layout) falls back alone. If the outer contribution then fails, its fallback replaces the subtree and the inner strip disappears with it. |
| One plugin failing in many instances | In list slots (`render.node`, `render.tool`, `render.blob`, `composer.dock`) the first visible instance shows the full strip with "and 12 more" after the first sentence. The other instances show only a 16 px `(!)` icon in their card header in the state color, with the same tooltip and click target. |
| Inline bar slots | `statusbar.items`, `topbar.items` and `tool.card.actions` have no room for a strip. A failed item becomes a 16 px icon button in the state color with the tooltip "<plugin_id> failed. Open plugin health." |
| Several plugins in one panel slot | Each tab has its own strip. The tab icons of 6.3.1 show which tabs failed. |

#### 8.3.2 Jump to plugin health

| Action | Result |
|---|---|
| `Plugin health`, the strike meter, a failed inline icon, the owner label (6.3.1) | Opens the Ring 0 health popover (section 8.2) anchored on the capsule, scrolls to the row of that `(plugin_id, content_hash)`, and highlights it with an `accent` fill that fades out over 600 ms (none under reduced motion). Focus moves to the first action of the row: `Reset` for isolated, `Details` for rolled back, `Reload` for degraded. |
| Popover already open | It scrolls and highlights without closing. |
| Row gone | When the plugin recovered before the click, the popover opens at the top with the toast "repo.check is healthy again." |
| Close | `Esc` closes the popover and returns focus to the strip button that opened it. |

#### 8.3.3 Data contract

```json
{"slot_panels": {
  "sidebar.right": {
    "open": true, "presentation": "docked", "size": 320, "active_tab": "repo.check/lint",
    "tabs": [
      {"tab_id": "host:tree", "owner": "host", "title": "Tree"},
      {"tab_id": "repo.check/lint", "owner": "plugin", "plugin_id": "repo.check",
       "content_hash": "3f9a1c2b...", "title": "Lint", "health": "degraded"},
      {"tab_id": "cov.view/main", "owner": "plugin", "plugin_id": "cov.view",
       "content_hash": "9d40e8a5...", "title": "Coverage", "health": "healthy"}],
    "overflow": ["cov.view/main"], "hidden": []}},
 "slot_fallbacks": [
   {"slot": "sidebar.right", "tab_id": "repo.check/lint", "plugin_id": "repo.check",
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

When `plugin_reload` fails at any stage and the host keeps the last known good snapshot, a non blocking strip appears at the top of `stage.main`, between the stage header row and the transcript. It pushes the transcript down by its height. It never overlays content, never takes focus, and does not stop a run.

```text
+ ! canvas-view reload failed at stage 3 of 4 (self test). Still running 9d40e8a.   [Details] [Reload] [x] +
```

| Part | Spec |
|---|---|
| Geometry | Height 32 px, padding 0 3u, full stage width, radius 0, bottom 1 px `border`. Same visual family as the slot fallback strip (section 8.3): `muted` fill, 2 px left rule `status-warning`. |
| Text | Icon and "canvas-view reload failed" `sm` weight 500 `status-warning` (4.99 Light, 5.93 Dark on `muted`). Rest `sm` `foreground`. Hash in mono. Truncates the middle part first, buttons never truncate. |
| Several failures | One strip only: "2 plugin reloads failed. Still running the last good versions." Details lists them. |
| Details | Expands the strip downward (animate 160 ms) to show the 4 stages as a row of steps: `Validate`, `Handshake`, `Self test`, `Swap`. Passed steps: `status-success` check. Failed step: `status-error` cross and the diagnostic with its JSON pointer in `code`. Not reached steps: `muted-foreground` dot. |
| Reload | Runs `plugin_reload` again. While running, the strip shows a 12 px spinner and "Reloading", buttons disabled. |
| Dismiss `[x]` | Hides the strip until the next failure of a different hash. The capsule keeps Rolled back until a reload succeeds. |
| Clears | On a successful reload of that plugin, the strip turns to "canvas-view reloaded. Now running 2be91f0." with a `status-success` rule for 3 s, then collapses (160 ms). |
| Agent self repair | A reload started by the agent mid run uses the same strip. It shows "started by the agent" in `xs` `muted-foreground` after the hash. |

## 9. Phase 0 screens

### 9.1 Recovery page (`/recovery`)

Static HTML and CSS served by the harness before any plugin loads. No Wasm. Every action is a plain form `POST` so the page works with scripts disabled. It links `recovery-theme.css`, which carries the same tokens, and follows the system color scheme.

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
| Static bar | Same tokens and height as the Ring 0 bar. Shows the app mark, the title and two links: `Open app` (`/`) and `Safe app` (`/?safe=1`). |
| Section cards | `card` fill, 1 px `border`, radius-lg, padding 4u, title `lg` weight 600 |
| Status rows | Label `muted-foreground`, value `foreground`, lights in status colors with a word next to each |
| Plugin table | Rows 36 px, mono hash, state word in its status color. Enabled column is a native checkbox styled as a toggle inside a form with a submit button labelled `Apply` per row (works without scripts). |
| Breaker log | `code` block, newest first, 50 entries, horizontal scroll |
| Buttons | Primary `Open in safe mode`. Secondary for the rest. `Disable all project plugins` asks for confirmation on a second page (no scripts). |

States: empty ("No plugins installed. Nothing to recover." with `Open app`), registry unreadable (`status-error` card: "The plugin registry could not be read. Core features keep working without plugins." plus `Download diagnostics`), action done (top banner in `status-success`, for example "lint-panel disabled. Reload the app to apply."), action failed (banner in `status-error` with the server message).

Keyboard: native tab order only, visible focus ring `ring` 2 px. No custom shortcuts on this page.

### 9.2 Ring 0 bar

Specified in section 8.1. It is the first host element painted after boot and the last one removed.

### 9.3 Transcript (`Host(Transcript)`)

A virtual list of nodes on the path `root` to `branch.head_node_id` of the active branch. Content column max width 860 px, centered in `stage.main`, padding 4u.

```text
+--------------------------------------------------------------------------+
|  You                                               < 2 / 3 >  12:03      |
|  Add a retry with backoff to fetch() and keep the tests green.           |
|                                                                          |
|  > Thinking  1.2k tokens  8 s                                            |
|                                                                          |
|  I will read the client and the tests first.                             |
|                                                                          |
|  +-- read  src/net.rs  L1-120 ---------------------- (v) Done  [Raw] --+ |
|  |  ...                                                                 | |
|  +----------------------------------------------------------------------+ |
|  +-- Tool calls  3 parallel ------------------------------------------+ |
|  |  (v) read  tests/net.rs                                            | |
|  |  (v) bash  cargo test -p net                                       | |
|  |  (~) edit  src/net.rs                               Running 4 s    | |
|  +----------------------------------------------------------------------+ |
|                                                                          |
|  [image 320 x 200]  screenshot.png  PNG  184 KB                          |
|                                                                          |
|  The retry is in place. Streaming text continues here|                   |
|                                                                          |
|  (~) Running  14 s  2 tools           Esc to stop                        |
+--------------------------------------------------------------------------+
                                       [ Jump to latest  v ]
```

Node rendering:

| Node kind | Rendering | Tokens |
|---|---|---|
| `user` | Header row: "You", inline fork pointer when the parent has more than one user child, time. Body `base`. Attachments as 64 px thumbnails. | Header `muted-foreground` `sm`, body `foreground` |
| `reasoning` | Disclosure, closed by default: "Thinking", token count, duration. While streaming: open with the last 3 lines in `muted-foreground` italic and a pulsing dot. Collapses when text starts. | `muted-foreground`, body `sm` |
| `text` | `markdown`. While streaming: block caret at the end. | `foreground` |
| `tool_call` and `tool_result` | One tool card per call (section 9.4). Calls from one generation group into a "Tool calls N parallel" frame when N is above 1. | Section 9.4 |
| image handle (blob in `node_blob`) | `image` with max 320 by 240, caption with name, MIME and size. Click opens a full viewer with zoom. | Caption `muted-foreground` `xs` |
| `override` | The edited result with a badge "Edited by you" and a link "Show original" | Badge `default` tone |
| `config` | 20 px divider row: "Context sections changed: rules, skills" | `muted-foreground` `xs`, rule `border` |
| `compaction`, `summary` | Divider row "Compacted 42 earlier nodes" with a disclosure to show the summary | `muted-foreground` |
| `inject` | Row "Added by plan-verify: Verify step required" with a plugin icon | `muted-foreground` `sm` |
| interrupted (`meta.interrupted`) | Normal rendering plus a capsule "Interrupted" | `status-warning` |

Vertical rhythm: 4u between turns, 2u between nodes of one turn, 1u inside a parallel tool frame.

Run footer (the last row while a run is active): spinner, "Running", elapsed seconds, count of tools, and the hint "Esc to stop". After stop: "Stopped. Partial text kept." in `status-warning`.

Streaming and scroll: the list follows the tail while the user is at the bottom. Any upward scroll pins the position and shows "Jump to latest" (pill, `secondary`, bottom center, `End`). New content never shifts the visible rows: the scroll anchor is the first fully visible node.

States:

| State | Spec |
|---|---|
| Empty session | Centered block: title "Start with a task" (`xl`), three hints with shortcuts: `Enter` send, `/` commands, `Mod+Shift+T` tree. |
| Loading history | 6 skeleton rows in `muted`, heights 20, 64, 20, 120, 20, 48 px. No spinner. |
| Event stream lost | 28 px strip at the top of the transcript in `status-warning`: "Reconnecting. Events resume from where they stopped." It disappears on reconnect with no content jump. |
| Load error | Card in `status-error`: "This session could not be loaded." with `Retry` and `Open recovery`. |

Keyboard: `Mod+Up` and `Mod+Down` jump between user turns, `j` and `k` move node focus when the transcript has focus, `Enter` on a tool card toggles it, `[` and `]` on a user node switch the inline fork pointer, `e` on a user node edits it (section 9.5), `c` copies the focused node, `End` jumps to latest.

### 9.4 Tool cards

#### Host chrome (cannot be replaced)

Every tool card, built in or plugin rendered, sits in the same host frame:

```text
+-- [icon] edit  src/net.rs                    +12 -3   1.4 s   (v) Done   [Raw] [...] --+
|                                                                                         |
|   ViewSpec body (render.tool:edit), or the raw output when [Raw] is on                  |
|                                                                                         |
+-----------------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Frame | `card` fill, 1 px `border`, radius `radius`. Left rule 2 px in the status color for failed, denied, sandbox failure and unknown states. |
| Header | 32 px, padding 0 3u. Icon 16 px, tool name weight 500, primary argument in mono `sm` (path or command, middle truncated), then `tool.card.actions:<name>` items, duration, status capsule, `[Raw]`, overflow menu. |
| Status capsule | Pill 20 px, padding 0 2u, `xs` weight 500, icon plus word, status color for icon, word and 1 px outline on `card`. Always drawn by the host from `exec.state` and the outcome. |
| `[Raw]` | Ghost icon button with text "Raw". Toggles the body between the `ViewSpec` and `Host(ToolCardRawOutput)`. Always present. Shortcut `r` with the card focused. |
| Body | Padding 2u 3u 3u. Collapsed by default when the result is longer than 12 lines and the card is not the latest. |

Capsule words:

| Condition | Capsule | Token |
|---|---|---|
| Awaiting approval | Needs approval | `status-warning` |
| Executing | Running and elapsed seconds | `status-running` |
| Done | Done | `status-success` |
| Done with non zero exit or tool error | Failed | `status-error` |
| Guard denied | Denied | `status-denial` |
| OS sandbox refused | Blocked by sandbox | `status-denial` |
| Sandbox runner broke | Sandbox failed | `status-error` |
| Stopped by the user or a crash | Interrupted | `status-warning` |
| Intent found after restart | Unknown, verify | `status-warning` |
| Branched away before execution | Skipped | `status-skipped`, dashed outline |
| Receipt taken from another branch | Done, plus badge "Adopted from main" | `status-success` |

A plugin card that renders "pass" while the host capsule says Failed keeps the Failed capsule and the red rule. The plugin cannot reach the header.

#### Data contracts (`ui_details`)

| Tool | Fields under `$doc` |
|---|---|
| `read` | `path`, `language`, `start`, `end`, `total_lines`, `content`, `truncated` |
| `edit` | `path`, `language`, `before`, `after`, `added`, `removed` |
| `write` | `path`, `language`, `created`, `bytes`, `before`, `after` |
| `bash` | `command`, `cwd`, `exit_code`, `ok`, `duration_ms`, `stdout`, `stderr`, `has_stderr`, `truncated`, `policy` |

`ok` is `exit_code == 0` computed by the tool so that badge tone does not need an expression.

#### `read`

```text
[file] src/net.rs   L1-120 of 342   truncated
> Preview
  1  use std::time::Duration
  2  ...
```

```json
{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "read"},
  "local": {"open": false},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "file", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "L${$doc.start}-${$doc.end} of ${$doc.total_lines}", "tone": "muted"},
      {"kind": "badge", "label": "truncated", "tone": "warning", "when": "$doc.truncated"}
    ]},
    {"kind": "disclosure", "bind_local": "open", "title": "Preview", "default_open": false,
     "child": {"kind": "scroll", "max_height": 320,
       "child": {"kind": "code", "content": "${$doc.content}", "language": "${$doc.language}"}}}
  ]}
}
```

#### `edit`

```text
[pencil] src/net.rs   +12   -3
  @@ 40 @@
  40   let client = Client::new()
- 41   let res = client.get(url).send()
+ 41   let res = retry(3, || client.get(url).send())
```

```json
{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "edit"},
  "local": {},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "pencil", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "+${$doc.added}", "tone": "success"},
      {"kind": "badge", "label": "-${$doc.removed}", "tone": "danger"}
    ]},
    {"kind": "scroll", "max_height": 480,
     "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}", "path": "${$doc.path}"}}
  ]}
}
```

#### `write`

```text
[file-plus] docs/retry.md   created   2.1 KB
> Content
```

```json
{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "write"},
  "local": {"open": false},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "icon", "name": "file-plus", "tone": "muted"},
      {"kind": "button", "label": "${$doc.path}", "tone": "muted",
       "action": {"kind": "open", "target_kind": "file", "target_expr": "$doc.path"}},
      {"kind": "badge", "label": "created", "tone": "success", "when": "$doc.created"},
      {"kind": "badge", "label": "overwritten", "tone": "warning", "when": "!$doc.created"},
      {"kind": "badge", "label": "${$doc.bytes} bytes", "tone": "muted"}
    ]},
    {"kind": "disclosure", "bind_local": "open", "title": "Content", "default_open": false,
     "when": "$doc.created",
     "child": {"kind": "scroll", "max_height": 320,
       "child": {"kind": "code", "content": "${$doc.after}", "language": "${$doc.language}"}}},
    {"kind": "scroll", "max_height": 480, "when": "!$doc.created",
     "child": {"kind": "diff", "before": "${$doc.before}", "after": "${$doc.after}", "path": "${$doc.path}"}}
  ]}
}
```

#### `bash`

```text
$ cargo test -p net                                   in ~/demo-repo
exit 0   12.4 s   workspace-write   no network
[ stdout ] [ stderr ]
  running 14 tests ...
```

```json
{
  "version": 1,
  "slot": {"slot": "render_tool", "name": "bash"},
  "local": {"stream": "stdout"},
  "root": {"kind": "col", "gap": 6, "children": [
    {"kind": "code", "content": "$ ${$doc.command}", "language": "shell"},
    {"kind": "row", "gap": 8, "align": "center", "children": [
      {"kind": "badge", "label": "exit ${$doc.exit_code}", "tone": "success", "when": "$doc.ok"},
      {"kind": "badge", "label": "exit ${$doc.exit_code}", "tone": "danger", "when": "!$doc.ok"},
      {"kind": "text", "value": "${$doc.duration_ms} ms", "tone": "muted"},
      {"kind": "badge", "label": "${$doc.policy}", "tone": "muted"},
      {"kind": "badge", "label": "output truncated", "tone": "warning", "when": "$doc.truncated"}
    ]},
    {"kind": "tabs", "bind_local": "stream", "tabs": [
      {"id": "stdout", "label": "stdout",
       "content": {"kind": "scroll", "max_height": 360,
         "child": {"kind": "code", "content": "${$doc.stdout}", "language": "text"}}},
      {"id": "stderr", "label": "stderr",
       "content": {"kind": "scroll", "max_height": 360,
         "child": {"kind": "code", "content": "${$doc.stderr}", "language": "text"}}}
    ]}
  ]}
}
```

While running, `$doc` streams from the branch live document at about 100 ms and the stdout tab follows the tail. When `has_stderr` is true and the exit code is non zero, the host sets `local.stream` to `stderr` on first render.

#### Built in card actions

```json
{
  "version": 1,
  "slot": {"slot": "tool_card_actions", "name": "bash"},
  "local": {},
  "root": {"kind": "row", "gap": 4, "children": [
    {"kind": "button", "label": "Copy command", "tone": "muted",
     "action": {"kind": "copy", "text_expr": "$doc.command"}}
  ]}
}
```

`read`, `edit` and `write` contribute "Copy path" the same way. Each built in contribution passes `validate_view_spec` and is registered under `Origin::Core`.

#### Card states

| State | Body |
|---|---|
| Arguments streaming | Header shows the tool name and "preparing". Body shows the partial arguments in `code` at 60 percent opacity. |
| Needs approval | Host approval footer stays visible in every mode. With `[Raw]` on, the content region shows frozen `final_args`, fingerprint and Copy above the footer. |
| Running | Built in body with live data. `bash` shows the output tail. |
| Done | Built in body |
| Failed | Built in body plus a red left rule. `bash` opens on stderr. |
| Denied, blocked, sandbox failed | Section 10 |
| Interrupted | Body with whatever data arrived and a footer "Stopped before completion" |
| Unknown, verify | A local receipt offers `Mark as done` and `Run again` with "This call may have run before the restart. Check its effects." An imported receipt says "Archived outcome is unknown." Its footer has no local execution actions. |
| Skipped | No body. One line: "Skipped: the user branched before execution." |
| View failed | Default host view plus the folded warning strip (section 8.3) |

#### Pending approval with `[Raw]` on

```text
+-- [>] bash  touch ok.txt                               (!) Needs approval  [Raw*] --+
|  Arguments (frozen)                                  fp 7c1e90ab44d2e8f1  [Copy]  |
|  +------------------------------------------------------------------------------+ |
|  | {                                                                            | |
|  |   "command": "touch ok.txt",                                                 | |
|  |   "timeout_ms": 120000                                                       | |
|  | }                                                                            | |
|  +------------------------------------------------------------------------------+ |
|  ------------------------------------------------------------------------------- |
|  Approval required before running this tool.            [Allow once]  [ Deny ]   |
+------------------------------------------------------------------------------------+
```

| Rule | Spec |
|---|---|
| Footer independence | The card body splits into a content region and a host footer region. The footer is drawn after the content in every body mode (summary, `ViewSpec`, raw, slot fallback) and is never inside a branch that can return early. |
| Footer geometry | Height 40 px, fixed, measured once in `measure_tool_entry`. Top divider 1 px `border` at the footer top, inset 0 in the body width. Buttons 24 px high, vertically centered (8 px above and below). Hit rects are the button rects extended 4 px up and down (32 px tall), which stays inside the footer because the content region ends 8 px above the divider. Allow 96 x 24, Deny 72 x 24, gap 2u, right aligned to the body right edge. Prompt text `xs` weight 500 `status-warning` left aligned, truncates before the buttons. |
| Content region | Height = body height minus 40. The raw `code-background` fill covers only this region, never the footer. |
| Raw content while awaiting approval | Title row 20 px: "Arguments (frozen)" `sm` weight 500 `foreground`, the approval fingerprint (first 16 characters, prefixed "fp") in mono `xs` `muted-foreground`, and a 24 px `[Copy]` ghost button that copies the full JSON. Below it, `record.final_args` pretty printed with 2 space indent in mono `sm` on `code-background` (`code-foreground`), padding 1u 2u. |
| Raw content after the run | Unchanged: `raw_output`. The `Arguments (frozen)` block stays above it, folded to one line, for every call that went through approval. Once `pending_approval` is none the folded line drops the fingerprint and shows only "Arguments (frozen)" and Copy. |
| Height cap | At most 16 lines in the content region. Longer content scrolls inside the region with a 4 px scrollbar. The card height does not change with the scroll position. `measure_tool_entry` counts the argument lines (not `raw_output` lines) while the call awaits approval, so the card does not jump when `[Raw]` toggles. |
| Toggle stability | Toggling `[Raw]` keeps the footer at the same screen position when the content height is equal, and keeps the card top anchored when it differs (transcript scroll anchor on the card top). Focus stays on the card. |
| `[Raw]` on state | `accent` fill, `accent-foreground` text (10.49 Light, 10.82 Dark), 1 px `ring` outline. Off: ghost with `muted-foreground` text. Exposes pressed state to assistive tech. |
| Keys | `r` toggles Raw (unchanged, host owned). With the card focused, `Tab` moves Raw, Copy, Allow once, Deny in that order. `Enter` on Deny denies. `Enter` on Allow once approves only after the card has been focused for 500 ms, so a key held while the card scrolls into focus cannot approve. Events with `key.repeat` set are ignored for both `Enter` and `Mod+Enter`. `Mod+Enter` with the card focused also approves after the same 500 ms. |
| Same rule for Unknown | The Unknown footer ("This call may have run before the restart.", `Mark as done`, `Run again`) follows the same footer contract and also stays visible with `[Raw]` on. |

### 9.5 Tree navigation, revert and fork

Vocabulary used in the interface: **branch** (a named head), **head** (where the next message attaches), **checkout** (make a branch active), **fork** (new branch at a node), **move head** (revert the active branch to an earlier node). None of these create nodes or start runs.

#### Tree view (`sidebar.right`)

```text
+-- Tree ------------------------------------- [Fork] [...] --+
|  Branch  fix-timeout  v                                     |
|                                                             |
|  *  You  Add a retry with backoff to fetch()                |
|  |  *  read  src/net.rs                                     |
|  |  *  Tool calls 3                                         |
|  |  *  read tests/net.rs          (v)                       |
|  <>  bash cargo test -p net      (v)    shared              |
|  |\                                                         |
|  | o  edit src/net.rs            (~)    main                |
|  | o  You  Now add jitter                main   2 ahead     |
|  |                                                          |
|  *  You  Skip the edit, add a timeout first                  |
|  *  It adds a 5 s timeout...           HEAD  fix-timeout    |
|                                                             |
|  o  tip  You  Try reqwest instead      (unnamed)  [Name]    |
+-------------------------------------------------------------+
```

| Glyph | Meaning | Token |
|---|---|---|
| `*` filled dot, solid rail | Node on the active path | `tree-branch-active` |
| `o` hollow dot, thin rail | Node on another branch | `muted-foreground` |
| `<>` diamond | Shared ancestor where branches diverge | `tree-branch-ancestor` |
| `HEAD` pill | Head of the active branch | `primary` outline pill |
| branch label | Branch whose head is in that subtree, with "N ahead" | `muted-foreground` |
| `tip (unnamed)` | Leaf no branch points to (left behind by a head move) | `muted-foreground`, `[Name]` turns it into a branch |

Rows are 24 px, `sm`, indented 12 px per fork level. Turns collapse to one row per user message by default. `Right` expands a turn to its nodes. Long runs of one branch fold to "8 more" rows. Selection uses `sidebar-accent` with `sidebar-accent-foreground`.

#### Actions and their exact effect

| Action | Trigger | Effect | Feedback |
|---|---|---|---|
| Checkout branch | Branch menu, `Enter` on a branch label, inline fork pointer | `session.active_branch` changes. 0 nodes, 0 runs. | Transcript swaps in one frame. Toast: "On fix-timeout. Nothing was rerun." |
| Fork here | `f` on a node, `Fork` button | New `branch` row with `head` at the node, made active. 0 nodes, 0 runs. | Inline rename field on the new branch, default name `branch-N`. Composer label: "Continue from: <node summary>". |
| Move head | `Enter` on a node of the active branch, confirm with `Enter` | Active branch head moves to the node with a CAS on `expected_head`. 0 nodes, 0 runs. The old tip stays visible as an unnamed tip. | Toast: "Head moved. The previous tip is kept in the tree. Mod+Z to undo." |
| Undo head move | `Mod+Z` within the session while the tree or transcript has focus | Restores the previous head with the same CAS | Toast: "Head restored." |
| Edit a user message | `e` on a user node, or `Up` in an empty composer | Composer opens with the message text. Sending creates a sibling node under the same parent on a new branch. | Inline fork pointer appears on the message: `< 2 / 2 >` |
| Name a tip | `[Name]` | New branch row pointing at the tip | Rename field |

Head conflicts: if the CAS fails because another client moved the branch, the tree reloads and a toast reads "This branch moved elsewhere. The tree is up to date." Nothing is retried on the user's behalf.

#### Inline fork pointer (transcript)

```text
You                                         < 2 / 3 >  fix-timeout
```

Shown on a user message whose parent has more than one user child. `<` and `>` (or `[` and `]` with the message focused) check out the branch whose head descends from the previous or next sibling. If several branches descend from that sibling, a menu lists them with their heads. If none does, the pointer checks out an unnamed tip and offers `[Name]`. Each step is O(1): it changes `active_branch` only. Arrow buttons are 20 px ghost buttons, counter in `muted-foreground` `xs`, branch name in `tree-branch-active`.

#### Head state machine

```text
          checkout / fork / move head (CAS)
  IDLE ------------------------------------> SWITCHING
   ^                                           |   |
   |            ok: new head rendered          |   | stale: expected_head mismatch
   +-------------------------------------------+   v
   ^                                          CONFLICT -- reload tree --> IDLE
   |
   |   send message                     run ends (done, stopped, failed)
  IDLE --------------> RUNNING(branch) -------------------------------> IDLE
                          |
                          | checkout another branch: allowed, run continues on its own branch
                          v
                       IDLE(other branch) with run chip "main running" in the Ring 0 bar
```

A run belongs to the branch it started on. Its late output is fenced by `run.epoch` and only ever lands on that branch.

#### Parallel tools: branching between results

Scenario: the model called `A`, `B` and `C` in parallel. `A` and `B` returned. The user forks at `result(B)`.

```text
+-- Tool calls  3 parallel  2 settled before this branch -----------------------+
|  (v) read  tests/net.rs                                     shared with main  |
|  (v) bash  cargo test -p net                                shared with main  |
|  ( ) edit  src/net.rs                          Not run on this branch         |
|        Result ready on main, done in 2.1 s.  [Adopt result]  [Run here]       |
|        If you send a message now, this call is recorded as Skipped.           |
+-------------------------------------------------------------------------------+
```

| C on the original branch | Row on the new branch | Actions |
|---|---|---|
| Done (`exec.state = done`) | "Result ready on main" | `Adopt result` (`a`): appends a `tool_result` from the stored receipt. 0 reruns. Capsule Done plus badge "Adopted from main". `Run here` (`R`): runs C on this branch after the normal approval gates. |
| Still running | "Running on main" with a spinner in `status-running` | `Run here`. When C finishes on main, the row changes to "Result ready on main" with one 600 ms highlight, and `Adopt result` appears. Nothing is adopted automatically. |
| Failed, denied | "Failed on main" or "Denied on main" in the matching color | `Run here` only. A failed receipt is never adopted. |
| Not started | "Not run" | `Run here` |

If the user sends a message while C is unsettled on this branch, the projection records `tool_result(C, is_error = true, "[Skipped: user branched before execution]")`. The row becomes:

```text
|  (-) edit  src/net.rs     Skipped   user branched before execution            |
```

Late receipt after skip: if C completes on main afterwards, the skipped row gains a second line in `muted-foreground`: "A result arrived on main after this branch skipped it. [View on main]". The skipped record never changes and the late result never enters this branch.

Shared rows carry the "shared with main" tag in `muted-foreground` and the `tree-branch-ancestor` diamond in the tree, so the user sees which results both branches reuse.

#### Shortcuts

| Key | Context | Action |
|---|---|---|
| `Mod+Shift+T` | Global | Focus the tree (opens the drawer on narrow screens) |
| `/tree` | Composer | Same as `Mod+Shift+T` |
| `Up`, `Down` | Tree | Move along visible rows |
| `Left`, `Right` | Tree | Collapse or expand a turn |
| `[`, `]` | Tree or user message | Previous or next sibling branch at the nearest fork |
| `Enter` | Tree, branch label | Checkout |
| `Enter`, then `Enter` | Tree, node on the active path | Move head (second `Enter` confirms, `Esc` cancels) |
| `f` | Tree or transcript node | Fork here |
| `n` | Tree branch or tip | Rename or name |
| `a`, `R`, `s` | Unsettled parallel row | Adopt result, run here, mark skipped |
| `Mod+Z` | Tree or transcript | Undo the last head move |
| `Esc` | Tree | Return focus to the composer |

### 9.6 Composer (`Host(Composer)`) and `composer.dock`

The composer is a native DOM `<textarea>` that GPUI positions and sizes every frame. GPUI draws the frame, the attachment row and the footer around it.

```text
+-- composer.dock (0 px when empty, each strip 28 px, at most 3 visible then "+N") -+
| [plan-verify]  Step 2 of 3: Verify    [Open]                                       |
+------------------------------------------------------------------------------------+
| [thumb 64] [thumb 64 uploading 40%] [thumb 64 failed (!) Retry]                    |
|                                                                                    |
| Ask, or type / for commands                                                        |
|                                                                                    |
+------------------------------------------------------------------------------------+
| [b] fix-timeout  from "Skip the edit, add a timeout first"   model v   [Send  Enter]|
+------------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Frame | `background` fill, 1 px `input` border, radius-lg, margin 3u from the stage bottom. Focus: border `ring` plus 3 px `ring` at 25 percent alpha. |
| Textarea | Transparent, `base` text, padding 3u, min 3 lines (60 px), grows to 40 percent of the stage height, then scrolls. Placeholder `muted-foreground`. |
| Attachment row | Shows when attachments exist. 64 px thumbnails, radius `radius`, 1 px `border`, remove button on hover. Uploading: `status-running` progress ring. Failed: `status-error` icon with `Retry`. Non image files: 64 px file tile with extension and size. |
| Footer | 32 px. Left: head chip (branch and "from <node summary>" when the head is not the latest node of the branch). Middle: model menu. Right: Send button (`accent` tone). While a run is active on this branch the button becomes Stop (`danger` tone) with the hint `Esc`. |
| `composer.dock` | List slot above the frame. Each contribution is one strip, 28 px, `muted` fill, radius `radius`, inline bar layout. Zero height and no gap when empty. Collapses to "+N more" after 3. |

Input rules:

- `Enter` sends. `Shift+Enter` inserts a newline. During IME composition (`isComposing` or key code 229) `Enter` confirms the candidate and never sends.
- `Esc` stops the run on the active branch (reserved, plugins cannot bind it). With no run, `Esc` clears a pending slash menu, then blurs.
- `Up` in an empty composer edits the last user message on this branch (section 9.5).
- `/` at the start opens the command menu. The menu uses `popover`, a 1 px `border`, radius-lg and 4 px inner padding. It sits one spacing unit above the Composer and is as wide as the Composer up to 420 px. It shows up to eight 28 px rows and scrolls when more match. Selection uses `accent`. Command names use `popover-foreground`. Descriptions align to the same baseline and clip at the right edge. The menu stays below Ring 0 and security dialogs.
- Built-in commands come first in their existing order. Project commands from the active registration match the prefix without regard to ASCII case, ordered by name and then plugin ID. A built-in name keeps its row. When two plugins use the same name, the first plugin ID supplies the row.
- Arrow keys move through the matches and keep the selected row visible. `Tab` completes the command name. `Enter` or click on a project command expands its prompt into the focused Composer. Send also expands an exact command name. The text after the command name is available in the template as `$doc.args`. Without a template, selection completes the name. Draft attachments stay attached. The user reviews the expanded text and presses Enter or Send again to submit it through the regular Composer. Expanded text is not interpreted as a second command.
- A declared shortcut targets a command in the same plugin and opens it in the empty Composer. Ring 0 keys, host shortcuts, text editing and IME composition keep priority. Safe mode, a security dialog, disabling a plugin and changing to an address without its active registration remove access to the affected project commands and shortcuts.
- Paste or drop of an image creates an upload lease, shows the thumbnail at once and uploads in the background. Send waits for pending uploads and shows "Uploading 1 file" on the button.
- Drag over the stage shows a drop target: dashed 2 px `ring` border and "Drop to attach" in `foreground` on `accent`.
- The draft survives branch switches, layout changes and slot reloads. It is stored per session and branch.
- A turn paused for input shows “Paused. Add a message to resume.” in the Composer and replaces Send with Resume. Resume submits the draft and attachments to the parked turn through its resume key. Stop and `Esc` cancel that turn. A turn waiting on tool approval keeps the existing approval controls and does not offer Resume.
- A pending approval from a child task appears in a host card above the Composer, in the same column. The card identifies the child task and tool, shows the frozen arguments, and uses the existing Raw, Copy frozen arguments, Allow once and Deny controls. It shows the first pending child approval and advances to the next when settled. The card stays out of the branch path and returns after reconnect while its approval remains pending. Cancellation or settlement removes the card.

States:

| State | Spec |
|---|---|
| Idle | Placeholder, Send disabled until text or an attachment exists |
| Run active | Stop button, footer shows "Running 14 s". Typing is allowed. Sending queues the message after the run with a "Queued" chip that can be removed. |
| Offline | Send disabled, footer note "Offline. Your draft is kept." in `status-warning` |
| Approval open | Composer stays visible under the overlay and does not take focus |
| Head not at branch tip | Head chip in `primary`: "Continue from <node>". Sending appends there. |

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
| Capsule | "(#) Blocked by sandbox", `status-denial`, shield | "(x) Sandbox failed", `status-error`, cross |
| Left rule | 2 px `status-denial` | 2 px `status-error` |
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
| Summary | `base` `card-foreground`. "The sandbox refused 1 operation." or "The sandbox refused 3 operations." |
| Denial rows | Up to 5 rows, 24 px. Column 1 (64 px): `read`, `write`, `network` or `unknown`, `sm` weight 500 `status-denial`. Column 2: target in mono `sm`, home shown as `~`, middle truncated. Column 3 right aligned: the OS message (`Operation not permitted`, `Permission denied`, `Read-only file system`) in `sm` `muted-foreground`. A protected target adds the tag "protected" in `status-error` `xs` weight 500 before column 3. More than 5 rows collapse into "and 4 more" (`sm`, `primary`). |
| Policy row | Label "Policy" `sm` `muted-foreground`. Values `sm` `foreground` separated by 3u: mode word (Read only, Workspace write, Full access), "network off" or "network on", "N protected paths". Hover on the last shows the list. |
| Details | Disclosure, closed by default. Shows backend (Seatbelt or Landlock with seccomp), exit code and each `stderr_excerpt` in `code` (`code-background`, mono `sm`, max 6 lines). |
| Footer | 40 px, top divider 1 px `border`, buttons 24 px high, radius-sm, `xs` weight 500, gap 2u, right aligned. `Copy details` ghost. `Keep denied` outline (`border`, `foreground`). `Allow once...` `primary` fill. The trailing dots mean it opens a review dialog. It never allows directly. |
| No grant | When `grant` is absent the footer shows only `Copy details`, and the summary gets a second line "No single permission would fix this, so allow once is not offered." in `sm` `muted-foreground`. |
| Keep denied | Records the decision, removes `Keep denied` and `Allow once...`, and shows a badge "Kept denied" in `status-skipped` next to the capsule. The capsule stays Blocked by sandbox. |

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
   |                              [ Keep denied ]   [ Allow once  Mod+Enter ] |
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
   |                         [ Keep denied ]   [ Allow read once  Mod+Enter ] |
   +--------------------------------------------------------------------------+
```

| Variant | Title | Adds lines | Approving button | Arm delay | Extra gate |
|---|---|---|---|---|---|
| Write outside the writable roots | Allow once? | `status-denial` | "Allow once", `primary` | 500 ms | None |
| Network | Allow network once? | "network on" in `status-denial`, plus "Reaches any host" `sm` `muted-foreground` | "Allow once", `primary` | 500 ms | None |
| Protected read | Allow reading a protected path? | `status-error` | "Allow read once", `destructive` fill, `destructive-foreground` (4.84 Light, 6.53 Dark) | 1500 ms | Checkbox must be ticked. `Mod+Enter` does nothing until it is. |

| Part | Spec |
|---|---|
| High risk callout | `muted` fill, radius-sm, 2 px left rule `destructive`, padding 2u 3u. First line `sm` weight 600 `status-error` (4.98 Light, 5.96 Dark on `muted`). Body `sm` `foreground`. |
| Grant scope | `Adds` lists exactly `grant.adds`. A write grant is the parent directory of the refused file, never a parent of the workspace and never `~`. A read grant on a protected path is the exact file, never its directory. The kernel computes both. The dialog shows them unedited. |
| Keeps | What stays restricted, in `muted-foreground`, from `policy`. |
| Fingerprint | First 16 hex of `grant.fingerprint` in 4 groups. The fingerprint binds the fields in kernel rule 3 (10.1), so the approval is single use. |
| Checkbox | 16 px box, 1 px `input` outline on Light (3.27). Dark uses `foreground` at 60 percent for the outline (meets 3.0, `input` alone is 2.87 on Dark `surface-elevated`). Label `sm` `foreground`. Tick with `Space` or click. |
| Several denials | One dialog lists every `grant.adds` row. It grants all or none. The most sensitive row picks the variant. |
| Result | Allow: the call reruns with the grant, the card shows the badge "Allowed once" (`status-denial` text, 1 px outline) and the new outcome. Keep denied, `Esc`, `Enter`: same as the card button. |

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
| Text | The outcome message wraps in `base` weight 500 `status-error` (5.24 Light, 6.59 Dark on `card`). Cause and Next use the field grid. |
| Forbidden | No `Allow once`, no "run without sandbox", no "change policy" link, no `Mod+Enter` binding on this card. A view or plugin cannot add one: U1 `decorate` and `replace` cannot reach the footer, and `tool.card.actions` contributions are hidden while the card is in this state. |
| View diagnostics | Expands the full `message`, backend and the policy JSON in `code`. |
| Retry | Reruns with the same policy. Disabled while a run streams on this branch. |
| Open recovery | Opens `/recovery` in the same tab. |

## 11. Keyboard map

`Mod` is `Cmd` on macOS and `Ctrl` elsewhere. Reserved keys are handled before any plugin keymap and cannot be rebound.

| Key | Action | Reserved |
|---|---|---|
| `Esc` | Stop the run on the active branch, close the top popover or choose the safe answer in a security dialog | Yes |
| `Mod+Alt+S` | Toggle Safe mode | Yes |
| `Mod+Enter` | Approve in an armed security dialog or focused approval card, send in the composer, or apply in the layout gallery or preview strip | Yes in security dialogs |
| `Mod+K` | Command palette | No |
| `Mod+P` | Session switcher | No |
| `Mod+Shift+B` | Branch menu | No |
| `Mod+Shift+T` | Focus the tree | No |
| `Mod+B` | Toggle `sidebar.left` | No |
| `Mod+Alt+B` | Toggle `sidebar.right` | No |
| ``Ctrl+` `` | Toggle `panel.bottom` | No |
| `Mod+Up`, `Mod+Down` | Previous or next user turn | No |
| `End` | Jump to latest | No |
| `Mod+Z` | Undo the last head move (tree or transcript focus) | No |
| `Mod+Alt+G` | Open the stage layout gallery | No |
| `Mod+Alt+0` | Reset the stage layout to Default | Yes |
| `z` | Roll back files to before the focused step | No |
| `r` | Toggle Raw on the focused tool card | Yes, host owned |

Plugin bindings that collide with a reserved key are dropped at load with a `keybinding_conflict` diagnostic naming both sources.

## 12. Design backlog for Phase 1 and Phase 2

Each item gets a full specification in this document before its code starts.

| Phase | Surface | Design status |
|---|---|---|
| 1 | Dev mode bar | Open. Specify placement, time remaining, relaxed checks and exit. |
| 1 | L4 slot panels | Specified in section 6.3 |
| 1 | Per slot fallback strip | Specified in section 8.3 |
| 2 | `stage.main` layout templates | Specified in section 14 |
| 2 | Controlled file rollback conflict dialog | Specified in section 15 |

## 13. Security dialogs and workspace plugin trust

Both security dialogs (workspace plugin trust in section 13.1 and sandbox allow once in section 10.3) are Ring 0 dialogs. They follow one contract so a user learns it once.

| Rule | Spec |
|---|---|
| Layer | Top layer together with the Ring 0 bar (section 8.1). The `overlay` scrim starts at y = 28 px, so the bar stays visible and clickable for Safe mode and Recovery. Nothing a plugin draws can sit above the dialog. |
| U4 iframes | On open, every `surface` iframe is hidden (`display: none`, not just covered) and its slot shows the placeholder "Paused while a security dialog is open" (`xs`, `muted-foreground` on `card`). Its `MessagePort` queue is held, not delivered, and is bounded at 64 messages per instance. On overflow the host drops the oldest messages and marks the instance as overflowed. On close, iframes are shown again and the held messages are delivered in order. An overflowed instance first receives one `{"kind": "resync"}` message so it reloads its state from `$doc` instead of trusting a partial stream. |
| Plugin input | Plugin keybindings, `ViewSpec` actions and `composer.dock` actions are suspended while open. Host reserved keys still work. |
| Surface | `surface-elevated`, radius-lg (8 px), width 560 px (min(560, viewport width - 32)), padding 6u (24 px), max height viewport height - 28 - 2 x 48 with the body scrolling and the title and footer fixed. Light elevation `0 8px 24px rgba(11,15,19,0.16)`. |
| Title | `lg` (15/22), weight 600, `foreground`. |
| Field grid | Two columns. Label column 96 px, `sm` (12/18) `muted-foreground` (5.14 Light, 4.76 Dark on `surface-elevated`). Value column mono `sm` `foreground`, middle truncated with the full value in a tooltip and in Copy. Row height 24 px, row gap 1u. |
| Footer | Right aligned buttons, 32 px high, radius-sm, gap 2u, `base` weight 500. Footer top margin 6u. The safe button is on the left of the pair and holds default focus. |
| Arm delay | The approving button is disabled for 500 ms after open (1500 ms for a protected read, 10.3) and shows a left to right fill sweep of `primary` at 24 percent alpha over the same time. Under `prefers-reduced-motion` the sweep is replaced by the label "Ready in 0.5 s" counting down, the delay stays. |
| Keys | `Esc` and `Enter` (on the default button or anywhere outside the approving button) choose the safe answer. `Enter` or `Space` on the focused approving button does not approve. It shows the inline hint "Press Mod+Enter to confirm" (`xs`, `muted-foreground`, under the button) for 2 s. Only a pointer click on the armed approving button or `Mod+Enter` after arming approves. Key repeat events are ignored. |
| Focus | Focus is trapped inside the dialog. Tab order follows reading order. On close, focus returns to the element that opened the dialog, or to the transcript if that element is gone. |
| Queue | One dialog at a time. Further requests queue and the title row shows "1 of 3" (`xs`, `muted-foreground`, right aligned). There is no "apply to all" button in either dialog. |

### 13.1 Workspace plugin trust modal

#### When it opens

| Trigger | Result |
|---|---|
| A `.vf/` plugin declares Tier B (`entry = "plugin.js"`) or Tier C1 (`run = [...]` or `[[cli_tool]]`) and `(workspace, plugin_id, content_hash)` is not in the trust table | Plugin loads in read-only preview. Modal variant "New plugin". |
| The plugin id is trusted for this workspace but its `content_hash` changed | Plugin loads in read-only preview. The old hash is not used either. Modal variant "Changed plugin". |
| Tier A only (`[[rule]]`, `[[command]]`, `[[view]]`) or Tier C2 (`uses = "name@version"`, trusted through the user global install) | No modal. |

Read-only preview shows static `ViewSpec` contributions. Registered project themes, keybindings and slash commands use the active content hash. The host clears them when their registration loses trust, is disabled or is removed. The host also clears them in Safe mode. No process or MCP server starts in preview.

Opening policy: the modal opens on its own once, at session load, for each pending `(plugin_id, content_hash)`. It never opens while a text input has focus and a non empty draft. In that case, and after `Keep read-only preview`, the request stays in the Ring 0 capsule (section 8.2, state "Needs trust") and opens from there. A hash change during a running session (for example the agent edits `.vf/plugins/*`) does not open the modal mid run. It updates the capsule only.

#### Layout

```text
                      overlay from y = 28 px (Ring 0 bar stays above)
   +-- Trust this plugin? -------------------------------------------- 1 of 2 --+
   |                                                                            |
   |  repo.check                                                                |
   |  .vf/plugins/repo-check/plugin.toml                                        |
   |  [Tier C1  Project command]  [L0] [L1] [L2a] [L4]                          |
   |                                                                            |
   |  Fingerprint  sha256 3f9a 1c2b 7e40 d1aa                         [Copy]    |
   |                                                                            |
   |  Permissions                                                               |
   |  [!] Runs      ./tools/check.sh --json                        high          |
   |  [!] Rewrites  arguments of bash, edit before the guard       elevated      |
   |  [.] Adds      tool repo_check                                              |
   |  [.] Renders   render.tool:edit, sidebar.right panel                        |
   |  Runs inside the OS sandbox. Workspace write. Network off.                 |
   |                                                                            |
   |  Trust applies to this workspace and this exact content.                   |
   |  Any change to the plugin files asks again.                                |
   |                                                                            |
   |                   [ Keep read-only preview ]   [ Trust this hash  Mod+Enter ]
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
| Plugin id | Mono `base` (13/20) weight 500 `foreground`. Never truncated. Wraps if longer than the dialog. |
| Manifest path | `sm` `muted-foreground`, relative to the workspace root. |
| Tier badge | Pill 20 px, radius full, padding 0 2u, `xs` (11/16) weight 500. Tier B "Tier B  JS worker": 1 px `border` outline, `foreground` text. Tier C1 "Tier C1  Project command": 1 px `status-warning` outline and `status-warning` text (5.49 Light, 6.00 Dark on `surface-elevated`). |
| Capability badges | One pill per declared level, in order `L0`, `L1`, `L2a`, `L2b`, `L3`, `L4`. Pill 20 px, padding 0 1.5u, `xs` weight 500, `secondary` fill and `secondary-foreground` text. Badges are neutral on purpose because levels classify surface area, not privilege ([architecture section 5](vf-harness-architecture.md#5-plugin-declarations-and-publication)). Risk is carried by the permission rows. Hover shows the level name ("L2b  Custom loop driver"). Gap 1u, wraps. |
| Fingerprint | Label "Fingerprint". Value "sha256 " plus the first 16 hex digits of `content_hash` in 4 groups of 4, lower case, mono `sm`. `[Copy]` is a 24 px ghost icon button that copies the full 64 digit hash and shows "Copied" for 1.5 s. Tooltip shows the full hash. |
| Changed callout | `muted` fill, radius-sm, 2 px left rule `status-warning`, padding 2u 3u. Heading "Changed since you trusted it" `sm` weight 500 `status-warning` (4.99 Light, 5.93 Dark on `muted`). Rows use the field grid. `Trusted` shows the previous 16 digit fingerprint and trust date. `Adds` and `Removes` list the capability and permission diff from the reload handshake (stage 2). `Adds` values in `foreground` with the risk tag, `Removes` values in `muted-foreground`. With no permission change the callout says "Same permissions. Only the content changed." |
| Permissions | Section label "Permissions" `sm` weight 500 `foreground`. One row per manifest entry, 28 px, icon column 16 px, verb column 72 px (`sm` `muted-foreground`), detail in mono `sm` `foreground`, risk tag right aligned. Sorted high, then elevated, then plain. Show at most 8 rows. More collapse behind "Show 5 more" (`sm`, `primary`). |
| Risk tag | `high`: icon `[!]` and word in `status-error`. `elevated`: icon `[!]` and word in `status-warning`. Plain rows show a `muted-foreground` dot and no word. Color is never the only signal: the word is always present for high and elevated. |
| Sandbox line | One `sm` `muted-foreground` line under the rows, from the effective `SandboxPolicy` for Tier C1 and the worker caps for Tier B: "Runs inside the OS sandbox. Workspace write. Network off." or "Runs in a JS worker. 64 MB memory, 2 s per call." with the real values from the worker caps, never hardcoded in the client |
| Scope note | `sm` `muted-foreground`. Fixed copy as in the layout. There is no global or "all workspaces" scope in Phase 1. Trust is the key `(workspace, plugin_id, content_hash)`. |
| Buttons | Safe: "Keep read-only preview", `secondary` fill, `secondary-foreground`. Approving: "Trust this hash", `primary` fill, `primary-foreground` (6.50 Light, 7.60 Dark), with the key hint "Mod+Enter" in the same button at 70 percent alpha, `xs`. Arm delay 500 ms. |

Risk mapping (computed by the kernel from the manifest, the client only renders it):

| Manifest entry | Verb | Risk |
|---|---|---|
| Tier C1 `run` argv | Runs | high |
| Network on in the plugin sandbox | Network | high |
| Write roots outside the workspace | Writes | high |
| L2b `driver` | Drives | high |
| L1 `prepare_tool_args` or `pre_request` | Rewrites | elevated |
| L1 `tool_guard` | Votes on | elevated |
| L3 `global` scope state | Stores | elevated |
| L1 custom tool | Adds | plain |
| L2a hooks | Hooks | plain |
| L3 `branch`, `session`, `run` state | Stores | plain |
| L4 slots (U1 to U4) | Renders | plain |

#### Outcomes

| Action | Result |
|---|---|
| Trust this hash | The host runs the 4 stage `plugin_reload` with the pending trust attached. The trust entry `(workspace, plugin_id, content_hash)` is written in the same transaction as the stage 4 swap and never earlier. A reload that fails or is cancelled leaves no trust entry. The capsule shows the plugin as healthy, or as rolled back if reload fails (section 8.4). The dialog closes or advances to the next queued plugin. |
| Keep read-only preview, `Esc`, `Enter` | Nothing is written. The plugin stays in preview for this session. The capsule keeps "Needs trust". The modal does not reopen on its own in this session. |
| Click on the scrim | Ignored. A security dialog never closes from a stray click. |

States: Default, Arming (approving button disabled with sweep), Armed, Applying (approving button shows a 12 px spinner and "Trusting", both buttons disabled, `Esc` still closes and cancels the reload), Error (reload stage error appears as a `status-error` line above the footer with the failed stage, no trust entry is written, the plugin stays in read-only preview, the footer offers "Close" and "Retry", and the capsule keeps Needs trust). `Esc` during Applying cancels the reload before stage 4, so it can never leave a persisted trust entry.

## 14. `stage.main` layout templates (U3)

### 14.1 Templates

A template is a `ViewSpec` for `stage.main`. The host ships four built in templates. Plugins add more through `[[view]]` entries whose `spec.slot` is `{ slot = "stage_main" }`.

| Template id | Title | Tree | Stage content |
|---|---|---|---|
| `default` | Default | `sidebar.right` (host tab) | One column: `Host(Transcript)` over `Host(Composer)`, content width at most 860 px. This is the shell of section 6.1. |
| `focused` | Focused transcript | Hidden. `Mod+Shift+T` opens it as a drawer. | Same column as `default`. `sidebar.left`, `sidebar.right` and `panel.bottom` start closed. Their toggles still work. |
| `split_compare` | Split compare | `sidebar.right` | Horizontal `split`, ratio 0.5. First pane: `Host(Transcript)` over `Host(Composer)`. Second pane: `Host(CompareTranscript)`, a read only transcript of another branch (14.6). |
| `workbench` | Workbench | Moves into the stage | Three panes. `Host(TreeNav)` 280 px, then `Host(Transcript)` over `Host(Composer)`, then `Host(ToolCardDefault)` as an inspector 400 px wide that shows the focused tool call at full height (14.6). The host tree tab leaves `sidebar.right`. Plugin tabs stay there. |

Eligibility. A template appears in the gallery only when `validate_view_spec` accepts it. It can be applied only when it passes the layout check, which the gallery, `SetStageLayout` and the renderer run with the same code:

1. It holds exactly one `Host(Transcript)` and exactly one `Host(Composer)`.
2. Neither of them nor any of their ancestors up to the root carries a `when`.
3. Every ancestor of them is a `row`, `col` or `split`. They never sit inside `tabs`, `disclosure`, `list` or `scroll`, so no plugin state can hide the transcript or the composer.

A template that fails the check stays in the gallery, disabled, with its reason (14.9 `ineligible_reason`). A plugin template is also disabled while its plugin is isolated, and hidden in Safe mode. Built in templates stay available in Safe mode because the host draws them.

Scope. The saved choice is one value per workspace for the local user. Every session of that workspace uses it. Branch switches never change it.

### 14.2 Entry points

| Entry | Effect |
|---|---|
| Layout chip in the stage header row | Ghost chip, 24 px, left of `topbar.items` and right of the branch label: layout icon, then the effective template title, then a 12 px chevron. Label `sm` weight 500 `muted-foreground`, hover `foreground`. Click opens the gallery. When panes are folded (14.7) the chip reads "Workbench, compact". |
| `Mod+Alt+G` | Opens the gallery. Not reserved. |
| Command palette | "Change stage layout" opens the gallery. "Reset stage layout" resets. |
| `Mod+Alt+0` | Reset to default. Reserved (section 11): the host handles it before any plugin keymap and it works while a plugin layout is broken. No dialog. A toast reads "Stage layout reset to Default." with an `Undo` action for 6 s. |
| Fallback strip (8.3.1) of a failed stage layout | `Reset layout` button, same effect as `Mod+Alt+0`. |
| `/recovery` | Section "Stage layouts" lists every workspace with a saved layout (workspace root, template title, plugin id). Each row has a "Reset" form and the section ends with "Reset all". Each form is a `POST` to `/recovery/stage-layout/reset` with the row id (or `all`) and a page nonce. No Wasm. The server refuses the request with 403 unless the nonce matches one it issued for this page (single use, 10 minutes) and the request is same origin: `Sec-Fetch-Site` is `same-origin` when present, otherwise `Origin` equals the harness origin. It never takes a path from the form. Success answers 303 to `/recovery`. |

### 14.3 Gallery

```text
   +-- Stage layout ------------------------------------------------------------+
   |  BUILT IN                                                                  |
   |  +--------------+  +--------------+  +--------------+                      |
   |  | [   T    ]   |  | [ T  ][ C ]  |  |[t][ T  ][ i ]|                      |
   |  | [   c    ]   |  | [ c  ][   ]  |  |[ ][ c  ][   ]|                      |
   |  +--------------+  +--------------+  +--------------+                      |
   |  Default  Current   Split compare      Workbench                           |
   |  Built in           Built in           Built in                            |
   |  +--------------+                                                          |
   |  | [   T    ]   |                                                          |
   |  +--------------+                                                          |
   |  Focused transcript                                                        |
   |                                                                            |
   |  FROM PLUGINS                                                              |
   |  +--------------+  +--------------+                                        |
   |  | [ T ][ p  ]  |  | [  p     ]   |                                        |
   |  +--------------+  +--------------+                                        |
   |  Review           Board                                                    |
   |  repo.layouts 3f9a1c2   kanban.view 9d40e8a                                |
   |                     (i) Needs a composer                                   |
   |                                                                            |
   |                                  [ Close ]  [ Preview ]  [ Apply  Mod+Enter ]
   +----------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Surface | Normal dialog, not a security dialog. `surface-elevated`, radius-lg, width min(720, viewport width - 32), padding 6u, max height viewport height - 28 - 2 x 48 with the grid scrolling. Opens with the 200 ms dialog motion. `overlay` scrim from y = 28 px. Scrim click closes it. |
| Title | "Stage layout", `lg` weight 600 `foreground`. |
| Group label | "BUILT IN" and "FROM PLUGINS", `xs` weight 600 `muted-foreground` (5.14 Light, 4.76 Dark on `surface-elevated`), letter spacing 0.04em. The plugin group is absent when no plugin offers a template. |
| Grid | Cards 208 px wide, gap 3u, 3 columns at the default width, fewer when the dialog is narrower. |
| Card | Thumbnail 208 by 120, then 2u gap, then title `sm` weight 500 `foreground`, then source line `xs` `muted-foreground`: "Built in", or plugin id and the first 7 hex of `content_hash` in mono. The saved template carries a "Current" badge (`badge`, tone `accent`) after its title. |
| Thumbnail | `muted` fill, radius `radius`, 1 px `border`, padding 2u. The host draws a schematic from the template tree without evaluating any expression: each `split` keeps its ratio, host widgets are blocks in `accent` fill with an `xs` label in `accent-foreground` (10.49 Light, 10.82 Dark), plugin nodes are blocks in `card` fill with a 1 px `border` and the `xs` label "Plugin view" in `muted-foreground`. A `surface` block shows "Canvas". Nothing from the plugin runs to draw a thumbnail. |
| Selection | Selected card: 2 px `ring` outline with 2 px offset (4.52 Light, 7.80 Dark on `surface-elevated`). Hover: thumbnail fill 8 percent toward `foreground`. |
| Disabled card | Thumbnail at 50 percent opacity. A reason line sits under the source line: info icon and the reason in `xs` `muted-foreground` ("Needs a composer", "Needs a transcript", "Can hide the chat", "Plugin is isolated", "Layout is invalid"). The text stays at full opacity. Not selectable for Preview or Apply. Focus still lands on it so the reason is read. |
| Footer | `Close` (`secondary`), `Preview` (`secondary`), `Apply` (`primary` with the key hint "Mod+Enter" at 70 percent alpha, `xs`). Preview and Apply are disabled while the selected card is the current one or disabled. |
| Keys | Arrow keys move the selection in the grid. `Enter` previews. `Mod+Enter` applies. `Esc` closes. `Tab` leaves the grid for the footer. Initial focus is the current card. |

### 14.4 Preview

Preview runs the selected template on the real stage before it is saved. The host moves the live widgets as in 14.5, so the user judges the real layout with the real session.

```text
+ [layout] Previewing Workbench. Not saved yet.     [Back to gallery]  [Cancel]  [Apply  Mod+Enter] +
```

| Part | Spec |
|---|---|
| Strip | Top of `stage.main`, below the stage header row, above the reload strip of section 8.4 when both show. Height 32 px, padding 0 3u, `accent` fill, 2 px left rule `primary`, bottom 1 px `border`. Pushes the stage content down by its height. |
| Text | Icon and "Previewing <title>." `sm` weight 500 `accent-foreground` (10.49 Light, 10.82 Dark). "Not saved yet." `sm` `accent-foreground`. Never `muted-foreground` on `accent` (4.41 Light, 3.71 Dark, fails). |
| Buttons | 24 px. `Back to gallery` and `Cancel` ghost with `accent-foreground` label. `Apply` `primary`. |
| Focus | On entry focus moves to `Apply`. `Esc` with focus in the strip cancels the preview. With focus elsewhere `Esc` keeps its reserved meaning (stop a run, close a popover). `Mod+Enter` with focus in the strip applies. |
| Lifetime | Preview lives in the client only. No timer ends it. A page reload, a session switch or Safe mode ends it and shows the saved layout. Runs, sending and approvals keep working during preview. A security dialog opening during preview keeps the preview under the overlay. |
| Cancel | Moves the widgets back to the saved layout with the same 14.5 contract. Focus returns to where it was before the gallery opened. |
| Apply | Sends `set_stage_layout`. The strip shows a 12 px spinner and "Saving" until the harness confirms, then collapses (160 ms). On error the strip stays, turns to a 2 px `status-error` rule on `muted` with "Could not save the layout. It is still previewed." (`status-error` 4.98 Light, 5.96 Dark on `muted`) and `Retry`. |

### 14.5 Moving host instances

The host keeps one instance of each host widget per window: one transcript, one composer, one tree and one inspector. A layout change moves these instances to new frames. It never destroys or recreates them.

| State | Rule |
|---|---|
| Composer DOM node | The `<textarea>` never leaves the document and is never reparented. Only its position and size change. So the draft, the caret, the selection, the undo stack and focus survive without copying. |
| IME composition | While `isComposing` is true the host defers the move. It applies the layout on `compositionend`. `Mod+Alt+0` and Apply during composition wait the same way. |
| Draft and attachments | The draft store of section 9.6 is keyed by session and branch, not by frame. Upload leases run in the background and are not tied to a frame, so an upload in flight keeps its progress ring and its lease. The "Queued" chip stays. |
| Transcript scroll | Before the move the host records an anchor: the first node whose top is at or below the viewport top, and the offset in px from the viewport top to that node top. When the transcript follows the latest output it records "follow" instead. After the move it lays the transcript out at the new width and restores the anchor so that node top sits at the same offset. With "follow" it stays pinned to the end. Expanded cards, `[Raw]` toggles and reasoning folds keep their state because they live in the instance. |
| Tree | The same anchor rule applies. Expanded turns and the selected row stay. |
| Surfaces | `surface` iframes live in one fixed host layer and are never reparented, because moving an iframe in the DOM reloads it. A move only changes the iframe rect. While a security dialog is open the section 13 rules still hold: iframes stay `display: none` with the placeholder, and their `MessagePort` queue stays held and bounded at 64 messages. |
| Popovers and menus | Close on move. Security dialogs and their queue are not affected. |
| Focus | Focus inside a moved widget stays on the same element. Focus on a node that the new layout removes goes to the composer. |

Transition:

| Part | Spec |
|---|---|
| Host widgets | Each moved widget lays out at its final size on the first frame. Its clip rect then animates from the old frame to the new frame over 200 ms, ease out. Content is not relaid out per frame. |
| New plugin panes | Show the skeleton, then fade in over 160 ms after their first successful evaluation. |
| Removed panes | Fade out over 120 ms. |
| Reduced motion | One frame swap, no animation. |
| Skeleton | Only for plugin panes. Three bars of `sm` line height (18 px) in `muted` fill, radius-sm, widths 70, 90 and 50 percent, gap 2u, padding 3u. After 300 ms without a result an `xs` `muted-foreground` label "Loading <plugin_id>" appears under the bars. The label sits on the pane fill: 5.14 Light, 5.53 Dark on `background` and 4.92 Light, 5.20 Dark on `card`. A host widget never shows a skeleton because it moves live. |

### 14.6 Host widgets used by the built in templates

| Widget | Spec |
|---|---|
| `Host(CompareTranscript)` | Read only transcript of one other branch. Header 32 px: "Compare with" `sm` `muted-foreground`, then a `select` of branches from `PathSnapshot.branches` (active branch excluded). It reads the chosen branch with the existing read only `GET /v1/sessions/{session}/branches/{branch}` snapshot and never sends a command for it. After the select comes the divergence hint "3 ahead, 1 behind" in `xs` `muted-foreground`. Nodes shared with the active branch render folded as "12 shared steps" rows with the `tree-branch-ancestor` diamond. Tool cards are read only: no approval footer, no `Run here`, `[Raw]` works. `Enter` on a node checks out that branch (same as section 9.5). At most one per layout. Allowed only in `stage.main`. Default branch: the most recently active other branch. With no other branch it shows "No other branch to compare. Fork from the tree to create one." in `sm` `muted-foreground`. |
| `Host(ToolCardDefault)` directly in `stage.main` | Inspector. It shows the tool card of the focused call (focused card in the transcript or selected call node in the tree) without the 16 line height cap of section 9.4. Header 32 px with the tool name and the `[Raw]` toggle. With no focused call it shows "Select a tool call to inspect it." in `sm` `muted-foreground`. Approval footers stay on the transcript card only, so there is one approving control per call. |

### 14.7 Narrow stage

The saved template never changes on a narrow screen. The host derives the effective layout from the stage width each frame.

| Rule | Spec |
|---|---|
| Pane minimums | The pane that holds `Host(Composer)` needs 480 px. Every other pane needs 280 px. |
| Folding | While the sum of pane minimums exceeds the stage width and more than one pane shows, the host folds the last pane in document order into a tab strip. Folded panes become tabs. The composer pane is never folded and is always the first tab, named "Chat". |
| Tab strip | `tabs` primitive at the top of the stage, under the stage header row, 32 px. Tab names: "Chat", "Tree", "Compare", "Inspector", or the plugin view title. Selecting a folded tab shows that pane full width. The composer and its draft stay alive while hidden. |
| Order of folding for `workbench` | Inspector folds first (stage under 1040 px), then the tree (stage under 760 px). |
| `split_compare` | Compare folds under 760 px. |
| Viewport under 640 px | Every template shows one pane at a time with the tab strip. |
| Width changes | Folding and unfolding follow the 14.5 contract, so a window resize never loses scroll or draft. |

### 14.8 Failure

A plugin template that fails validation at load is disabled in the gallery. A plugin template that fails while it is the saved layout falls back to `default` for this window. A render pass that ends without a visible frame of at least 1 by 1 px for both the transcript and the composer counts as a failure too. The template shows the stage fallback strip (8.3.1) with `Reset layout` and `Plugin health`. The saved choice stays, so a fixed plugin hash brings the layout back after a successful reload. Each failure counts as one strike for that `(plugin_id, content_hash)`. At three strikes the template is isolated and disabled in the gallery.

### 14.9 Data contract

```json
{"stage_layout": {
  "saved": {"source": "plugin", "template_id": "review", "plugin_id": "repo.layouts",
            "content_hash": "3f9a1c2b7e40d1aa..."},
  "effective": {"source": "builtin", "template_id": "default", "folded_panes": [],
                "fallback": {"plugin_id": "repo.layouts", "content_hash": "3f9a1c2b7e40d1aa...",
                             "code": "eval_limit", "pointer": "/root/second"}},
  "preview": null,
  "templates": [
    {"source": "builtin", "template_id": "default", "title": "Default", "eligible": true},
    {"source": "builtin", "template_id": "workbench", "title": "Workbench", "eligible": true},
    {"source": "plugin", "template_id": "board", "plugin_id": "kanban.view",
     "content_hash": "9d40e8a5...", "title": "Board", "eligible": false,
     "ineligible_reason": "missing_composer"}]}}
```

| Field | Values |
|---|---|
| `source` | `builtin` or `plugin`. |
| `template_id` | Built in: `default`, `focused`, `split_compare`, `workbench`. Plugin: the `[[view]]` id. |
| `saved` | The saved choice. `{"source": "builtin", "template_id": "default"}` after a reset. |
| `effective` | What the stage shows now. `folded_panes` lists folded pane names in fold order: `tree`, `compare`, `inspector` or a plugin view id. `fallback` is null unless a plugin template failed. |
| `preview` | Null, or the template reference being previewed. |
| `ineligible_reason` | `missing_transcript`, `missing_composer`, `host_hidden` (a `when` or a forbidden container on the path to a host widget), `duplicate_host`, `plugin_isolated`, `invalid_view`. Present only when `eligible` is false. Safe mode hides plugin templates instead of disabling them. |

| Client action | Input | Effect |
|---|---|---|
| `open_layout_gallery` | none | Opens 14.3. |
| `preview_stage_layout` | template reference | Starts 14.4. |
| `cancel_stage_layout_preview` | none | Ends 14.4 with the saved layout. |
| `apply_stage_layout` | template reference | Sends `set_stage_layout`. |
| `reset_stage_layout` | none | Sends `set_stage_layout` with the `default` reference. |

| Kernel command | Input | Result |
|---|---|---|
| `KernelCommand::SetStageLayout` (`"type": "set_stage_layout"`) | `{"addr": {"session", "branch"}, "op", "layout": {"source", "template_id", "plugin_id", "content_hash"}}` | The kernel reads the workspace root of `addr.session`, normalizes it and stores the choice for that root. It never takes a path from the client. Returns the stored choice. `plugin_id` and `content_hash` are present only for `source: "plugin"`. A plugin reference whose hash is not loaded is refused with `layout_unknown`. A template that fails the layout check (14.1) is refused with `layout_ineligible`. The same `op` returns the first receipt. |

`PathSnapshot` gains `stage_layout`, the saved choice of the session's workspace, so every session of that workspace reads the same value on load.

| Size | Value |
|---|---|
| Stage header layout chip | 24 px high, max width 200 px, label truncates at the end |
| Gallery card | 208 by 120 thumbnail, 3 columns, gap 3u |
| Preview strip | 32 px |
| Folded tab strip | 32 px |
| Workbench panes | Tree 280 px, inspector 400 px, both drag resizable with the `split` divider, min 160 px |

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
| Tool card overflow `[...]` on an `edit` or `write` card: "Roll back files to before this step" | Anchor is the parent of the call node. Tip is the active head. |
| `z` with a tool card or a tree node focused | Same as above for that node. On a user node the anchor is its parent. |
| Tree node menu `[...]`: "Roll back files to before here" | Same. |
| Toast after Move head (section 9.5) | When calls between the new head and the old tip changed files, the toast becomes "Head moved. 3 files changed after this point are still on disk. [Roll back files]". Anchor is the new head. Tip is the old tip. |
| Command palette "Roll back files" | Uses the focused node, or asks for a node with the tree focused. |

Every trigger opens the preflight first. No trigger writes a file.

Blocked states. While any run of any session with the same normalized `workspace_root` is `running` or `parked`, the entries stay visible, disabled, with the tooltip "Stop the run first. A running tool can write the same files." A parked run counts because its approval can start a write at any time. When the range has no `fs_write` call, entries are hidden on that node and the toast shows no action.

### 15.3 Rollback dialog

The dialog is a Ring 0 security dialog and follows section 13 in full: layer from y = 28 px, iframes hidden, plugin input suspended, safe default focus, arm delay 500 ms, `Mod+Enter` only, no scrim close, focus trap and return. It writes to disk, so it gets the same protection as the other approvals.

Two sizes. Without conflicts it is the 560 px dialog. With at least one conflict it opens as the compare drawer (15.4).

```text
   +-- Roll back files? -------------------------------------------------------+
   |  Restore 4 files to how they were before step 3.                          |
   |                                                                           |
   |  Range        6 steps, "Add a retry with backoff" to HEAD                 |
   |  Restore      2 modified   1 added (delete)   1 deleted (recreate)        |
   |  Conflicts    none                                                        |
   |  Not tracked  1 shell command: cargo fmt                                  |
   |                                                                           |
   |  [x] M  src/net.rs                          +12 -40   Restore before      |
   |  [x] M  src/lib.rs                           +1 -3    Restore before      |
   |  [x] A  src/retry.rs                        -58       Delete              |
   |  [x] D  tests/old_net.rs                    +31       Recreate            |
   |  > 2 already match                                                        |
   |                                                                           |
   |  What happens                                                             |
   |  Writes 4 files. Saves each file it overwrites first.                     |
   |  The conversation stays. The 6 steps are marked Files rolled back.        |
   |  Every branch shares this folder and sees these files.                    |
   |  The shell command above is not undone.                                   |
   |  The agent is told about this rollback in its next turn.                  |
   |                                                                           |
   |                              [ Cancel ]   [ Roll back 4 files  Mod+Enter ] |
   +---------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Title | "Roll back files?" Queue counter as in section 13. |
| Lead | `base` `foreground`: "Restore N files to how they were before step K." K is the step index of the anchor child in the transcript. |
| Field grid | Section 13 grid. `Range`: step count and the summary of the first and last node. `Restore`: counts by change, with the word for what restore does. `Conflicts`: "none", or "2 files changed outside these steps" in `status-warning` (5.49 Light, 6.00 Dark on `surface-elevated`). `Not tracked`: shell, plugin and MCP calls in the range, by tool and summary, up to 3 then "+N". Row absent when there are none. |
| File list | Rows 28 px. Checkbox 16 px (outline rule of section 10.3: `input` on Light at 3.27, `foreground` at 60 percent on Dark at 6.14). Change letter `M`, `A` or `D` in mono `xs` weight 600 `muted-foreground` in a 16 px column. Path mono `sm` `foreground`, middle truncated. Diff stat mono `xs`: added count in `diff-add-foreground`, removed count in `diff-del-foreground`, both on `surface-elevated` (see 3.5). Action word right aligned `sm` `muted-foreground`: "Restore before", "Delete", "Recreate", or "Keep current" when unchecked. Click on a row opens its diff inline below the row (unified `diff` primitive, current to before, max 240 px with scroll). |
| Locked rows | `no_saved_copy`: checkbox disabled and unchecked, action word "No saved copy" with an info icon, tooltip "This file was not captured, so it cannot be restored." |
| Folded rows | `already_restored` rows fold to "> N already match", `sm` `muted-foreground`. They need no write. |
| Many files | Above 200 rows the list virtualizes. The body scrolls, the title and footer stay fixed (section 13). |
| What happens | Section label `sm` weight 500 `foreground`. Lines `sm` `foreground`, built from the plan. Fixed sentences only, chosen by condition (15.6). |
| Buttons | Safe: "Cancel", `secondary`. Approving: "Roll back N files", `primary`, with "Mod+Enter" at 70 percent alpha. N follows the checked rows. With N = 0 the button is disabled and reads "Nothing to roll back". |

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
   |                                                       [ Cancel ]   [ Roll back 3 files  Mod+Enter ]   |
   +------------------------------------------------------------------------------------------------------+
```

| Part | Spec |
|---|---|
| Surface | Same layer, scrim, padding and rules as section 13. Width min(1040, viewport width - 32). Height viewport height - 28 - 2 x 32. Title row and footer fixed. |
| Header | Title "Roll back files?" plus "2 conflicts" in `sm` weight 500 `status-warning`. Lead line as in 15.3 with the conflict sentence in `status-warning`. |
| File list | Left column 280 px, `card` fill, right 1 px `border`. Groups "CONFLICTS" first, then "READY", then folded "already match" and "No saved copy". Group labels as in 14.3. Rows 28 px: conflict rows carry a `status-warning` triangle and the choice word ("Keep" or "Restore") right aligned in `sm` `muted-foreground` (4.92 Light, 5.20 Dark on `card`). Selected row `accent` fill with `accent-foreground` text. Ready rows keep the checkbox of 15.3. |
| Compare pane | Right side, `surface-elevated`, padding 3u. File path mono `base` weight 500 with the conflict kind right aligned in `sm` `status-warning`. |
| Versions row | Three chips, 24 px, `secondary` fill, `secondary-foreground` text (15.89 Light, 13.63 Dark): "Before step K", "After step M", "Now on disk", each with size and the first 8 hex of the content hash in mono `xs`. An absent image reads "None" ("Now on disk  None" for a deleted file). Click on a chip copies its full hash. |
| Diff tabs | `tabs` primitive. "If restored": `current` to `before`, the exact change the rollback writes. Default tab. "Since the agent": `after` to `current`, what changed outside the steps. "Agent's change": `before` to `after`, what the steps did. Each is the unified `diff` primitive. Side by side is not used in the drawer. |
| Limits | Text diff for files up to 2 MB and 20,000 lines. Larger or binary files show "No text compare for this file." with the three sizes and hashes only. The choice still works. |
| Choice | Radio group under the diff, 28 px rows, 16 px radio with the outline rule of the checkbox. Label `base` weight 500 `foreground`, consequence `sm` `muted-foreground` (5.14 Light, 4.76 Dark). The two options are in 15.5. |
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

The `file_rollback` node renders as a host card in the transcript:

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
| Capsule | Done: `(o)` in `status-success`, word "Files rolled back". Partial (any `stale`, `failed` or unknown row): `(!)` in `status-warning`, word "Partly rolled back". |
| Rows | One per file with its outcome word: `restored`, `deleted`, `recreated`, `kept`, `stale` after a precheck shows that rollback left the file untouched. A `stale` result with an error shows the write conflict and the full recovery detail (`status-warning`), including any staged filename. A `failed` row shows the error (`status-error`), `unknown after a crash` (`status-warning`). Rows come from `file_rollback_file`, which the snapshot carries for each record node. |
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
| Preflight failed | Toast in `status-error`: "Could not check the files: <message>." with `Retry`. |
| Plan refused | `plan_expired`, `plan_mismatch`, `run_active` or `rollback_active` on apply: the dialog stays open, shows the reason as a `status-error` line above the footer and offers "Check again", which runs a new preflight. Nothing was written. |
| Applying | Approving button shows a 12 px spinner and "Rolling back", both buttons disabled. `Esc` does nothing. Writes are short and each file is atomic, so a half cancelled apply is never offered. |
| Done, Partial | Dialog closes. Focus goes to the record card. |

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
| `Enter`, `Space` | Focused approving button | Does not approve. Shows "Press Mod+Enter to confirm" for 2 s (section 13). Key repeat events are ignored. |
| `Enter` | File row, diff tab or choice radio | Acts on that control: opens the file, picks the tab or the choice. It never cancels there, so a review is not lost to a stray key. |
| `Esc`, `Enter` | Anywhere else outside the approving button | Cancel (section 13) |
