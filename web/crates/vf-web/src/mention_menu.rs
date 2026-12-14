use std::collections::{BTreeMap, BTreeSet};

use vf_gpui::layout::Rect;
use vf_gpui::scene::{FontWeight, ICON_STROKE, IconId, SceneBuilder};
use vf_gpui::text::TextMeasurer;

use crate::bridge::build_changes;
use crate::composer::{BUILTIN_SLASH_COMMANDS, ComposerState};
use crate::state::ClientState;
use crate::app::team::TeamState;
use crate::tokens::{Palette2026, R_CARD, RectExt, TypeRole, truncate_end};
use crate::ui::{block_hits, hit};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MentionCategory {
    Diff,
    Files,
    Members,
    Commands,
}

impl MentionCategory {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Diff => "Diff",
            Self::Files => "Files",
            Self::Members => "Members",
            Self::Commands => "Commands",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MentionKind {
    Diff,
    File,
    Dir,
    Member,
    BuiltinCmd,
    ProjectCmd,
    Skill,
}

#[derive(Clone, Debug, PartialEq)]
pub struct MentionItem {
    pub kind: MentionKind,
    pub category: MentionCategory,
    pub label: String,
    pub dir: Option<String>,
    pub description: String,
    pub insert_text: String,
    pub action: &'static str,
    pub payload: String,
    pub diff_added: usize,
    pub diff_removed: usize,
    pub member_status: Option<String>,
    pub match_indices: Vec<usize>,
    pub is_dir: bool,
}

/// Returns `(at_byte_index, query_after_at)` when the draft ends with an `@` mention token
/// preceded by start-of-text or whitespace.
pub fn active_at_token(text: &str) -> Option<(usize, &str)> {
    let mut token_start = 0;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            token_start = idx + ch.len_utf8();
        }
    }
    let token = text.get(token_start..)?;
    let query = token.strip_prefix('@')?;
    Some((token_start, query))
}

fn fuzzy_indices(haystack: &str, needle: &str) -> Option<(i32, Vec<usize>)> {
    if needle.is_empty() {
        return Some((0, Vec::new()));
    }
    let h_chars: Vec<char> = haystack.chars().collect();
    let n_chars: Vec<char> = needle.chars().flat_map(char::to_lowercase).collect();
    let mut indices = Vec::with_capacity(n_chars.len());
    let mut hi = 0;
    let mut score = 0_i32;
    let mut prev: Option<usize> = None;
    for &nc in &n_chars {
        let mut matched = false;
        while let Some(&hc) = h_chars.get(hi) {
            let hc_low = hc.to_lowercase().next().unwrap_or(hc);
            if hc_low == nc {
                if prev == Some(hi.saturating_sub(1)) {
                    score += 12;
                }
                if hi == 0
                    || h_chars
                        .get(hi.saturating_sub(1))
                        .is_some_and(|p| !p.is_alphanumeric())
                {
                    score += 10;
                }
                score += 4;
                indices.push(hi);
                prev = Some(hi);
                hi += 1;
                matched = true;
                break;
            }
            hi += 1;
        }
        if !matched {
            return None;
        }
    }
    Some((score, indices))
}

fn split_dir_name(path: &str) -> (Option<String>, String) {
    let trimmed = path.trim_end_matches('/');
    if let Some((parent, name)) = trimmed.rsplit_once('/') {
        let suffix = if path.ends_with('/') { "/" } else { "" };
        (Some(parent.to_owned()), format!("{name}{suffix}"))
    } else {
        (None, path.to_owned())
    }
}

fn truncate_head(
    measurer: &dyn TextMeasurer,
    text: &str,
    size: f32,
    mono: bool,
    max_w: f32,
) -> String {
    if max_w <= 0.0 || measurer.measure_width(text, size, mono) <= max_w {
        return text.to_owned();
    }
    let chars: Vec<char> = text.chars().collect();
    for skip in 1..chars.len() {
        let tail: String = chars.iter().skip(skip).collect();
        let candidate = format!("…{tail}");
        if measurer.measure_width(&candidate, size, mono) <= max_w {
            return candidate;
        }
    }
    "…".to_owned()
}

pub fn build_at_items(
    state: &ClientState,
    team: Option<&TeamState>,
    query: &str,
) -> Vec<MentionItem> {
    if let Some(t) = team {
        let mut member_candidates: Vec<(i32, MentionItem)> = Vec::new();
        for m in t.snapshot.members.iter().filter(|m| m.status != "exited") {
            let name = t.member_name(&m.session);
            let Some((score, indices)) = fuzzy_indices(name, query) else {
                continue;
            };
            let insert_text = format!("@{name} ");
            member_candidates.push((
                score,
                MentionItem {
                    kind: MentionKind::Member,
                    category: MentionCategory::Members,
                    label: name.to_owned(),
                    dir: None,
                    description: String::new(),
                    insert_text: insert_text.clone(),
                    action: "mention:select",
                    payload: insert_text,
                    diff_added: 0,
                    diff_removed: 0,
                    member_status: Some(m.status.clone()),
                    match_indices: indices,
                    is_dir: false,
                },
            ));
        }
        if !query.is_empty() {
            member_candidates.sort_by(|a, b| b.0.cmp(&a.0));
        }

        return member_candidates.into_iter().take(8).map(|(_, item)| item).collect();
    }
    let (topbar_changes, changed_rows) = build_changes(state);
    let (total_added, total_removed) = (topbar_changes.added, topbar_changes.removed);
    let mut changed_map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for row in changed_rows {
        changed_map.insert(row.path, (row.added, row.removed));
    }

    let is_dir_drill = query.ends_with('/');
    let mut diff_items = Vec::new();
    if !is_dir_drill
        && let Some((_, indices)) = fuzzy_indices("diff", query)
    {
        diff_items.push(MentionItem {
            kind: MentionKind::Diff,
            category: MentionCategory::Diff,
            label: "@diff".to_owned(),
            dir: None,
            description: String::new(),
            insert_text: "@diff ".to_owned(),
            action: "mention:select",
            payload: "@diff ".to_owned(),
            diff_added: total_added,
            diff_removed: total_removed,
            member_status: None,
            match_indices: indices.into_iter().map(|i| i + 1).collect(),
            is_dir: false,
        });
    }

    let mut seen_paths = BTreeSet::new();
    let mut recent_paths = Vec::new();
    for exec in state.execs.values().rev() {
        let path = exec
            .record
            .file_path
            .as_deref()
            .or_else(|| exec.ui_details.get("path").and_then(serde_json::Value::as_str));
        if let Some(p) = path
            && !p.is_empty()
            && (!is_dir_drill || p.starts_with(query))
            && seen_paths.insert(p.to_owned())
        {
            recent_paths.push(p.to_owned());
        }
    }

    let mut file_candidates: Vec<(i32, MentionItem)> = Vec::new();
    let candidate_paths: Vec<String> = if is_dir_drill {
        state
            .workspace_files
            .iter()
            .filter(|p| p.starts_with(query))
            .cloned()
            .collect()
    } else {
        recent_paths
            .into_iter()
            .chain(
                state
                    .workspace_files
                    .iter()
                    .cloned()
                    .filter(|p| seen_paths.insert(p.clone())),
            )
            .collect()
    };
    for path in candidate_paths {
        let is_dir = path.ends_with('/');
        let (dir, name) = split_dir_name(&path);
        let matched = if is_dir_drill {
            Some((0, Vec::new()))
        } else {
            fuzzy_indices(&name, query).or_else(|| {
                fuzzy_indices(&path, query).map(|(s, _)| (s.saturating_sub(20), Vec::new()))
            })
        };
        let Some((score, indices)) = matched else {
            continue;
        };
        let (diff_added, diff_removed) = changed_map.get(&path).copied().unwrap_or((0, 0));
        let insert_text = if is_dir {
            format!("@{path}")
        } else {
            format!("@{path} ")
        };
        file_candidates.push((
            score,
            MentionItem {
                kind: if is_dir { MentionKind::Dir } else { MentionKind::File },
                category: MentionCategory::Files,
                label: name,
                dir,
                description: String::new(),
                insert_text: insert_text.clone(),
                action: "mention:select",
                payload: insert_text,
                diff_added,
                diff_removed,
                member_status: None,
                match_indices: indices,
                is_dir,
            },
        ));
    }
    if !query.is_empty() && !is_dir_drill {
        file_candidates.sort_by(|a, b| b.0.cmp(&a.0));
    }

    diff_items.extend(file_candidates.into_iter().map(|(_, item)| item));
    diff_items.truncate(8);
    diff_items
}

pub fn build_slash_items(
    composer: &ComposerState,
    state: &ClientState,
    text: &str,
    team: bool,
) -> Vec<MentionItem> {
    let query = text.trim().to_ascii_lowercase();
    let mut out = Vec::new();
    for cmd in BUILTIN_SLASH_COMMANDS {
        if cmd.command == "/memory" && (team || state.is_read_only_member()) {
            continue;
        }
        if cmd.command.to_ascii_lowercase().starts_with(&query) {
            out.push(MentionItem {
                kind: MentionKind::BuiltinCmd,
                category: MentionCategory::Commands,
                label: cmd.command.to_owned(),
                dir: None,
                description: cmd.description.to_owned(),
                insert_text: cmd.command.to_owned(),
                action: "composer:run_slash",
                payload: cmd.action.to_owned(),
                diff_added: 0,
                diff_removed: 0,
                member_status: None,
                match_indices: Vec::new(),
                is_dir: false,
            });
        }
    }
    for cmd in &composer.project_commands {
        if cmd.label.to_ascii_lowercase().starts_with(&query) {
            out.push(MentionItem {
                kind: MentionKind::ProjectCmd,
                category: MentionCategory::Commands,
                label: cmd.label.clone(),
                dir: None,
                description: cmd.description.clone(),
                insert_text: cmd.label.clone(),
                action: "composer:run_slash",
                payload: cmd.action.clone(),
                diff_added: 0,
                diff_removed: 0,
                member_status: None,
                match_indices: Vec::new(),
                is_dir: false,
            });
        }
    }
    for skill in &state.workspace_skills {
        let cmd_label = format!("/{}", skill.name);
        if cmd_label.to_ascii_lowercase().starts_with(&query) {
            let insert_text = format!("{cmd_label} ");
            out.push(MentionItem {
                kind: MentionKind::Skill,
                category: MentionCategory::Commands,
                label: cmd_label,
                dir: None,
                description: skill.description.clone(),
                insert_text: insert_text.clone(),
                action: "mention:select_skill",
                payload: insert_text,
                diff_added: 0,
                diff_removed: 0,
                member_status: None,
                match_indices: Vec::new(),
                is_dir: false,
            });
        }
    }
    out.truncate(16);
    out
}

#[allow(clippy::too_many_arguments)]
pub fn render_mention_popup(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    items: &[MentionItem],
    selected: usize,
    is_at_mode: bool,
    deck_rect: Rect,
    topbar_h: f32,
) {
    if items.is_empty() {
        return;
    }
    let max_rows = if is_at_mode { 8 } else { 16 };
    let visible = &items[..items.len().min(max_rows)];
    let mut categories = Vec::new();
    for item in visible {
        if item.category != MentionCategory::Diff && !categories.contains(&item.category) {
            categories.push(item.category);
        }
    }
    let show_headers = is_at_mode && categories.len() > 1;
    let row_h = 28.0;
    let header_h = 22.0;
    let mut header_count = 0_usize;
    if show_headers {
        let mut last_cat = None;
        for item in visible {
            if item.category != MentionCategory::Diff && last_cat != Some(item.category) {
                header_count += 1;
                last_cat = Some(item.category);
            }
        }
    }

    let mw = deck_rect.w.min(420.0).max(240.0);
    let mh = 8.0 + (visible.len() as f32) * row_h + (header_count as f32) * header_h;
    let mr = Rect::new(
        deck_rect.x,
        (deck_rect.y - 4.0 - mh).max(topbar_h + 8.0),
        mw,
        mh,
    );

    scene.shadow(mr, R_CARD, 8.0, 24.0, pal.shadow_float);
    scene.fill_rect(mr, pal.raised, R_CARD);
    scene.stroke_rect(mr, pal.line2, 1.0, R_CARD, false);
    block_hits(scene, mr, "composer:slash_menu");

    let ui_tm = TypeRole::Ui.metrics();
    let meta_tm = TypeRole::mono_meta();
    let lbl_tm = TypeRole::Meta.metrics();
    let mut y = mr.y + 4.0;
    let mut last_cat = None;

    for (idx, item) in visible.iter().enumerate() {
        if show_headers
            && item.category != MentionCategory::Diff
            && last_cat != Some(item.category)
        {
            scene.text(
                mr.x + 12.0,
                y + 4.0,
                item.category.label(),
                pal.fg3,
                lbl_tm.size,
                lbl_tm.line_height,
                false,
                FontWeight::Regular,
                false,
                None,
            );
            y += header_h;
            last_cat = Some(item.category);
        }
        let rr = Rect::new(mr.x + 4.0, y, mr.w - 8.0, row_h);
        let rcy = rr.y + row_h * 0.5;
        if idx == selected {
            scene.fill_rect(rr, pal.sel, 6.0);
        }
        let icon = match item.kind {
            MentionKind::Diff => IconId::Diff,
            MentionKind::Dir => IconId::Folder,
            MentionKind::File | MentionKind::ProjectCmd => IconId::File,
            MentionKind::Member => IconId::User,
            MentionKind::BuiltinCmd => IconId::Terminal,
            MentionKind::Skill => IconId::Spark,
        };
        scene.icon(
            icon,
            Rect::new(rr.x + 8.0, rcy - 8.0, 16.0, 16.0),
            pal.fg2,
            ICON_STROKE,
        );

        let mut right_edge = rr.right() - 8.0;
        if item.diff_added > 0 || item.diff_removed > 0 {
            let del_s = format!("−{}", item.diff_removed);
            let del_w = measurer.measure_width(&del_s, meta_tm.size, true);
            scene.text(
                right_edge - del_w,
                rcy - meta_tm.line_height * 0.5,
                &del_s,
                pal.red,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            right_edge -= del_w + 5.0;
            let add_s = format!("+{}", item.diff_added);
            let add_w = measurer.measure_width(&add_s, meta_tm.size, true);
            scene.text(
                right_edge - add_w,
                rcy - meta_tm.line_height * 0.5,
                &add_s,
                pal.green,
                meta_tm.size,
                meta_tm.line_height,
                true,
                FontWeight::Regular,
                false,
                None,
            );
            right_edge -= add_w + 8.0;
        } else if let Some(status) = &item.member_status {
            let dot_col = match status.as_str() {
                "running" => pal.green,
                "parked" => pal.amber,
                _ => pal.fg3,
            };
            scene.fill_rect(Rect::new(right_edge - 7.0, rcy - 3.5, 7.0, 7.0), dot_col, 3.5);
            right_edge -= 14.0;
        }

        let mut lx = rr.x + 30.0;
        let name_y = rcy - ui_tm.line_height * 0.5;
        lx = draw_matched_name(
            scene,
            measurer,
            lx,
            name_y,
            &item.label,
            &item.match_indices,
            pal.fg1,
            ui_tm.size,
            ui_tm.line_height,
        );

        let avail = (right_edge - lx - 16.0).max(0.0);
        if avail > 20.0 {
            if let Some(dir) = &item.dir {
                let clipped_dir = truncate_head(measurer, dir, meta_tm.size, true, avail);
                scene.text(
                    lx + 8.0,
                    rcy - meta_tm.line_height * 0.5,
                    &clipped_dir,
                    pal.fg3,
                    meta_tm.size,
                    meta_tm.line_height,
                    true,
                    FontWeight::Regular,
                    false,
                    Some(avail),
                );
            } else if !item.description.is_empty() {
                let clipped_desc = truncate_end(measurer, &item.description, ui_tm.size, false, avail);
                scene.text(
                    lx + 8.0,
                    name_y,
                    &clipped_desc,
                    pal.fg3,
                    ui_tm.size,
                    ui_tm.line_height,
                    false,
                    FontWeight::Regular,
                    false,
                    Some(avail),
                );
            }
        }
        hit(scene, rr, item.action, item.payload.clone());
        y += row_h;
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_matched_name(
    scene: &mut SceneBuilder,
    measurer: &dyn TextMeasurer,
    mut x: f32,
    y: f32,
    title: &str,
    match_indices: &[usize],
    color: vf_gpui::theme::Color,
    size: f32,
    line_h: f32,
) -> f32 {
    if match_indices.is_empty() {
        scene.text(x, y, title, color, size, line_h, false, FontWeight::Regular, false, None);
        return x + measurer.measure_width(title, size, false);
    }
    let mut run = String::new();
    let mut run_bold = false;
    for (idx, ch) in title.chars().enumerate() {
        let is_bold = match_indices.contains(&idx);
        if !run.is_empty() && is_bold != run_bold {
            let weight = if run_bold { FontWeight::Semibold } else { FontWeight::Regular };
            scene.text(x, y, &run, color, size, line_h, false, weight, false, None);
            x += measurer.measure_weighted(&run, size, false, weight);
            run.clear();
        }
        run_bold = is_bold;
        run.push(ch);
    }
    if !run.is_empty() {
        let weight = if run_bold { FontWeight::Semibold } else { FontWeight::Regular };
        scene.text(x, y, &run, color, size, line_h, false, weight, false, None);
        x += measurer.measure_weighted(&run, size, false, weight);
    }
    x
}
