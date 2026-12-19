//! The menu a right click or a long press opens on the canvas.
//!
//! The items come from what lies under the pointer: the text selection first, then the topmost
//! hit region, then a passive context area that the scene drew above that region. An empty list
//! opens nothing, and the browser menu never shows over the canvas.

use vf_gpui::input::{CursorKind, HitRegion};
use vf_gpui::layout::Rect;
use vf_gpui::scene::{ContextKind, ContextRegion, FontWeight, SceneBuilder, TextAlign};
use vf_gpui::text::TextMeasurer;

use crate::app::VfWebApp;
use crate::state::ClientIntent;
use crate::tokens::{Palette2026, RectExt, TypeRole, truncate_end};
use crate::ui::menu::{MENU_PAD, MENU_SEP_H, MENU_TEXT_X, menu_row, menu_row_height, menu_separator};
use crate::ui::surface::{FloatDepth, FloatKind, Plates, float};
use crate::ui::label_in;

const MIN_W: f32 = 160.0;
const MAX_W: f32 = 280.0;
/// The menu opens this far right of and below the pointer.
const OFFSET: f32 = 4.0;
const EDGE: f32 = 8.0;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Command {
    Copy(String),
    /// Runs an existing hit action.
    Action(&'static str, String),
    CopyImage(String),
    SaveImage { hash: String, file_name: String },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Item {
    pub label: String,
    pub shortcut: Option<String>,
    /// Items of one group sit together. A line separates groups.
    pub group: u8,
    pub command: Command,
}

impl Item {
    fn new(label: impl Into<String>, group: u8, command: Command) -> Self {
        Self { label: label.into(), shortcut: None, group, command }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ContextMenu {
    pub at: (f32, f32),
    pub items: Vec<Item>,
    /// The row the arrow keys moved to.
    pub active: Option<usize>,
    pub touch: bool,
}

impl ContextMenu {
    /// The menu box at its pointer, flipped to the other side near an edge and kept inside the
    /// viewport.
    pub(crate) fn rect(&self, measurer: &dyn TextMeasurer, vw: f32, vh: f32) -> Rect {
        let ui = TypeRole::Ui.metrics();
        let mono = TypeRole::mono_meta();
        let content = self.items.iter().map(|item| {
            let key = item.shortcut.as_deref().map_or(0.0, |key| measurer.measure_width(key, mono.size, true, FontWeight::Regular) + 24.0);
            measurer.measure_width(&item.label, ui.size, false, FontWeight::Regular) + key
        }).fold(0.0, f32::max);
        let w = (content + 2.0 * (MENU_PAD + MENU_TEXT_X)).clamp(MIN_W, MAX_W).min(vw - 2.0 * EDGE);
        let h = self.height();
        let place = |at: f32, size: f32, limit: f32| {
            let after = at + OFFSET;
            let start = if after + size <= limit - EDGE { after } else { at - OFFSET - size };
            start.min(limit - EDGE - size).max(EDGE)
        };
        Rect::new(place(self.at.0, w, vw), place(self.at.1, h, vh), w, h)
    }

    fn height(&self) -> f32 {
        let groups = self.items.iter().zip(self.items.iter().skip(1)).filter(|(a, b)| a.group != b.group).count();
        2.0 * MENU_PAD + self.items.len() as f32 * menu_row_height(self.touch) + groups as f32 * MENU_SEP_H
    }
}

/// Paints the menu. Each row is a `ctx:item` hit with its index.
pub(crate) fn render(
    scene: &mut SceneBuilder,
    pal: &Palette2026,
    measurer: &dyn TextMeasurer,
    menu: &ContextMenu,
    viewport: (f32, f32),
    plates: &mut Plates,
) -> Rect {
    let r = menu.rect(measurer, viewport.0, viewport.1);
    float(scene, pal, r, FloatKind::Menu, FloatDepth::Base, plates);
    scene.push_hit(HitRegion {
        id: "ctx:bg".to_owned(),
        rect: r,
        cursor: CursorKind::Default,
        action: "ctx:noop".to_owned(),
        payload: String::new(),
    });
    let ui = TypeRole::Ui.metrics();
    let mono = TypeRole::mono_meta();
    let row_h = menu_row_height(menu.touch);
    let mut y = r.y + MENU_PAD;
    let mut group = menu.items.first().map(|item| item.group);
    for (i, item) in menu.items.iter().enumerate() {
        if group != Some(item.group) {
            y = menu_separator(scene, pal, r, y);
            group = Some(item.group);
        }
        let row = Rect::new(r.x + MENU_PAD, y, r.w - 2.0 * MENU_PAD, row_h);
        let id = format!("ctx:item:{i}");
        menu_row(scene, pal, row, &id, menu.active == Some(i), scene.motion(&id).hover);
        let mut right = row.right() - MENU_TEXT_X;
        if let Some(key) = &item.shortcut {
            let w = measurer.measure_width(key, mono.size, true, FontWeight::Regular);
            right -= w;
            label_in(scene, Rect::new(right, row.y, w, row.h), key, pal.fg3, mono, FontWeight::Regular, TextAlign::Left);
            right -= 16.0;
        }
        let x = row.x + MENU_TEXT_X;
        let label = truncate_end(measurer, &item.label, ui.size, false, FontWeight::Regular, (right - x).max(0.0));
        label_in(scene, Rect::new(x, row.y, (right - x).max(0.0), row.h), label, pal.fg1, ui, FontWeight::Regular,
            TextAlign::Left);
        scene.push_hit(HitRegion { id, rect: row, cursor: CursorKind::Pointer, action: "ctx:item".to_owned(), payload: i.to_string() });
        y += row_h;
    }
    r
}

/// The context area drawn above the topmost hit region at the point, the innermost first.
pub(crate) fn context_at<'a>(regions: &'a [ContextRegion], top_hit: Option<usize>, x: f32, y: f32) -> Option<&'a ContextRegion> {
    regions.iter()
        .filter(|region| region.rect.contains(x, y) && top_hit.is_none_or(|hit| region.z > hit))
        .max_by(|a, b| a.z.cmp(&b.z).then_with(|| (b.rect.w * b.rect.h).total_cmp(&(a.rect.w * a.rect.h))))
}

/// The bounds of a text selection's highlight.
fn union(rects: &[Rect]) -> Option<Rect> {
    let (first, rest) = rects.split_first()?;
    Some(rest.iter().fold(*first, |acc, r| {
        let (x, y) = (acc.x.min(r.x), acc.y.min(r.y));
        Rect::new(x, y, acc.right().max(r.right()) - x, acc.bottom().max(r.bottom()) - y)
    }))
}

impl VfWebApp {
    /// Opens the menu for `(x, y)`, or nothing when no item applies there.
    pub(crate) fn open_context_menu(&mut self, x: f32, y: f32, touch: bool, intents: &mut Vec<ClientIntent>) {
        self.tooltip.dismiss(self.now_ms);
        self.context_menu = None;
        if self.has_blocking_dialog() {
            return;
        }
        let top = self.last_frame.as_ref().and_then(|frame| frame.hit_regions.iter().rposition(|r| r.rect.contains(x, y)));
        let hit = top.and_then(|i| self.last_frame.as_ref()?.hit_regions.get(i).cloned());
        // A row of `/tree` keeps its own touch menu.
        if self.tree_nav.is_visible() {
            if let Some(hit) = hit.filter(|hit| hit.action == "nav:row") {
                self.handle_hit_action("nav:touch_menu", &hit.payload, intents);
            }
            return;
        }
        self.close_transient_menus("ctx:open");
        let coarse = touch || self.modality.coarse_pointer;
        if let Some(text) = self.selection_under(x, y) {
            let shortcut = Some(self.keycaps().chord("Mod+C"));
            self.show_context_menu(x, y, coarse, vec![Item { shortcut, ..Item::new("Copy", 0, Command::Copy(text)) }]);
            return;
        }
        self.clear_text_selection();
        if let Some(hit) = hit.as_ref().filter(|hit| matches!(hit.action.as_str(), "sessions:open" | "sessions:menu")) {
            // A session row opens the menu of its `···` key.
            self.handle_hit_action("sessions:menu", &hit.payload, intents);
            return;
        }
        let region = self.last_frame.as_ref().and_then(|frame| context_at(&frame.context_regions, top, x, y).cloned());
        let items = match (region, hit) {
            (Some(region), _) => self.region_items(&region),
            (None, Some(hit)) => self.hit_items(&hit),
            (None, None) => Vec::new(),
        };
        self.show_context_menu(x, y, coarse, items);
    }

    fn show_context_menu(&mut self, x: f32, y: f32, touch: bool, items: Vec<Item>) {
        if !items.is_empty() {
            self.context_menu = Some(ContextMenu { at: (x, y), items, active: None, touch });
        }
        self.needs_rerender = true;
    }

    fn keycaps(&self) -> crate::ui::Keycaps {
        crate::ui::Keycaps::new(self.key_router.control_is_mod())
    }

    /// The selected text when `(x, y)` lies on its highlight.
    fn selection_under(&self, x: f32, y: f32) -> Option<String> {
        let selection = [&self.detail_selection, &self.selection].into_iter().find(|s| s.has_selection())?;
        let measurer = crate::browser_measure::LiveMeasurer::new(&self.measurer);
        union(&selection.highlight_rects(&measurer)).filter(|r| r.contains(x, y))?;
        Some(selection.selected_text()).filter(|text| !text.is_empty())
    }


    fn can_rewind_from_menu(&self) -> bool {
        self.tree_allowed() && !self.run_busy()
    }

    fn region_items(&self, region: &ContextRegion) -> Vec<Item> {
        match region.kind {
            ContextKind::Code => vec![Item::new("Copy code", 0, Command::Copy(region.payload.clone()))],
            ContextKind::Table => vec![Item::new("Copy table", 0, Command::Copy(region.payload.clone()))],
            ContextKind::Message => {
                let Some((turn, block)) = region.payload.split_once(':')
                    .and_then(|(turn, block)| Some((turn.parse::<i64>().ok()?, block.parse::<usize>().ok()?)))
                else { return Vec::new() };
                let turns = self.stream_turns();
                let Some(text) = turns.iter().find(|t| t.node_id == turn).and_then(|t| match t.blocks.get(block) {
                    Some(crate::stream::TurnBlock::Prose(text)) => Some(text.trim().to_owned()),
                    _ => None,
                }) else { return Vec::new() };
                let mut items = vec![Item::new("Copy message", 0, Command::Copy(text))];
                if self.can_rewind_from_menu() && turn > 0 {
                    items.push(Item::new("Rewind to here…", 1, Command::Action("turn:rewind", turn.to_string())));
                }
                items
            }
        }
    }

    fn hit_items(&self, hit: &HitRegion) -> Vec<Item> {
        let payload = hit.payload.clone();
        match hit.action.as_str() {
            "prose:link" => vec![
                Item::new("Open link", 0, Command::Action("prose:link", payload.clone())),
                Item::new("Copy link", 0, Command::Copy(payload)),
            ],
            "prose:copy_code" => vec![Item::new("Copy code", 0, Command::Copy(payload))],
            "viewer:open" | "view:image" | "viewer:image" => {
                let Some((hash, name)) = self.image_under(&hit.action, &payload) else { return Vec::new() };
                let mut items = Vec::new();
                if hit.action != "viewer:image" && !self.viewer.is_open() {
                    let action = if hit.action == "view:image" { "view:image" } else { "viewer:open" };
                    items.push(Item::new("Open", 0, Command::Action(action, payload)));
                }
                items.push(Item::new("Copy image", 1, Command::CopyImage(hash.clone())));
                items.push(Item::new("Save image…", 1, Command::SaveImage { hash, file_name: name }));
                items
            }
            "turn:toggle_step" => {
                let Ok(node) = payload.parse::<i64>() else { return Vec::new() };
                let turns = self.stream_turns();
                if let Some(msg) = turns.iter().find(|t| t.node_id == node).and_then(|t| t.session_message.as_ref()) {
                    let mut items = Vec::new();
                    if !msg.message.trim().is_empty() {
                        items.push(Item::new("Copy message", 0, Command::Copy(msg.message.clone())));
                    }
                    if self.can_rewind_from_menu() {
                        items.push(Item::new("Rewind to here…", 1, Command::Action("turn:rewind", payload)));
                    }
                    return items;
                }
                turns.iter().flat_map(|turn| &turn.blocks).find_map(|block| match block {
                    crate::stream::TurnBlock::Tool(step) if step.node_id == node => {
                        let mut items = Vec::new();
                        if !step.summary.trim().is_empty() {
                            items.push(Item::new("Copy command", 0, Command::Copy(step.summary.clone())));
                        }
                        if !step.output.is_empty() {
                            items.push(Item::new("Copy output", 0, Command::Copy(step.output.clone())));
                        }
                        Some(items)
                    }
                    crate::stream::TurnBlock::Summary { node_id, text, .. } if *node_id == node && !text.is_empty() => {
                        Some(vec![Item::new("Copy message", 0, Command::Copy(text.clone()))])
                    }
                    _ => None,
                }).unwrap_or_default()
            }
            "turn:hover" => {
                let Ok(turn) = payload.parse::<i64>() else { return Vec::new() };
                let mut items = Vec::new();
                if let Some(prompt) = self.stream_turns().into_iter().find(|t| t.node_id == turn && !t.hide_prompt)
                    .map(|t| t.prompt).filter(|prompt| !prompt.trim().is_empty())
                {
                    items.push(Item::new("Copy message", 0, Command::Copy(prompt)));
                }
                if self.can_rewind_from_menu() {
                    items.push(Item::new("Rewind to here…", 1, Command::Action("turn:rewind", payload)));
                }
                items
            }
            "team:peek" => {
                let Some(team) = self.team.as_ref() else { return Vec::new() };
                let Some(member) = team.snapshot.members.iter().find(|m| m.session == payload) else { return Vec::new() };
                let mut items = Vec::new();
                if !team.snapshot.archived && member.status != "exited" {
                    items.push(Item::new(format!("Message {}", member.name), 0, Command::Action("team:message", payload.clone())));
                }
                if team.stop_target_for_member(&payload).is_some() {
                    items.push(Item::new("Stop", 0, Command::Action("team:stop_member", payload)));
                }
                items
            }
            _ => Vec::new(),
        }
    }

    /// The content hash and file name of the image a hit region shows.
    fn image_under(&self, action: &str, payload: &str) -> Option<(String, String)> {
        match action {
            "view:image" => Some((payload.to_owned(), "image".to_owned())),
            "viewer:image" => self.viewer.current().filter(|item| item.hash.len() == 64).map(|item| (item.hash.clone(), item.name.clone())),
            _ => {
                if let Some((message, idx)) = self.team_post_image(payload) {
                    let files = self.team_post_files(message)?;
                    return files.get(idx).filter(|a| a.is_image()).map(|a| (a.content_hash.clone(), a.name.clone()));
                }
                let (node, idx) = payload.split_once(':')?;
                let (node, idx) = (node.parse::<i64>().ok()?, idx.parse::<usize>().ok()?);
                let turns = self.stream_turns();
                let attachments = turns.iter().find(|turn| turn.node_id == node).map(|turn| &turn.attachments)
                    .or_else(|| turns.iter().flat_map(|turn| &turn.blocks).find_map(|block| match block {
                        crate::stream::TurnBlock::Images(block) if block.call_node_id == node => Some(&block.images),
                        _ => None,
                    }))?;
                attachments.get(idx).filter(|a| a.is_image()).map(|a| (a.content_hash.clone(), a.name.clone()))
            }
        }
    }

    /// Runs the item at `index` and closes the menu.
    pub(crate) fn run_context_item(&mut self, index: usize, intents: &mut Vec<ClientIntent>) {
        let Some(item) = self.context_menu.take().and_then(|menu| menu.items.into_iter().nth(index)) else { return };
        self.needs_rerender = true;
        match item.command {
            Command::Copy(text) => intents.push(ClientIntent::CopyText { text }),
            Command::Action(action, payload) => {
                self.handle_hit_action(action, &payload, intents);
            }
            Command::CopyImage(hash) => intents.push(ClientIntent::CopyImage { hash }),
            Command::SaveImage { hash, file_name } => intents.push(ClientIntent::DownloadBlob { hash, file_name }),
        }
    }

    /// When the menu is the top surface, arrow keys move through it, `Enter` runs the row and
    /// `Esc` closes it. Other keys pass through.
    pub(crate) fn context_menu_key(&mut self, key: &str, intents: &mut Vec<ClientIntent>) -> bool {
        if self.top_escape_surface() != Some(crate::surfaces::SurfaceId::ContextMenu) {
            return false;
        }
        let Some(menu) = self.context_menu.as_mut() else { return false };
        let len = menu.items.len();
        match key {
            "ArrowDown" => menu.active = Some(menu.active.map_or(0, |i| (i + 1) % len)),
            "ArrowUp" => menu.active = Some(menu.active.map_or(len - 1, |i| (i + len - 1) % len)),
            "Escape" => self.context_menu = None,
            "Enter" => match menu.active {
                Some(index) => self.run_context_item(index, intents),
                None => return false,
            },
            _ => return false,
        }
        self.needs_rerender = true;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn menu(at: (f32, f32), rows: usize, groups: usize) -> ContextMenu {
        ContextMenu {
            at,
            items: (0..rows).map(|i| Item::new(format!("Item {i}"), (i * groups / rows.max(1)) as u8, Command::Copy(String::new()))).collect(),
            active: None,
            touch: false,
        }
    }

    #[test]
    fn menu_opens_below_right_of_the_pointer_and_flips_inside_every_corner() {
        let measurer = vf_gpui::text::CachedTextMeasurer::new();
        let (vw, vh) = (800.0, 600.0);
        for (at, flip_x, flip_y) in [((10.0, 10.0), false, false), ((790.0, 10.0), true, false),
            ((10.0, 590.0), false, true), ((790.0, 590.0), true, true)]
        {
            let r = menu(at, 4, 2).rect(&measurer, vw, vh);
            assert!(r.x >= EDGE && r.y >= EDGE && r.right() <= vw - EDGE && r.bottom() <= vh - EDGE, "{at:?} {r:?}");
            assert_eq!(r.x < at.0, flip_x, "{at:?}");
            assert_eq!(r.y < at.1, flip_y, "{at:?}");
            if !flip_x { assert_eq!(r.x, at.0 + OFFSET); }
            assert!((MIN_W..=MAX_W).contains(&r.w));
        }
        let rows = menu((0.0, 0.0), 3, 2);
        assert_eq!(rows.height(), 2.0 * MENU_PAD + 3.0 * crate::ui::menu::MENU_ROW_H + MENU_SEP_H, "one line between two groups");
    }

    #[test]
    fn context_area_counts_only_above_the_topmost_hit_and_prefers_the_innermost() {
        let region = |kind, z, rect| ContextRegion { rect, kind, payload: String::new(), z };
        let message = region(ContextKind::Message, 2, Rect::new(0.0, 0.0, 400.0, 300.0));
        let code = region(ContextKind::Code, 2, Rect::new(10.0, 50.0, 300.0, 100.0));
        let regions = [code.clone(), message.clone()];
        assert_eq!(context_at(&regions, Some(1), 20.0, 60.0), Some(&code), "code inside a reply");
        assert_eq!(context_at(&regions, None, 20.0, 200.0), Some(&message));
        assert_eq!(context_at(&regions, Some(2), 20.0, 60.0), None, "a link or a dialog above the area wins");
        assert_eq!(context_at(&regions, None, 500.0, 60.0), None, "outside every area");
    }
}
