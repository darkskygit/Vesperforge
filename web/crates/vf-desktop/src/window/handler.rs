use std::time::Instant;

use vf_web::app::UiEvent;
use winit::application::ApplicationHandler;
use winit::event::{ElementState, Ime, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow};
use winit::window::WindowId;

use crate::ime::KeyMods;
use crate::macos_menu;

use super::DesktopEvent;
use super::ThemeSelection;
use super::app::DesktopApp;
use super::policy::{map_key_name, next_multi_window_deadline};

impl ApplicationHandler<DesktopEvent> for DesktopApp {
    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: DesktopEvent) {
        match event {
            DesktopEvent::Transport(window_id, ev) => {
                if let Some(win) = self.windows.get_mut(&window_id) {
                    if win.transport.handle_event(&mut win.app, ev) {
                        win.dirty = true;
                    }
                    win.reapply_pending_deep_link_confirm_if_needed();
                    let frame_intents = win.app.take_frame_intents();
                    if !frame_intents.is_empty() {
                        win.execute_intents(frame_intents);
                    }
                    win.drain_host_effects();
                    win.sync_window_title();
                }
                self.drain_window_cross_effects(window_id);
                self.sync_dock_badge();
            }
            DesktopEvent::MenuAction(action) => {
                self.execute_desktop_action(event_loop, None, action, false);
            }
            DesktopEvent::OpenUrlsPending => {
                self.drain_pending_urls(event_loop, false);
            }
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.windows.is_empty() {
            let (initial_target, initial_confirm_cwd, initial_consumed_budget) =
                self.consume_initial_boot_target();
            if let Some(win_id) = self.spawn_window(event_loop, initial_target)
                && let Some(cwd) = initial_confirm_cwd
                && let Some(win) = self.windows.get_mut(&win_id)
            {
                win.arm_deep_link_confirm(cwd);
            }
            if self.has_pending_urls() {
                self.drain_pending_urls(event_loop, initial_consumed_budget);
            }
            return;
        }
        if !self.any_visible_window()
            && let Some(active_id) = self.active_window_id()
        {
            if let Some(win) = self.windows.get_mut(&active_id) {
                win.show_window(true);
            }
            self.drain_window_cross_effects(active_id);
            self.sync_dock_badge();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if matches!(event, WindowEvent::CloseRequested) {
            self.close_or_hide_window(window_id);
            return;
        }

        if let WindowEvent::MouseInput {
            state: ElementState::Pressed,
            button: MouseButton::Left,
            ..
        } = event
            && self.resolved_endpoint.is_some()
            && let Some(win) = self.windows.get_mut(&window_id)
            && win.modifiers.super_key()
            && !win.modifiers.alt_key()
            && !win.modifiers.control_key()
            && !win.modifiers.shift_key()
        {
            let (x, y) = win.cursor;
            if let Some(target) = win.resolve_cmd_click_target(x, y) {
                let _ = self.spawn_window(event_loop, Some(target));
                return;
            }
        }

        if let WindowEvent::KeyboardInput { ref event, .. } = event
            && event.state == ElementState::Pressed
        {
            let matched = self.windows.get(&window_id).and_then(|win| {
                let key_name = map_key_name(&event.logical_key)?;
                let in_tree_search = win.native_input
                    && win.input_host.active_ephemeral_purpose() == Some("tree-search");
                macos_menu::match_desktop_shortcut(
                    win.modifiers.super_key(),
                    win.modifiers.control_key(),
                    win.modifiers.alt_key(),
                    win.modifiers.shift_key(),
                    &key_name,
                    in_tree_search,
                )
            });
            if let Some(action) = matched {
                self.execute_desktop_action(event_loop, Some(window_id), action, event.repeat);
                return;
            }
        }

        let mut new_saved_size = None;
        let mut focus_gained = false;
        let mut render_err = None;
        let mut badge_dirty = false;

        {
            let Some(win) = self.windows.get_mut(&window_id) else {
                return;
            };
            let dpr = win.window.scale_factor().max(1.0) as f32;
            match event {
                WindowEvent::CloseRequested => {}
                WindowEvent::Resized(new_size) => {
                    win.configure_layer_size(new_size, f64::from(dpr));
                    let logical_w = (new_size.width as f32 / dpr).round().max(1.0) as u32;
                    let logical_h = (new_size.height as f32 / dpr).round().max(1.0) as u32;
                    let (clamped_w, clamped_h) = super::clamp_window_size(logical_w, logical_h);
                    win.transport.save_window_size(clamped_w, clamped_h);
                    new_saved_size = Some((clamped_w, clamped_h));
                    win.renderer.invalidate_content_cache();
                    win.has_presented = false;
                    if let Err(err) = win.render_now(true) {
                        render_err = Some(err);
                    }
                    win.dirty = false;
                    badge_dirty = true;
                }
                WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                    win.configure_layer_size(win.window.inner_size(), scale_factor);
                    win.renderer.invalidate_content_cache();
                    win.has_presented = false;
                    if let Err(err) = win.render_now(true) {
                        render_err = Some(err);
                    }
                    win.dirty = false;
                    badge_dirty = true;
                }
                WindowEvent::ThemeChanged(theme) => {
                    if self.cfg.theme == ThemeSelection::System {
                        win.apply_theme(theme);
                    }
                }
                WindowEvent::Focused(focused) => {
                    if focused {
                        focus_gained = true;
                        if !win.window_visible {
                            win.window_visible = true;
                            win.has_presented = false;
                        }
                    }
                    win.window_focused = focused;
                    win.sync_app_visibility();
                    if win.native_input {
                        let evs = win.input_host.set_window_focused(focused, win.now_ms());
                        win.dispatch_ui_events(evs);
                        win.apply_ime_ops();
                    }
                    badge_dirty = true;
                    if win.window_visible {
                        win.dirty = true;
                    }
                }
                WindowEvent::Ime(ime) if win.native_input => {
                    let now = win.now_ms();
                    let evs = match ime {
                        Ime::Preedit(raw, clause) => {
                            win.input_host.handle_ime_preedit(raw, clause, now)
                        }
                        Ime::Commit(text) => win.input_host.handle_ime_commit(text, now),
                        Ime::Disabled => win.input_host.handle_ime_disabled(now),
                        Ime::Enabled => Vec::new(),
                    };
                    if !evs.is_empty() {
                        win.dispatch_ui_events(evs);
                        win.dirty = true;
                    } else if win.input_host.is_visual_dirty() {
                        win.dirty = true;
                    }
                    win.apply_ime_ops();
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let x = position.x as f32 / dpr;
                    let y = position.y as f32 / dpr;
                    win.cursor = (x, y);
                    if win.native_input && win.input_host.handle_pointer_move(x, y, &*win.measurer)
                    {
                        win.dirty = true;
                    } else {
                        let intents = win.app.dispatch_ui_event(UiEvent::PointerMove { x, y });
                        win.execute_intents(intents);
                        win.update_cursor(x, y);
                        win.dirty = true;
                    }
                }
                WindowEvent::CursorLeft { .. } => {
                    let intents = win.app.dispatch_ui_event(UiEvent::PointerLeave);
                    win.execute_intents(intents);
                    win.dirty = true;
                }
                WindowEvent::MouseInput { state, button, .. } => {
                    let (x, y) = win.cursor;
                    if win.native_input
                        && button == MouseButton::Left
                        && state == ElementState::Released
                    {
                        win.input_host.handle_pointer_up();
                    }
                    let mut consumed = false;
                    let intents = match (state, button) {
                        (ElementState::Pressed, MouseButton::Right) => win
                            .app
                            .dispatch_ui_event(UiEvent::ContextMenu { x, y, touch: false }),
                        (ElementState::Pressed, btn) => {
                            let clicks = win.clicks.register(x, y);
                            let shift = win.modifiers.shift_key();
                            if btn == MouseButton::Left
                                && win.try_handle_deep_link_toast_click(x, y)
                            {
                                consumed = true;
                            }
                            if !consumed && win.native_input && btn == MouseButton::Left {
                                let outcome = win.input_host.handle_pointer_down(
                                    x,
                                    y,
                                    clicks,
                                    shift,
                                    &*win.measurer,
                                    win.now_ms(),
                                );
                                win.dispatch_ui_events(outcome.ui_events);
                                win.apply_ime_ops();
                                if let Some(ep) = outcome.open_surface {
                                    win.open_surface_in_browser(&ep);
                                }
                                consumed = outcome.consumed;
                            }
                            if consumed {
                                Vec::new()
                            } else {
                                let button_id = match btn {
                                    MouseButton::Left => 0,
                                    MouseButton::Middle => 1,
                                    MouseButton::Right => 2,
                                    _ => 0,
                                };
                                win.app.dispatch_ui_event(UiEvent::PointerDown {
                                    x,
                                    y,
                                    clicks,
                                    shift,
                                    mod_primary: win.modifiers.super_key(),
                                    button: button_id,
                                    touch: false,
                                })
                            }
                        }
                        (ElementState::Released, _) => {
                            win.app.dispatch_ui_event(UiEvent::PointerUp { x, y })
                        }
                    };
                    if !consumed {
                        win.execute_intents(intents);
                    }
                    win.dirty = true;
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let (x, y) = win.cursor;
                    let (dx, dy, mode) = match delta {
                        MouseScrollDelta::PixelDelta(pos) => {
                            (-pos.x as f32 / dpr, -pos.y as f32 / dpr, 0u8)
                        }
                        MouseScrollDelta::LineDelta(lx, ly) => (-lx, -ly, 1u8),
                    };
                    if win.native_input
                        && win.input_host.handle_wheel(
                            x,
                            y,
                            if mode == 1 { dy * 24.0 } else { dy },
                            &*win.measurer,
                        )
                    {
                        win.dirty = true;
                    } else {
                        let intents = win.app.dispatch_ui_event(UiEvent::Wheel {
                            x,
                            y,
                            delta_x: dx,
                            delta_y: dy,
                            delta_mode: mode,
                        });
                        win.execute_intents(intents);
                        win.dirty = true;
                    }
                }
                WindowEvent::ModifiersChanged(new_mods) => {
                    win.modifiers = new_mods.state();
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if event.state == ElementState::Pressed {
                        let key_name = map_key_name(&event.logical_key);
                        let text = event.text.as_deref();
                        if key_name.is_some() || text.is_some() {
                            let (sid, bid) = win.active_session_branch();
                            let mut handled_by_input = false;
                            if win.native_input && win.input_host.has_active_input() {
                                let now = win.now_ms();
                                let mods = KeyMods {
                                    mod_primary: win.modifiers.super_key(),
                                    ctrl: win.modifiers.control_key(),
                                    alt: win.modifiers.alt_key(),
                                    shift: win.modifiers.shift_key(),
                                };
                                let menu_open = win.app.composer_has_slash_matches()
                                    || win.last_hit_regions.iter().any(|h| {
                                        matches!(
                                            h.action.as_str(),
                                            "mention:select" | "mention:select_skill"
                                        ) || h.id == "composer:slash_menu"
                                    });
                                let has_pause = win.app.has_pending_pause_card()
                                    || win
                                        .app
                                        .team
                                        .as_ref()
                                        .is_some_and(|t| t.latest_question().is_some());
                                let out = win.input_host.handle_key_down(
                                    key_name.as_deref().unwrap_or(""),
                                    text,
                                    mods,
                                    event.repeat,
                                    menu_open,
                                    has_pause,
                                    &*win.measurer,
                                    now,
                                );
                                win.dispatch_ui_events(out.ui_events);
                                if out.try_tree_undo {
                                    let (handled, intents) = win.app.route_key_down_with_repeat(
                                        true,
                                        false,
                                        false,
                                        false,
                                        "z".into(),
                                        event.repeat,
                                        &sid,
                                        &bid,
                                    );
                                    if handled {
                                        win.execute_intents(intents);
                                    } else {
                                        let evs = win.input_host.undo_active(now);
                                        win.dispatch_ui_events(evs);
                                    }
                                    win.apply_ime_ops();
                                    win.dirty = true;
                                    handled_by_input = true;
                                } else {
                                    win.apply_ime_ops();
                                    if out.consumed && !out.route_to_app {
                                        win.dirty = true;
                                        handled_by_input = true;
                                    }
                                }
                            }
                            if !handled_by_input && let Some(key_name) = key_name {
                                let (_, intents) = win.app.route_key_down_with_repeat(
                                    win.modifiers.super_key(),
                                    win.modifiers.control_key(),
                                    win.modifiers.alt_key(),
                                    win.modifiers.shift_key(),
                                    key_name,
                                    event.repeat,
                                    &sid,
                                    &bid,
                                );
                                win.execute_intents(intents);
                                win.dirty = true;
                            }
                        }
                    }
                }
                WindowEvent::HoveredFile(_) => {
                    let intents = win
                        .app
                        .dispatch_ui_event(UiEvent::StageDragOver { active: true });
                    win.execute_intents(intents);
                    win.dirty = true;
                }
                WindowEvent::HoveredFileCancelled => {
                    let intents = win
                        .app
                        .dispatch_ui_event(UiEvent::StageDragOver { active: false });
                    win.execute_intents(intents);
                    win.dirty = true;
                }
                WindowEvent::DroppedFile(path) => {
                    win.pending_dropped_files.push(path);
                    win.dirty = true;
                }
                WindowEvent::RedrawRequested => {
                    win.dirty = false;
                    if let Err(err) = win.render_now(false) {
                        render_err = Some(err);
                    }
                    badge_dirty = true;
                }
                _ => {}
            }
        }

        if let Some((w, h)) = new_saved_size {
            self.cfg.width = w;
            self.cfg.height = h;
        }
        if focus_gained {
            self.window_order.touch(window_id);
        }
        self.drain_window_cross_effects(window_id);
        if badge_dirty {
            self.sync_dock_badge();
        }
        if let Some(err) = render_err {
            self.fatal_error = Some(err);
            event_loop.exit();
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let mut cross_sources = Vec::new();
        let mut any_redraw = false;
        let now_inst = Instant::now();

        for (&id, win) in &mut self.windows {
            if !win.window_visible {
                win.dirty = false;
                win.next_deadline = None;
                continue;
            }
            if !win.pending_dropped_files.is_empty() {
                win.process_dropped_files();
                if !win.pending_cross_effects.is_empty() {
                    cross_sources.push(id);
                }
            }
            if win.dirty {
                win.dirty = false;
                win.window.request_redraw();
                any_redraw = true;
                continue;
            }
            if let Some(deadline) = win.next_deadline
                && now_inst >= deadline
            {
                win.next_deadline = None;
                if win.native_input {
                    let now = win.now_ms();
                    let _ = win.input_host.tick_caret_blink(now);
                }
                win.window.request_redraw();
                any_redraw = true;
            }
        }

        for id in cross_sources {
            self.drain_window_cross_effects(id);
        }

        if any_redraw {
            return;
        }

        match next_multi_window_deadline(
            self.windows
                .values()
                .map(|w| (w.window_visible, w.next_deadline)),
        ) {
            Some(deadline) => event_loop.set_control_flow(ControlFlow::WaitUntil(deadline)),
            None => event_loop.set_control_flow(ControlFlow::Wait),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        self.shutdown_all_windows();
    }
}
