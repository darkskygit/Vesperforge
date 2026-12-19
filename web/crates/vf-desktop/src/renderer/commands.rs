use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use vf_gpui::layout::Rect;
use vf_gpui::scene::{DrawCommand, FontWeight, IconId, TextAlign};

use crate::color::parse_css_color;
use crate::core_text::{CoreTextMeasurer, optical_baseline};
use crate::svg_path::{IconFill, PathOp, icon_spec, parse_svg_path};

use super::mask::{render_cg_mask, split_subpaths, subpaths_disjoint};
use super::{GradStop, MaskEntry, MetalRenderer, Prim, Scope};

impl MetalRenderer {
    pub(super) fn record_commands(
        &mut self,
        cmds: &[DrawCommand],
        measurer: &CoreTextMeasurer,
        dark: bool,
        dpr: f32,
        w_px: f32,
        h_px: f32,
    ) {
        let mut stack = vec![Scope {
            alpha: 1.0,
            scale: dpr,
            tx: 0.0,
            ty: 0.0,
            clip: [0.0, 0.0, w_px, h_px],
        }];
        for cmd in cmds {
            let sc = stack.last().copied().unwrap_or(Scope {
                alpha: 1.0,
                scale: dpr,
                tx: 0.0,
                ty: 0.0,
                clip: [0.0, 0.0, w_px, h_px],
            });
            let tr = |r: Rect| {
                [
                    sc.tx + r.x * sc.scale,
                    sc.ty + r.y * sc.scale,
                    r.w * sc.scale,
                    r.h * sc.scale,
                ]
            };
            let col = |s: &str| {
                let mut c = parse_css_color(s);
                c[3] *= sc.alpha;
                c
            };
            match cmd {
                DrawCommand::PushClip { rect } => {
                    let r = tr(*rect);
                    stack.push(Scope {
                        clip: [
                            sc.clip[0].max(r[0]),
                            sc.clip[1].max(r[1]),
                            sc.clip[2].min(r[0] + r[2]),
                            sc.clip[3].min(r[1] + r[3]),
                        ],
                        ..sc
                    });
                }
                DrawCommand::PopClip | DrawCommand::PopLayer => {
                    if stack.len() > 1 {
                        stack.pop();
                    }
                }
                DrawCommand::PushLayer {
                    alpha,
                    scale,
                    origin_x,
                    origin_y,
                    offset_x,
                    offset_y,
                } => {
                    stack.push(Scope {
                        alpha: sc.alpha * alpha.clamp(0.0, 1.0),
                        scale: sc.scale * *scale,
                        tx: sc.tx + sc.scale * (*offset_x + *origin_x * (1.0 - *scale)),
                        ty: sc.ty + sc.scale * (*offset_y + *origin_y * (1.0 - *scale)),
                        clip: sc.clip,
                    });
                }
                DrawCommand::FillRect {
                    rect,
                    color,
                    radius,
                } => {
                    let r = tr(*rect);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, 1.0),
                            rect: r,
                            clip: sc.clip,
                            color0: col(color),
                            p0: [radius.max(0.0) * sc.scale, 0.0, sc.scale, 0.0],
                            kind: 0,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::StrokeRect {
                    rect,
                    color,
                    width,
                    radius,
                    dashed,
                } => {
                    let (r, w) = (tr(*rect), *width * sc.scale);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, w * 0.5 + 1.5),
                            rect: r,
                            clip: sc.clip,
                            color0: col(color),
                            p0: [radius.max(0.0) * sc.scale, w, sc.scale, 0.0],
                            kind: 1,
                            flags: u32::from(*dashed),
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Line {
                    x1,
                    y1,
                    x2,
                    y2,
                    color,
                    width,
                } => {
                    let (ax, ay) = (sc.tx + *x1 * sc.scale, sc.ty + *y1 * sc.scale);
                    let (bx, by, w) = (
                        sc.tx + *x2 * sc.scale,
                        sc.ty + *y2 * sc.scale,
                        *width * sc.scale,
                    );
                    let p = w * 0.5 + 1.5;
                    self.push_prim(
                        Prim {
                            bounds: [
                                ax.min(bx) - p,
                                ay.min(by) - p,
                                (ax - bx).abs() + 2.0 * p,
                                (ay - by).abs() + 2.0 * p,
                            ],
                            rect: [ax, ay, bx, by],
                            clip: sc.clip,
                            color0: col(color),
                            p0: [0.0, w, sc.scale, 0.0],
                            kind: 2,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Text {
                    x,
                    y,
                    text,
                    color,
                    size,
                    line_height,
                    mono,
                    weight,
                    italic,
                    max_width,
                    align,
                } => {
                    let fw = font_weight(*weight);
                    let fit =
                        max_width.map(|mw| measurer.fit_text(text, mw, *size, *mono, fw, *italic));
                    let sh = measurer.shape_line_cached(
                        fit.as_deref().unwrap_or(text),
                        *size,
                        *mono,
                        fw,
                        *italic,
                    );
                    let ax = match align {
                        TextAlign::Left => *x,
                        TextAlign::Center => *x - sh.width * 0.5,
                        TextAlign::Right => *x - sh.width,
                    };
                    let base_y = optical_baseline(*y, *line_height, *size, sh.cap_height);
                    self.emit_shaped(
                        &sh,
                        sc.tx + ax * sc.scale,
                        sc.ty + base_y * sc.scale,
                        *size,
                        sc.scale,
                        sc.clip,
                        col(color),
                    );
                }
                DrawCommand::TextRun {
                    x,
                    baseline,
                    text,
                    color,
                    size,
                    mono,
                    weight,
                    background,
                } => {
                    if let Some(bg) = background {
                        let r = tr(bg.rect);
                        self.push_prim(
                            Prim {
                                bounds: expand(r, 1.0),
                                rect: r,
                                clip: sc.clip,
                                color0: col(&bg.color),
                                p0: [4.0 * sc.scale, 0.0, sc.scale, 0.0],
                                kind: 0,
                                ..Prim::default()
                            },
                            None,
                        );
                    }
                    let sh =
                        measurer.shape_line_cached(text, *size, *mono, font_weight(*weight), false);
                    self.emit_shaped(
                        &sh,
                        sc.tx + *x * sc.scale,
                        sc.ty + *baseline * sc.scale,
                        *size,
                        sc.scale,
                        sc.clip,
                        col(color),
                    );
                }
                DrawCommand::Image {
                    hash,
                    rect,
                    cover,
                    radius,
                } => {
                    self.frame_tick = self.frame_tick.wrapping_add(1);
                    if let Some(img) = self.images.get_mut(hash) {
                        img.last_used = self.frame_tick;
                        let (iw, ih, tex, rr) = (
                            img.width as f32,
                            img.height as f32,
                            img.tex.clone(),
                            tr(*rect),
                        );
                        let fit = if *cover {
                            (rect.w / iw).max(rect.h / ih)
                        } else {
                            (rect.w / iw).min(rect.h / ih)
                        };
                        let dst = tr(Rect::new(
                            rect.x + (rect.w - iw * fit) * 0.5,
                            rect.y + (rect.h - ih * fit) * 0.5,
                            iw * fit,
                            ih * fit,
                        ));
                        let clip_r = if *cover || *radius > 0.0 {
                            [
                                sc.clip[0].max(rr[0]),
                                sc.clip[1].max(rr[1]),
                                sc.clip[2].min(rr[0] + rr[2]),
                                sc.clip[3].min(rr[1] + rr[3]),
                            ]
                        } else {
                            sc.clip
                        };
                        let flags = u32::from(fit * sc.scale >= 2.0) * 2
                            | u32::from(*cover || *radius > 0.0) * 4;
                        self.push_prim(
                            Prim {
                                bounds: dst,
                                rect: rr,
                                clip: clip_r,
                                color0: [1.0, 1.0, 1.0, sc.alpha],
                                uv: [0.0, 0.0, 1.0, 1.0],
                                p0: [radius.max(0.0) * sc.scale, 0.0, sc.scale, 0.0],
                                kind: 4,
                                flags,
                                ..Prim::default()
                            },
                            Some(tex),
                        );
                    } else {
                        let r = tr(*rect);
                        let rad = if *radius == 0.0 { 8.0 } else { *radius } * sc.scale;
                        let sz = 20.0f32.min(rect.w).min(rect.h);
                        let (bd, ink) = if dark {
                            (
                                [1.0, 1.0, 1.0, 20.0 / 255.0 * sc.alpha],
                                [0.431, 0.435, 0.424, sc.alpha],
                            )
                        } else {
                            (
                                [0.0, 0.0, 0.0, 20.0 / 255.0 * sc.alpha],
                                [0.604, 0.604, 0.580, sc.alpha],
                            )
                        };
                        self.push_prim(
                            Prim {
                                bounds: expand(r, sc.scale + 1.0),
                                rect: r,
                                clip: sc.clip,
                                color0: bd,
                                p0: [rad, sc.scale, sc.scale, 0.0],
                                kind: 1,
                                ..Prim::default()
                            },
                            None,
                        );
                        self.emit_icon(
                            IconId::Image,
                            Rect::new(
                                rect.x + (rect.w - sz) * 0.5,
                                rect.y + (rect.h - sz) * 0.5,
                                sz,
                                sz,
                            ),
                            1.5,
                            ink,
                            sc,
                        );
                    }
                }
                DrawCommand::Spinner {
                    cx,
                    cy,
                    radius,
                    color,
                    phase_deg,
                } => {
                    let trk = if dark {
                        [1.0, 1.0, 1.0, 0.14 * sc.alpha]
                    } else {
                        [0.0, 0.0, 0.0, 0.14 * sc.alpha]
                    };
                    self.emit_arc(*cx, *cy, *radius, 0.0, 360.0, 1.5, trk, sc);
                    self.emit_arc(
                        *cx,
                        *cy,
                        *radius,
                        *phase_deg - 90.0,
                        90.0,
                        1.5,
                        col(color),
                        sc,
                    );
                }
                DrawCommand::Shadow {
                    rect,
                    radius,
                    offset_y,
                    blur,
                    color,
                } => {
                    let r = tr(*rect);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, (*blur * 1.5 + offset_y.abs() + 2.0) * sc.scale),
                            rect: r,
                            clip: sc.clip,
                            color0: col(color),
                            p0: [
                                radius.max(0.0) * sc.scale,
                                (*blur * 0.5 * sc.scale).max(0.001),
                                sc.scale,
                                *offset_y * sc.scale,
                            ],
                            kind: 5,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::GradientFill { rect, top, bottom } => {
                    let r = tr(*rect);
                    let p1 = if rect.w <= 48.0 && rect.h > rect.w {
                        [r[0], r[1], r[0] + r[2], r[1]]
                    } else {
                        [r[0], r[1], r[0], r[1] + r[3]]
                    };
                    self.push_prim(
                        Prim {
                            bounds: r,
                            rect: r,
                            clip: sc.clip,
                            color0: col(top),
                            color1: col(bottom),
                            p1,
                            kind: 6,
                            stop_count: 0,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::GradientStroke {
                    rect,
                    radius,
                    top,
                    bottom,
                } => {
                    let r = tr(*rect);
                    self.push_prim(
                        Prim {
                            bounds: expand(r, 1.0),
                            rect: r,
                            clip: sc.clip,
                            color0: col(top),
                            color1: col(bottom),
                            p0: [radius.max(0.0) * sc.scale, sc.scale, sc.scale, 0.0],
                            kind: 7,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::LinearGradient {
                    rect,
                    radius,
                    x0,
                    y0,
                    x1,
                    y1,
                    stops,
                } => {
                    if stops.is_empty() {
                        continue;
                    }
                    let r = tr(*rect);
                    let off = self.stops.len() as u32;
                    let mut sorted: Vec<(f32, [f32; 4])> = stops
                        .iter()
                        .map(|s| (s.offset.clamp(0.0, 1.0), col(&s.color)))
                        .collect();
                    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for &(offset, color) in &sorted {
                        self.stops.push(GradStop {
                            color,
                            offset,
                            _pad: [0.0; 3],
                        });
                    }
                    self.push_prim(
                        Prim {
                            bounds: expand(r, 1.0),
                            rect: r,
                            clip: sc.clip,
                            p0: [radius.max(0.0) * sc.scale, 0.0, sc.scale, 0.0],
                            p1: [
                                sc.tx + *x0 * sc.scale,
                                sc.ty + *y0 * sc.scale,
                                sc.tx + *x1 * sc.scale,
                                sc.ty + *y1 * sc.scale,
                            ],
                            kind: 6,
                            stop_offset: off,
                            stop_count: sorted.len() as u32,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Arc {
                    cx,
                    cy,
                    radius,
                    start_deg,
                    sweep_deg,
                    color,
                    width,
                } => {
                    self.emit_arc(
                        *cx,
                        *cy,
                        *radius,
                        *start_deg,
                        *sweep_deg,
                        *width,
                        col(color),
                        sc,
                    );
                }
                DrawCommand::Dot {
                    cx,
                    cy,
                    radius,
                    color,
                    fill,
                    width,
                } => {
                    let (px, py) = (sc.tx + *cx * sc.scale, sc.ty + *cy * sc.scale);
                    let (pr, pw) = (*radius * sc.scale, *width * sc.scale);
                    let p = pr + pw + 2.0;
                    self.push_prim(
                        Prim {
                            bounds: [px - p, py - p, p * 2.0, p * 2.0],
                            rect: [px, py, pr, fill.clamp(0.0, 1.0)],
                            clip: sc.clip,
                            color0: col(color),
                            p0: [0.0, pw, sc.scale, 0.0],
                            kind: 9,
                            ..Prim::default()
                        },
                        None,
                    );
                }
                DrawCommand::Icon {
                    id,
                    rect,
                    color,
                    stroke,
                } => {
                    self.emit_icon(*id, *rect, *stroke, col(color), sc);
                }
                DrawCommand::Path { d, color, stroke } => {
                    let Ok(ops) = parse_svg_path(d) else { continue };
                    if ops.is_empty() {
                        continue;
                    }
                    let c = col(color);
                    let sw = stroke.unwrap_or(0.0);
                    let fill_only = stroke.is_none();
                    let scale_q = (sc.scale * 100.0).round() as u32;
                    let subs = split_subpaths(&ops);
                    if subs.len() > 1 && subpaths_disjoint(&subs, sc.scale, sw, fill_only) {
                        for (idx, sub) in subs.into_iter().enumerate() {
                            let key = hash_key(&(1u8, d, idx, stroke.map(f32::to_bits), scale_q));
                            if let Some(m) = self.rasterize_mask(key, sc.scale, sw, fill_only, sub)
                            {
                                self.emit_mask(m, sc.tx + m.ox, sc.ty + m.oy, sc.clip, c);
                            }
                        }
                    } else {
                        let key = hash_key(&(1u8, d, stroke.map(f32::to_bits), scale_q));
                        if let Some(m) = self.rasterize_mask(key, sc.scale, sw, fill_only, &ops) {
                            self.emit_mask(m, sc.tx + m.ox, sc.ty + m.oy, sc.clip, c);
                        }
                    }
                }
                DrawCommand::Polyline {
                    points,
                    color,
                    width,
                } => {
                    let Some((&first, rest)) = points.split_first() else {
                        continue;
                    };
                    let mut ops = Vec::with_capacity(points.len());
                    ops.push(PathOp::MoveTo(first[0], first[1]));
                    for &[x, y] in rest {
                        ops.push(PathOp::LineTo(x, y));
                    }
                    let mut h = DefaultHasher::new();
                    2u8.hash(&mut h);
                    for &[x, y] in points {
                        x.to_bits().hash(&mut h);
                        y.to_bits().hash(&mut h);
                    }
                    width.to_bits().hash(&mut h);
                    ((sc.scale * 100.0).round() as u32).hash(&mut h);
                    if let Some(m) = self.rasterize_mask(h.finish(), sc.scale, *width, false, &ops)
                    {
                        self.emit_mask(m, sc.tx + m.ox, sc.ty + m.oy, sc.clip, col(color));
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_shaped(
        &mut self,
        shaped: &crate::core_text::ShapedLine,
        bx: f32,
        by: f32,
        size: f32,
        scale: f32,
        clip: [f32; 4],
        color: [f32; 4],
    ) {
        for g in &shaped.glyphs {
            let (dx, dy) = (bx + g.x * scale, by - g.y * scale);
            let Some(e) = self
                .atlas
                .rasterize_glyph(&g.font, g.glyph, g.is_color, scale, dx)
            else {
                continue;
            };
            let [qx, qy] = e.quad_origin_px(dx, dy, size);
            let bounds = [qx, qy, e.width as f32, e.height as f32];
            let uv = [
                e.x as f32,
                e.y as f32,
                (e.x + e.width) as f32,
                (e.y + e.height) as f32,
            ];
            let (kind, flags, color0) = if e.is_color {
                (4, 8 | 32, [1.0, 1.0, 1.0, color[3]])
            } else {
                (3, 0, color)
            };
            self.push_prim(
                Prim {
                    bounds,
                    rect: bounds,
                    clip,
                    color0,
                    uv,
                    kind,
                    flags,
                    ..Prim::default()
                },
                None,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_arc(
        &mut self,
        cx: f32,
        cy: f32,
        r: f32,
        start_deg: f32,
        sweep_deg: f32,
        w: f32,
        color: [f32; 4],
        sc: Scope,
    ) {
        let (px, py, pr, pw) = (
            sc.tx + cx * sc.scale,
            sc.ty + cy * sc.scale,
            r * sc.scale,
            w * sc.scale,
        );
        let pad = pr + pw * 0.5 + 2.0;
        self.push_prim(
            Prim {
                bounds: [px - pad, py - pad, pad * 2.0, pad * 2.0],
                rect: [px, py, pr, start_deg.to_radians()],
                clip: sc.clip,
                color0: color,
                p0: [0.0, pw, sc.scale, sweep_deg.to_radians()],
                kind: 8,
                ..Prim::default()
            },
            None,
        );
    }

    fn emit_icon(&mut self, id: IconId, rect: Rect, stroke: f32, color: [f32; 4], sc: Scope) {
        let gs = rect.w.min(rect.h) / 16.0;
        let ps = gs * sc.scale;
        if ps <= 0.01 {
            return;
        }
        let key = hash_key(&(
            3u8,
            id.as_str(),
            (ps * 16.0).round() as u32,
            (stroke * 16.0).round() as u32,
        ));
        let entry = if let Some(&m) = self.masks.get(&key)
            && m.generation == self.atlas.gray.generation
        {
            Some(m)
        } else {
            let spec = icon_spec(id);
            let s_ops = (!spec.stroke.is_empty())
                .then(|| parse_svg_path(spec.stroke).ok())
                .flatten()
                .unwrap_or_default();
            let f_ops = match spec.fill {
                IconFill::Path(d) => parse_svg_path(d).ok(),
                _ => None,
            };
            let circle = match spec.fill {
                IconFill::Circle(x, y, r) => Some((x, y, r)),
                _ => None,
            };
            let pad = (stroke * ps * 0.5).ceil() as i32 + 2;
            let dim = u32::try_from((16.0 * ps).ceil() as i32 + pad * 2)
                .ok()
                .unwrap_or(1)
                .max(1);
            render_cg_mask(
                dim,
                dim,
                -pad as f64,
                -pad as f64,
                f64::from(ps),
                f64::from(stroke),
                &s_ops,
                f_ops.as_deref(),
                circle,
            )
            .and_then(|b| self.store_mask(key, dim, dim, -pad as f32, -pad as f32, &b))
        };
        if let Some(m) = entry {
            let ox = sc.tx + (rect.x + (rect.w - 16.0 * gs) * 0.5) * sc.scale + m.ox;
            let oy = sc.ty + (rect.y + (rect.h - 16.0 * gs) * 0.5) * sc.scale + m.oy;
            self.emit_mask(m, ox, oy, sc.clip, color);
        }
    }

    fn emit_mask(&mut self, m: MaskEntry, x: f32, y: f32, clip: [f32; 4], color: [f32; 4]) {
        let bounds = [x, y, m.w as f32, m.h as f32];
        let uv = [
            m.x as f32,
            m.y as f32,
            (m.x + m.w) as f32,
            (m.y + m.h) as f32,
        ];
        self.push_prim(
            Prim {
                bounds,
                rect: bounds,
                clip,
                color0: color,
                uv,
                kind: 3,
                ..Prim::default()
            },
            None,
        );
    }
}

pub(super) fn expand(r: [f32; 4], pad: f32) -> [f32; 4] {
    [r[0] - pad, r[1] - pad, r[2] + 2.0 * pad, r[3] + 2.0 * pad]
}

fn font_weight(w: u16) -> FontWeight {
    if w >= 600 {
        FontWeight::Semibold
    } else if w >= 500 {
        FontWeight::Medium
    } else {
        FontWeight::Regular
    }
}

fn hash_key<T: Hash>(v: &T) -> u64 {
    let mut h = DefaultHasher::new();
    v.hash(&mut h);
    h.finish()
}
