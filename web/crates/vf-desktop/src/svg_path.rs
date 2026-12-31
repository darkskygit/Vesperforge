use std::f32::consts::PI;

/// Flattened vector path command produced from SVG path data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathOp {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CubicTo(f32, f32, f32, f32, f32, f32),
    Close,
}

struct Cursor<'a> {
    b: &'a [u8],
    i: usize,
}
impl<'a> Cursor<'a> {
    fn skip(&mut self) {
        while self
            .b
            .get(self.i)
            .is_some_and(|&c| c.is_ascii_whitespace() || c == b',')
        {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.skip();
        self.b.get(self.i).copied()
    }
    fn flag(&mut self) -> Result<bool, String> {
        self.skip();
        match self.b.get(self.i).copied() {
            Some(b'0') => {
                self.i += 1;
                Ok(false)
            }
            Some(b'1') => {
                self.i += 1;
                Ok(true)
            }
            _ => Err("expected arc flag".into()),
        }
    }
    fn num(&mut self) -> Result<f32, String> {
        self.skip();
        let st = self.i;
        if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
            self.i += 1;
        }
        let mut dot = false;
        while let Some(&c) = self.b.get(self.i) {
            if c.is_ascii_digit() {
                self.i += 1;
            } else if c == b'.' && !dot {
                dot = true;
                self.i += 1;
            } else {
                break;
            }
        }
        if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            while self.b.get(self.i).is_some_and(u8::is_ascii_digit) {
                self.i += 1;
            }
        }
        let s = std::str::from_utf8(self.b.get(st..self.i).unwrap_or(&[]))
            .map_err(|e| e.to_string())?;
        let v: f32 = s.parse().map_err(|_| format!("invalid svg number '{s}'"))?;
        v.is_finite()
            .then_some(v)
            .ok_or_else(|| "non-finite svg number".into())
    }
}

/// Parses SVG path `d` commands into absolute path operations, converting arcs to cubics.
pub fn parse_svg_path(d: &str) -> Result<Vec<PathOp>, String> {
    let (mut cur, mut ops) = (
        Cursor {
            b: d.as_bytes(),
            i: 0,
        },
        Vec::new(),
    );
    let (mut cx, mut cy, mut sx, mut sy) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (mut lc, mut lq, mut cmd) = (None::<(f32, f32)>, None::<(f32, f32)>, 0u8);
    while let Some(b) = cur.peek() {
        if b.is_ascii_alphabetic() {
            cmd = b;
            cur.i += 1;
        } else if cmd == 0 {
            return Err("svg path missing command".into());
        }
        let rel = cmd.is_ascii_lowercase();
        let (ox, oy) = if rel { (cx, cy) } else { (0.0, 0.0) };
        match cmd.to_ascii_uppercase() {
            b'M' => {
                (cx, cy) = (ox + cur.num()?, oy + cur.num()?);
                (sx, sy, lc, lq) = (cx, cy, None, None);
                ops.push(PathOp::MoveTo(cx, cy));
                cmd = if rel { b'l' } else { b'L' };
            }
            b'L' => {
                (cx, cy) = (ox + cur.num()?, oy + cur.num()?);
                (lc, lq) = (None, None);
                ops.push(PathOp::LineTo(cx, cy));
            }
            b'H' => {
                cx = ox + cur.num()?;
                (lc, lq) = (None, None);
                ops.push(PathOp::LineTo(cx, cy));
            }
            b'V' => {
                cy = oy + cur.num()?;
                (lc, lq) = (None, None);
                ops.push(PathOp::LineTo(cx, cy));
            }
            b'C' => {
                let (x1, y1, x2, y2, x, y) = (
                    ox + cur.num()?,
                    oy + cur.num()?,
                    ox + cur.num()?,
                    oy + cur.num()?,
                    ox + cur.num()?,
                    oy + cur.num()?,
                );
                (cx, cy, lc, lq) = (x, y, Some((x2, y2)), None);
                ops.push(PathOp::CubicTo(x1, y1, x2, y2, x, y));
            }
            b'S' => {
                let (x1, y1) = lc.map_or((cx, cy), |(px, py)| (2.0 * cx - px, 2.0 * cy - py));
                let (x2, y2, x, y) = (
                    ox + cur.num()?,
                    oy + cur.num()?,
                    ox + cur.num()?,
                    oy + cur.num()?,
                );
                (cx, cy, lc, lq) = (x, y, Some((x2, y2)), None);
                ops.push(PathOp::CubicTo(x1, y1, x2, y2, x, y));
            }
            b'Q' => {
                let (qx, qy, x, y) = (
                    ox + cur.num()?,
                    oy + cur.num()?,
                    ox + cur.num()?,
                    oy + cur.num()?,
                );
                (cx, cy, lc, lq) = (x, y, None, Some((qx, qy)));
                ops.push(PathOp::QuadTo(qx, qy, x, y));
            }
            b'T' => {
                let (qx, qy) = lq.map_or((cx, cy), |(px, py)| (2.0 * cx - px, 2.0 * cy - py));
                let (x, y) = (ox + cur.num()?, oy + cur.num()?);
                (cx, cy, lc, lq) = (x, y, None, Some((qx, qy)));
                ops.push(PathOp::QuadTo(qx, qy, x, y));
            }
            b'A' => {
                let (rx, ry, rot, lg, sw, x, y) = (
                    cur.num()?.abs(),
                    cur.num()?.abs(),
                    cur.num()?,
                    cur.flag()?,
                    cur.flag()?,
                    ox + cur.num()?,
                    oy + cur.num()?,
                );
                arc_to_cubics(&mut ops, cx, cy, rx, ry, rot, lg, sw, x, y);
                (cx, cy, lc, lq) = (x, y, None, None);
            }
            b'Z' => {
                (cx, cy, lc, lq) = (sx, sy, None, None);
                ops.push(PathOp::Close);
            }
            _ => return Err(format!("unsupported svg command '{}'", cmd as char)),
        }
    }
    Ok(ops)
}

#[allow(clippy::too_many_arguments)]
fn arc_to_cubics(
    ops: &mut Vec<PathOp>,
    x1: f32,
    y1: f32,
    mut rx: f32,
    mut ry: f32,
    phi_deg: f32,
    large: bool,
    sweep: bool,
    x2: f32,
    y2: f32,
) {
    if (x1 - x2).abs() < 1e-6 && (y1 - y2).abs() < 1e-6 {
        return;
    }
    if rx < 1e-6 || ry < 1e-6 {
        ops.push(PathOp::LineTo(x2, y2));
        return;
    }
    let ((cp, sp), (dx, dy)) = (
        (phi_deg.to_radians().cos(), phi_deg.to_radians().sin()),
        ((x1 - x2) * 0.5, (y1 - y2) * 0.5),
    );
    let (x1p, y1p) = (cp * dx + sp * dy, -sp * dx + cp * dy);
    let lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lam > 1.0 {
        let s = lam.sqrt();
        rx *= s;
        ry *= s;
    }
    let sq = ((rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p)
        / (rx * rx * y1p * y1p + ry * ry * x1p * x1p).max(1e-12))
    .max(0.0)
    .sqrt();
    let sign = if large == sweep { -1.0 } else { 1.0 };
    let (cxp, cyp) = (sign * sq * (rx * y1p / ry), sign * sq * (-ry * x1p / rx));
    let (cx, cy) = (
        cp * cxp - sp * cyp + (x1 + x2) * 0.5,
        sp * cxp + cp * cyp + (y1 + y2) * 0.5,
    );
    let ang = |ux: f32, uy: f32, vx: f32, vy: f32| (ux * vy - uy * vx).atan2(ux * vx + uy * vy);
    let (ux, uy) = ((x1p - cxp) / rx, (y1p - cyp) / ry);
    let (t1, mut dt) = (
        ang(1.0, 0.0, ux, uy),
        ang(ux, uy, (-x1p - cxp) / rx, (-y1p - cyp) / ry),
    );
    if !sweep && dt > 0.0 {
        dt -= 2.0 * PI;
    } else if sweep && dt < 0.0 {
        dt += 2.0 * PI;
    }
    let segs = (dt.abs() / (PI * 0.5)).ceil().max(1.0) as usize;
    let (step, k) = (
        dt / segs as f32,
        (4.0 / 3.0) * (dt / segs as f32 * 0.25).tan(),
    );
    let pt = |a: f32, ox: f32, oy: f32| {
        let (ex, ey) = (rx * (a.cos() + ox), ry * (a.sin() + oy));
        (cx + cp * ex - sp * ey, cy + sp * ex + cp * ey)
    };
    for i in 0..segs {
        let (a0, a1) = (t1 + step * i as f32, t1 + step * (i + 1) as f32);
        let ((c1x, c1y), (c2x, c2y)) = (
            pt(a0, -k * a0.sin(), k * a0.cos()),
            pt(a1, k * a1.sin(), -k * a1.cos()),
        );
        let (ex, ey) = if i + 1 == segs {
            (x2, y2)
        } else {
            pt(a1, 0.0, 0.0)
        };
        ops.push(PathOp::CubicTo(c1x, c1y, c2x, c2y, ex, ey));
    }
}

#[cfg(test)]
mod tests {
    use super::{PathOp, parse_svg_path};
    use vf_gpui::scene::{IconFill, IconId, icon_spec};

    #[test]
    fn all_56_icons_parse_into_non_empty_geometry() {
        assert_eq!(IconId::ALL.len(), 56);
        for &id in IconId::ALL {
            let spec = icon_spec(id);
            let mut segments = 0usize;
            if !spec.stroke.is_empty() {
                let ops = parse_svg_path(spec.stroke).expect("valid icon stroke path");
                assert!(!ops.is_empty(), "empty stroke ops for {id:?}");
                segments += ops.len();
            }
            match spec.fill {
                IconFill::None => {}
                IconFill::Path(d) => {
                    let ops = parse_svg_path(d).expect("valid icon fill path");
                    assert!(!ops.is_empty(), "empty fill ops for {id:?}");
                    segments += ops.len();
                }
                IconFill::Circle(_, _, r) => {
                    assert!(r > 0.0);
                    segments += 1;
                }
            }
            assert!(segments > 0, "no geometry for {id:?}");
        }
        assert_eq!(
            icon_spec(IconId::Warning).fill,
            IconFill::Circle(8.0, 11.25, 0.6)
        );
        assert!(icon_spec(IconId::Stop).stroke.is_empty());
        assert!(icon_spec(IconId::More).stroke.is_empty());
        assert!(!icon_spec(IconId::Steps).stroke.is_empty());
        assert!(matches!(icon_spec(IconId::Steps).fill, IconFill::Path(_)));
    }

    #[test]
    fn parses_arcs_smooth_curves_and_compact_numbers() {
        let ops = parse_svg_path("M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0z")
            .expect("arc path");
        assert!(ops.iter().any(|op| matches!(op, PathOp::CubicTo(..))));
        assert!(matches!(ops.last(), Some(PathOp::Close)));
        let eye = parse_svg_path("M1.75 8S4.1 3.75 8 3.75 14.25 8 14.25 8z").expect("smooth cubic");
        assert!(
            eye.iter()
                .filter(|op| matches!(op, PathOp::CubicTo(..)))
                .count()
                >= 2
        );
        let quad = parse_svg_path("M0 0Q5 10 10 0T20 0").expect("quad chain");
        assert_eq!(
            quad.iter()
                .filter(|op| matches!(op, PathOp::QuadTo(..)))
                .count(),
            2
        );
    }
}
