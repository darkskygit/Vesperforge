use std::f32::consts::PI;

use vf_gpui::scene::IconId;

/// Flattened vector path command produced from SVG path data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PathOp {
    MoveTo(f32, f32),
    LineTo(f32, f32),
    QuadTo(f32, f32, f32, f32),
    CubicTo(f32, f32, f32, f32, f32, f32),
    Close,
}

/// Optional fill geometry carried by a built-in 16 px icon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IconFill {
    None,
    Path(&'static str),
    Circle(f32, f32, f32),
}

/// Stroke and fill definition of one built-in 16 px icon.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IconSpec {
    pub stroke: &'static str,
    pub fill: IconFill,
}

/// Returns the 16 px grid stroke and fill geometry for every `IconId`.
pub const fn icon_spec(id: IconId) -> IconSpec {
    const fn s(stroke: &'static str) -> IconSpec {
        IconSpec {
            stroke,
            fill: IconFill::None,
        }
    }
    match id {
        IconId::Sidebar => s(
            "M5 3h6a2.75 2.75 0 0 1 2.75 2.75v4.5a2.75 2.75 0 0 1-2.75 2.75h-6a2.75 2.75 0 0 1-2.75-2.75v-4.5a2.75 2.75 0 0 1 2.75-2.75zM6.25 3v10",
        ),
        IconId::Inspector => s(
            "M5 3h6a2.75 2.75 0 0 1 2.75 2.75v4.5a2.75 2.75 0 0 1-2.75 2.75h-6a2.75 2.75 0 0 1-2.75-2.75v-4.5a2.75 2.75 0 0 1 2.75-2.75zM9.75 3v10",
        ),
        IconId::Plus => s("M8 3.5v9M3.5 8h9"),
        IconId::Compose => s(
            "M13 8.75v2.5A1.75 1.75 0 0 1 11.25 13h-6.5A1.75 1.75 0 0 1 3 11.25v-6.5A1.75 1.75 0 0 1 4.75 3h2.5M10.9 2.6l2.5 2.5-4.9 4.9-2.8.3.3-2.8z",
        ),
        IconId::ChevDown => s("M4.5 6.25 8 9.75l3.5-3.5"),
        IconId::ChevRight => s("M6.25 4.5 9.75 8l-3.5 3.5"),
        IconId::ChevLeft => s("M9.75 4.5 6.25 8l3.5 3.5"),
        IconId::Branch => s(
            "M3.25 3.75a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM3.25 12.25a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM9.75 5.25a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.75 5.25v5.5M11.25 6.75c0 2.75-6.5 1.25-6.5 4",
        ),
        IconId::Fork => s(
            "M3 3.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM10 3.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM6.5 12.5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.5 5v1c0 2 3.5 1.75 3.5 3.75V11M11.5 5v1c0 2-3.5 1.75-3.5 3.75",
        ),
        IconId::Check => s("M3.5 8.5l3 3 6-7"),
        IconId::CheckCircle => {
            s("M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM5.5 8.25l1.75 1.75L10.6 6.2")
        }
        IconId::X => s("M4.25 4.25l7.5 7.5M11.75 4.25l-7.5 7.5"),
        IconId::Shield => {
            s("M8 2.25l4.75 1.75v3.75c0 2.9-2 4.9-4.75 6-2.75-1.1-4.75-3.1-4.75-6V4z")
        }
        IconId::ShieldCheck => s(
            "M8 2.25l4.75 1.75v3.75c0 2.9-2 4.9-4.75 6-2.75-1.1-4.75-3.1-4.75-6V4zM5.9 8l1.5 1.5 2.8-3",
        ),
        IconId::Lifebuoy => s(
            "M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM5.75 8a2.25 2.25 0 1 0 4.5 0a2.25 2.25 0 1 0-4.5 0zM4 4l2.4 2.4M12 4 9.6 6.4M4 12l2.4-2.4M12 12 9.6 9.6",
        ),
        IconId::Plugins => s(
            "M3.75 2.5h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM3.75 9h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM10.25 9h2a1.25 1.25 0 0 1 1.25 1.25v2a1.25 1.25 0 0 1-1.25 1.25h-2a1.25 1.25 0 0 1-1.25-1.25v-2a1.25 1.25 0 0 1 1.25-1.25zM11.25 2.1l2.65 2.65-2.65 2.65L8.6 4.75z",
        ),
        IconId::ArrowDown => s("M8 3.25v9.5M4 8.75l4 4 4-4"),
        IconId::Stop => IconSpec {
            stroke: "",
            fill: IconFill::Path(
                "M6.25 4.5h3.5a1.75 1.75 0 0 1 1.75 1.75v3.5a1.75 1.75 0 0 1-1.75 1.75h-3.5a1.75 1.75 0 0 1-1.75-1.75v-3.5a1.75 1.75 0 0 1 1.75-1.75z",
            ),
        },
        IconId::Terminal => s(
            "M4.5 3h7a2.5 2.5 0 0 1 2.5 2.5v5a2.5 2.5 0 0 1-2.5 2.5h-7a2.5 2.5 0 0 1-2.5-2.5v-5a2.5 2.5 0 0 1 2.5-2.5zM5 6.5 7 8l-2 1.5M8.75 10h2.25",
        ),
        IconId::File => s(
            "M4 3.75A1.25 1.25 0 0 1 5.25 2.5H9l3 3v6.75a1.25 1.25 0 0 1-1.25 1.25h-5.5A1.25 1.25 0 0 1 4 12.25zM9 2.5v3h3",
        ),
        IconId::FilePlus => s(
            "M4 3.75A1.25 1.25 0 0 1 5.25 2.5H9l3 3v6.75a1.25 1.25 0 0 1-1.25 1.25h-5.5A1.25 1.25 0 0 1 4 12.25zM9 2.5v3h3M8 7.75v3.5M6.25 9.5h3.5",
        ),
        IconId::Pencil => s("M10.6 2.9l2.5 2.5-7.1 7.1-3 .5.5-3zM9.2 4.3l2.5 2.5"),
        IconId::Eye => s(
            "M1.75 8S4.1 3.75 8 3.75 14.25 8 14.25 8 11.9 12.25 8 12.25 1.75 8 1.75 8zM6.1 8a1.9 1.9 0 1 0 3.8 0a1.9 1.9 0 1 0-3.8 0z",
        ),
        IconId::Undo => s("M5.5 3.25 2.75 6l2.75 2.75M2.75 6h6.5a3.5 3.5 0 0 1 0 7h-3"),
        IconId::Copy => s(
            "M7.5 5.5h4a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2zM3 10.25v-6A1.25 1.25 0 0 1 4.25 3h6",
        ),
        IconId::More => IconSpec {
            stroke: "",
            fill: IconFill::Path(
                "M2.4 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0zM6.9 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0zM11.4 8a1.1 1.1 0 1 0 2.2 0a1.1 1.1 0 1 0-2.2 0z",
            ),
        },
        IconId::Spark => s(
            "M7.25 2.5l1.3 3.45L12 7.25 8.55 8.55 7.25 12 5.95 8.55 2.5 7.25l3.45-1.3zM12.25 10.5v3M10.75 12h3",
        ),
        IconId::Chip => s(
            "M6 4h4a2 2 0 0 1 2 2v4a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2v-4a2 2 0 0 1 2-2zM6.25 1.75V4M9.75 1.75V4M6.25 12v2.25M9.75 12v2.25M1.75 6.25H4M1.75 9.75H4M12 6.25h2.25M12 9.75h2.25",
        ),
        IconId::Logout => s(
            "M6.5 13H4.25A1.25 1.25 0 0 1 3 11.75v-7.5A1.25 1.25 0 0 1 4.25 3H6.5M10 5l3 3-3 3M13 8H6.5",
        ),
        IconId::Warning => IconSpec {
            stroke: "M8 2.6 14 13H2zM8 6.5v3.25",
            fill: IconFill::Circle(8.0, 11.25, 0.6),
        },
        IconId::Clock => {
            s("M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM8 4.75V8l2.1 1.5")
        }
        IconId::Sliders => s(
            "M2.5 5h4M9.5 5h4M2.5 11h2M7.5 11h6M6.5 5a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0zM4.5 11a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0z",
        ),
        IconId::Image => s(
            "M4.75 3h6.5a2.25 2.25 0 0 1 2.25 2.25v5.5a2.25 2.25 0 0 1-2.25 2.25h-6.5a2.25 2.25 0 0 1-2.25-2.25v-5.5a2.25 2.25 0 0 1 2.25-2.25zM5 6.5a1 1 0 1 0 2 0a1 1 0 1 0-2 0zM3 11.5l3.25-3 2.5 2 2-1.5 2.5 2.25",
        ),
        IconId::User => s(
            "M5.5 5.5a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0zM3 13.25c.6-2.4 2.6-3.6 5-3.6s4.4 1.2 5 3.6",
        ),
        IconId::Globe => s(
            "M2.25 8a5.75 5.75 0 1 0 11.5 0a5.75 5.75 0 1 0-11.5 0zM2.25 8h11.5M8 2.25c2 2 2 9.5 0 11.5M8 2.25c-2 2-2 9.5 0 11.5",
        ),
        IconId::Box => {
            s("M8 2.25l5.25 2.9v5.7L8 13.75l-5.25-2.9v-5.7zM2.75 5.15 8 8l5.25-2.85M8 8v5.75")
        }
        IconId::Pause => s("M5.75 4v8M10.25 4v8"),
        IconId::Diff => s("M8 3v6M5 6h6M5 13h6"),
        IconId::Retry => s("M13 8a5 5 0 1 1-1.5-3.5M13 3v2.5h-2.5"),
        IconId::Team => s(
            "M3.75 5.25a2.25 2.25 0 1 0 4.5 0a2.25 2.25 0 1 0-4.5 0zM1.75 12.75c.5-2.15 2-3.5 4.25-3.5s3.75 1.35 4.25 3.5M10.5 3.25a2 2 0 0 1 0 4M11.25 9.5c1.55.35 2.6 1.5 3 3.25",
        ),
        IconId::Chat => s(
            "M3 4.5A1.5 1.5 0 0 1 4.5 3h7A1.5 1.5 0 0 1 13 4.5v5a1.5 1.5 0 0 1-1.5 1.5H7l-3 2.5V11h-.5A1.5 1.5 0 0 1 3 9.5z",
        ),
        IconId::Star => {
            s("M8 2.5l1.7 3.4 3.8.6-2.7 2.7.6 3.8L8 11.2 4.6 13l.6-3.8L2.5 6.5l3.8-.6z")
        }
        IconId::Agent => s(
            "M3.5 6A1.5 1.5 0 0 1 5 4.5h6A1.5 1.5 0 0 1 12.5 6v5.5A1.5 1.5 0 0 1 11 13H5a1.5 1.5 0 0 1-1.5-1.5zM8 4.5V2.5M6.25 8.5v1M9.75 8.5v1",
        ),
        IconId::External => s("M5.5 10.5l5-5M6.5 5.5h4v4"),
        IconId::Reply => s("M7 4.5L3.5 8 7 11.5M4 8h5a3.5 3.5 0 0 1 3.5 3.5v1"),
        IconId::Maximize => s("M9.5 2.5h4v4M6.5 13.5h-4v-4M13.5 2.5L9 7M2.5 13.5L7 9"),
        IconId::Steps => IconSpec {
            stroke: "M4 3.2V12.8M8 3.6h5.5M8 8h5.5M8 12.4h5.5",
            fill: IconFill::Path(
                "M2.7 3.6a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0zM2.7 8a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0zM2.7 12.4a1.3 1.3 0 1 0 2.6 0a1.3 1.3 0 1 0-2.6 0z",
            ),
        },
        IconId::Unload => s("M8 3.5l4.25 5H3.75zM3.5 11.75h9"),
        IconId::Handoff => s("M3 8h7.5M7.5 4.75L10.75 8 7.5 11.25M13 3.5v9"),
        IconId::ArrowUp => s("M8 12.75v-9.5M4 7.25l4-4 4 4"),
        IconId::At => s(
            "M10.25 8a2.25 2.25 0 1 1-4.5 0a2.25 2.25 0 1 1 4.5 0zM10.25 8v1.25a1.5 1.5 0 0 0 3 0V8a5.25 5.25 0 1 0-2.1 4.2",
        ),
        IconId::Folder => s(
            "M2.5 4.5A1.25 1.25 0 0 1 3.75 3.25h2.6l1.4 1.5h4.5A1.25 1.25 0 0 1 13.5 6v5.75A1.25 1.25 0 0 1 12.25 13h-8.5A1.25 1.25 0 0 1 2.5 11.75z",
        ),
        IconId::Checklist => s(
            "M2.75 4.75l1.25 1.25 2.25-2.25M8.5 5h4.75M2.75 10.75l1.25 1.25 2.25-2.25M8.5 11h4.75",
        ),
        IconId::Lock => s(
            "M4.5 6.75h7A1.5 1.5 0 0 1 13 8.25v4A1.5 1.5 0 0 1 11.5 13.75h-7A1.5 1.5 0 0 1 3 12.25v-4A1.5 1.5 0 0 1 4.5 6.75zM5.5 6.75V4.5a2.5 2.5 0 0 1 5 0v2.25M8 9.75v1",
        ),
        IconId::Sun => s(
            "M5.25 8a2.75 2.75 0 1 0 5.5 0a2.75 2.75 0 1 0-5.5 0zM8 1.75V3M8 13v1.25M1.75 8H3M13 8h1.25M3.6 3.6l.9.9m7 7 .9.9m0-8.8-.9.9m-7 7-.9.9",
        ),
        IconId::Power => s("M8 2v5.5M4.25 4.5a5.25 5.25 0 1 0 7.5 0"),
    }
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
    use vf_gpui::scene::IconId;

    use super::{IconFill, PathOp, icon_spec, parse_svg_path};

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
