/// Parses CSS hex, `rgb(...)`, `rgba(...)`, or `transparent` into sRGB `[r, g, b, a]`.
pub fn parse_css_color(input: &str) -> [f32; 4] {
    let s = input.trim();
    if s.eq_ignore_ascii_case("transparent") {
        return [0.0; 4];
    }
    if let Some(hex) = s.strip_prefix('#') {
        return parse_hex(hex).unwrap_or([0.0; 4]);
    }
    for prefix in ["rgba", "rgb"] {
        if let Some(rest) = s
            .get(..prefix.len())
            .filter(|p| p.eq_ignore_ascii_case(prefix))
            .and_then(|_| s.get(prefix.len()..))
            .and_then(|r| r.trim_start().strip_prefix('(')?.strip_suffix(')'))
        {
            return parse_rgb_func(rest).unwrap_or([0.0; 4]);
        }
    }
    [0.0; 4]
}

fn hex_nib(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn hex_byte(hi: u8, lo: u8) -> Option<f32> {
    Some((hex_nib(hi)? * 16 + hex_nib(lo)?) as f32 / 255.0)
}
fn hex_dup(c: u8) -> Option<f32> {
    Some((hex_nib(c)? * 17) as f32 / 255.0)
}

fn parse_hex(hex: &str) -> Option<[f32; 4]> {
    match hex.as_bytes() {
        [r, g, b] => Some([hex_dup(*r)?, hex_dup(*g)?, hex_dup(*b)?, 1.0]),
        [r, g, b, a] => Some([hex_dup(*r)?, hex_dup(*g)?, hex_dup(*b)?, hex_dup(*a)?]),
        [r1, r2, g1, g2, b1, b2] => Some([
            hex_byte(*r1, *r2)?,
            hex_byte(*g1, *g2)?,
            hex_byte(*b1, *b2)?,
            1.0,
        ]),
        [r1, r2, g1, g2, b1, b2, a1, a2] => Some([
            hex_byte(*r1, *r2)?,
            hex_byte(*g1, *g2)?,
            hex_byte(*b1, *b2)?,
            hex_byte(*a1, *a2)?,
        ]),
        _ => None,
    }
}

fn parse_unit(tok: &str, scale: f32) -> Option<f32> {
    let tok = tok.trim();
    let (num, div) = tok
        .strip_suffix('%')
        .map_or((tok, scale), |pct| (pct.trim(), 100.0));
    let v: f32 = num.parse().ok()?;
    v.is_finite().then(|| (v / div).clamp(0.0, 1.0))
}

fn parse_rgb_func(inner: &str) -> Option<[f32; 4]> {
    let (rgb_part, slash_alpha) = inner
        .split_once('/')
        .map_or((inner, None), |(r, a)| (r, Some(a)));
    let parts: Vec<&str> = if rgb_part.contains(',') {
        rgb_part.split(',').collect()
    } else {
        rgb_part.split_whitespace().collect()
    };
    let [r, g, b, rest @ ..] = parts.as_slice() else {
        return None;
    };
    let alpha = match (slash_alpha, rest) {
        (Some(a), []) => parse_unit(a, 1.0)?,
        (None, [a]) => parse_unit(a, 1.0)?,
        (None, []) => 1.0,
        _ => return None,
    };
    Some([
        parse_unit(r, 255.0)?,
        parse_unit(g, 255.0)?,
        parse_unit(b, 255.0)?,
        alpha,
    ])
}

#[cfg(test)]
mod tests {
    use super::parse_css_color;

    fn assert_rgba(actual: [f32; 4], expected: [f32; 4]) {
        for (a, e) in actual.into_iter().zip(expected) {
            assert!(
                (a - e).abs() < 1e-4,
                "got {actual:?}, expected {expected:?}"
            );
        }
    }

    #[test]
    fn parses_hex_rgb_rgba_and_fallbacks() {
        assert_rgba(
            parse_css_color("#0f8"),
            [0.0, 1.0, 0x88 as f32 / 255.0, 1.0],
        );
        assert_rgba(
            parse_css_color("#0f84"),
            [0.0, 1.0, 0x88 as f32 / 255.0, 0x44 as f32 / 255.0],
        );
        assert_rgba(
            parse_css_color("#151618"),
            [21.0 / 255.0, 22.0 / 255.0, 24.0 / 255.0, 1.0],
        );
        assert_rgba(
            parse_css_color("#15161880"),
            [21.0 / 255.0, 22.0 / 255.0, 24.0 / 255.0, 128.0 / 255.0],
        );
        assert_rgba(
            parse_css_color("rgb(255, 128, 0)"),
            [1.0, 128.0 / 255.0, 0.0, 1.0],
        );
        assert_rgba(
            parse_css_color("rgba(255, 255, 255, 0.08)"),
            [1.0, 1.0, 1.0, 0.08],
        );
        assert_rgba(
            parse_css_color("rgb(10 20 30 / 50%)"),
            [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 0.5],
        );
        assert_rgba(parse_css_color("transparent"), [0.0; 4]);
        assert_rgba(parse_css_color("not-a-color"), [0.0; 4]);
        assert_rgba(parse_css_color("#12345"), [0.0; 4]);
        assert_rgba(parse_css_color("rgba(1, 2)"), [0.0; 4]);
    }
}
