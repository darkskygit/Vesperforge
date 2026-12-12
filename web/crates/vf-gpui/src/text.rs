use std::collections::BTreeMap;

/// Type scale step derived from `text-base` (`line = 2 * ceil(size * 0.7)`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TypeStep {
    Xs,
    Sm,
    Base,
    Lg,
    Xl,
    Code,
    Ring0,
}

/// Pixel size and line height for a type scale step.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct TypeMetrics {
    pub size: f32,
    pub line_height: f32,
    pub mono: bool,
}

/// Computes font size and line height for `step` from `text_base`.
pub fn type_metrics(text_base: f32, step: TypeStep) -> TypeMetrics {
    let base = text_base.clamp(12.0, 16.0);
    let line = |sz: f32| 2.0 * (sz * 0.7).ceil();
    match step {
        TypeStep::Xs => {
            let sz = base - 2.0;
            TypeMetrics {
                size: sz,
                line_height: line(sz),
                mono: false,
            }
        }
        TypeStep::Sm => {
            let sz = base - 1.0;
            TypeMetrics {
                size: sz,
                line_height: line(sz),
                mono: false,
            }
        }
        TypeStep::Base => TypeMetrics {
            size: base,
            line_height: line(base),
            mono: false,
        },
        TypeStep::Lg => {
            let sz = base + 2.0;
            TypeMetrics {
                size: sz,
                line_height: line(sz),
                mono: false,
            }
        }
        TypeStep::Xl => {
            let sz = base + 5.0;
            TypeMetrics {
                size: sz,
                line_height: line(sz),
                mono: false,
            }
        }
        TypeStep::Code => {
            let sz = base - 1.0;
            TypeMetrics {
                size: sz,
                line_height: line(sz),
                mono: true,
            }
        }
        TypeStep::Ring0 => TypeMetrics {
            size: 12.0,
            line_height: 16.0,
            mono: false,
        },
    }
}

/// Trait implemented by host deterministic estimators and browser canvas text measurement caches.
pub trait TextMeasurer {
    fn measure_width(&self, text: &str, size_px: f32, mono: bool) -> f32;

    fn wrap_lines(&self, text: &str, max_width: f32, size_px: f32, mono: bool) -> Vec<String> {
        wrap_text_lines(self, text, max_width, size_px, mono)
    }
}

const MAX_CACHED_WIDTHS: usize = 2048;

/// Deterministic fallback text measurer used in host tests and before canvas cache warms.
#[derive(Clone, Debug, Default)]
pub struct CachedTextMeasurer {
    exact_widths: BTreeMap<(String, u16, bool), f32>,
}

impl CachedTextMeasurer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.exact_widths.len()
    }

    pub fn is_empty(&self) -> bool {
        self.exact_widths.is_empty()
    }

    pub fn insert_width(&mut self, text: impl Into<String>, size_px: f32, mono: bool, width: f32) {
        if width.is_finite() && width >= 0.0 {
            let key_size = size_px.round().clamp(1.0, 255.0) as u16;
            let key = (text.into(), key_size, mono);
            if !self.exact_widths.contains_key(&key)
                && self.exact_widths.len() >= MAX_CACHED_WIDTHS
                && let Some(first_key) = self.exact_widths.keys().next().cloned()
            {
                self.exact_widths.remove(&first_key);
            }
            self.exact_widths.insert(key, width);
        }
    }
}

impl TextMeasurer for CachedTextMeasurer {
    fn measure_width(&self, text: &str, size_px: f32, mono: bool) -> f32 {
        let key_size = size_px.round().clamp(1.0, 255.0) as u16;
        if let Some(w) = self.exact_widths.get(&(text.to_owned(), key_size, mono)) {
            return *w;
        }
        let mut total = 0.0_f32;
        for ch in text.chars() {
            let factor = if mono {
                0.60
            } else if ch.is_ascii() {
                match ch {
                    'i' | 'l' | '!' | '.' | ',' | ':' | ';' | '\'' | '|' => 0.30,
                    'm' | 'w' | 'M' | 'W' => 0.78,
                    ' ' => 0.28,
                    _ if ch.is_ascii_uppercase() => 0.64,
                    _ => 0.54,
                }
            } else {
                0.95
            };
            total += size_px * factor;
        }
        total
    }
}

/// Wraps `text` into lines fitting `max_width` using `measurer`.
pub fn wrap_text_lines<M: TextMeasurer + ?Sized>(
    measurer: &M,
    text: &str,
    max_width: f32,
    size_px: f32,
    mono: bool,
) -> Vec<String> {
    if text.is_empty() {
        return vec![String::new()];
    }
    let limit = max_width.max(size_px.max(12.0));
    let mut lines = Vec::new();
    for raw_line in text.split('\n') {
        if raw_line.is_empty() {
            lines.push(String::new());
            continue;
        }
        if measurer.measure_width(raw_line, size_px, mono) <= limit {
            lines.push(raw_line.to_owned());
            continue;
        }
        let mut current = String::new();
        for token in raw_line.split_inclusive(' ') {
            let candidate = if current.is_empty() {
                token.to_owned()
            } else {
                format!("{current}{token}")
            };
            if measurer.measure_width(&candidate, size_px, mono) <= limit {
                current = candidate;
                continue;
            }
            if !current.is_empty() {
                lines.push(current.trim_end().to_owned());
                current.clear();
            }
            if measurer.measure_width(token, size_px, mono) <= limit {
                current = token.to_owned();
                continue;
            }
            for ch in token.chars() {
                let mut next = current.clone();
                next.push(ch);
                if !current.is_empty() && measurer.measure_width(&next, size_px, mono) > limit {
                    lines.push(current);
                    current = ch.to_string();
                } else {
                    current = next;
                }
            }
        }
        if !current.is_empty() {
            lines.push(current.trim_end().to_owned());
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// Truncates a long file path or command in the middle while keeping both ends readable.
pub fn truncate_middle(text: &str, max_chars: usize) -> String {
    let total = text.chars().count();
    if total <= max_chars || max_chars < 5 {
        return text.to_owned();
    }
    let keep = max_chars - 3;
    let head = keep / 2;
    let tail = keep - head;
    let prefix: String = text.chars().take(head).collect();
    let suffix: String = text.chars().skip(total - tail).collect();
    format!("{prefix}...{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn type_scale_matches_design_formula() {
        let xs = type_metrics(13.0, TypeStep::Xs);
        assert_eq!((xs.size, xs.line_height), (11.0, 16.0));
        let base = type_metrics(13.0, TypeStep::Base);
        assert_eq!((base.size, base.line_height), (13.0, 20.0));
        let xl = type_metrics(13.0, TypeStep::Xl);
        assert_eq!((xl.size, xl.line_height), (18.0, 26.0));
        let ring0 = type_metrics(16.0, TypeStep::Ring0);
        assert_eq!((ring0.size, ring0.line_height), (12.0, 16.0));
    }

    #[test]
    fn wrap_and_middle_truncate_preserve_bounds() {
        let measurer = CachedTextMeasurer::new();
        let wrapped = wrap_text_lines(
            &measurer,
            "hello world this is a long line",
            70.0,
            13.0,
            false,
        );
        assert!(wrapped.len() >= 2);
        let truncated = truncate_middle("crates/vf-harness-proto/src/events.rs", 18);
        assert_eq!(truncated.chars().count(), 18);
        assert!(truncated.contains("..."));
    }

    #[test]
    fn text_width_cache_caps_at_2048_entries() {
        let mut measurer = CachedTextMeasurer::new();
        for i in 0..2500 {
            measurer.insert_width(format!("token-{i}"), 13.0, false, 42.0);
        }
        assert_eq!(measurer.len(), 2048);
    }
}
