use vf_gpui::scene::FontWeight;
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer};

#[cfg(target_arch = "wasm32")]
mod wasm_bridge {
    use wasm_bindgen::prelude::*;

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = globalThis, js_name = __vfMeasureText, catch)]
        fn js_measure_text(text: &str, size_px: f32, mono: bool, weight: u16) -> Result<f32, JsValue>;
    }

    pub fn measure(text: &str, size_px: f32, mono: bool, weight: u16) -> Option<f32> {
        let w = js_measure_text(text, size_px, mono, weight).ok()?;
        if w.is_finite() && w >= 0.0 {
            Some(w)
        } else {
            None
        }
    }
}

/// Live text measurer wrapping `CachedTextMeasurer`.
///
/// On `wasm32`, queries `globalThis.__vfMeasureText` synchronously (backed by a JS `Map` cache +
/// real Canvas2D `ctx.measureText(text).width`) so multi-word kerning and line wrapping match the
/// browser to `0.00px` on the first frame. On native targets (or when the JS hook is absent in
/// headless unit tests), delegates directly to `CachedTextMeasurer`.
pub struct LiveMeasurer<'a> {
    fallback: &'a CachedTextMeasurer,
}

impl<'a> LiveMeasurer<'a> {
    pub fn new(fallback: &'a CachedTextMeasurer) -> Self {
        Self { fallback }
    }
}

impl TextMeasurer for LiveMeasurer<'_> {
    fn measurement_revision(&self) -> u64 {
        self.fallback.measurement_revision()
    }

    fn measure_weighted(&self, text: &str, size_px: f32, mono: bool, weight: FontWeight) -> f32 {
        #[cfg(target_arch = "wasm32")]
        {
            if let Some(w) = wasm_bridge::measure(text, size_px, mono, weight as u16) {
                return w;
            }
        }
        self.fallback.measure_weighted(text, size_px, mono, weight)
    }
}
