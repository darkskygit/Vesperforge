use std::cell::Cell;

use vf_gpui::scene::FontWeight;
use vf_gpui::text::{CachedTextMeasurer, TextMeasurer};

#[cfg(target_arch = "wasm32")]
mod wasm_bridge {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, VecDeque};
    use std::rc::Rc;
    use wasm_bindgen::prelude::*;

    type Face = (u32, bool, u16);
    const MAX_WIDTHS: usize = 8192;

    #[derive(Default)]
    struct Widths {
        faces: BTreeMap<Face, BTreeMap<Rc<str>, f32>>,
        order: VecDeque<(Face, Rc<str>)>,
    }

    thread_local! {
        static WIDTHS: RefCell<Widths> = RefCell::new(Widths::default());
    }

    pub fn clear() {
        WIDTHS.with(|widths| *widths.borrow_mut() = Widths::default());
    }

    #[wasm_bindgen]
    extern "C" {
        #[wasm_bindgen(js_namespace = globalThis, js_name = __vfMeasureText, catch)]
        fn js_measure_text(
            text: &str,
            size_px: f32,
            mono: bool,
            weight: u16,
        ) -> Result<f32, JsValue>;
    }

    pub fn measure(text: &str, size_px: f32, mono: bool, weight: u16) -> Option<f32> {
        let face = (size_px.to_bits(), mono, weight);
        if let Some(width) =
            WIDTHS.with(|widths| widths.borrow().faces.get(&face)?.get(text).copied())
        {
            return Some(width);
        }
        let width = js_measure_text(text, size_px, mono, weight).ok()?;
        if !width.is_finite() || width < 0.0 {
            return None;
        }
        WIDTHS.with(|widths| {
            let mut widths = widths.borrow_mut();
            if widths.order.len() >= MAX_WIDTHS
                && let Some((face, key)) = widths.order.pop_front()
                && let Some(entries) = widths.faces.get_mut(&face)
            {
                entries.remove(&key);
                if entries.is_empty() {
                    widths.faces.remove(&face);
                }
            }
            let key: Rc<str> = Rc::from(text);
            widths
                .faces
                .entry(face)
                .or_default()
                .insert(Rc::clone(&key), width);
            widths.order.push_back((face, key));
        });
        Some(width)
    }
}

thread_local! {
    static FONT_REVISION: Cell<u64> = const { Cell::new(0) };
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn invalidate() {
    wasm_bridge::clear();
    FONT_REVISION.with(|revision| revision.set(revision.get().wrapping_add(1)));
}

/// Live text measurer wrapping `CachedTextMeasurer`.
///
/// On `wasm32`, uses the bounded browser width cache and calls `__vfMeasureText` synchronously
/// on a miss so kerning and wrapping match Canvas2D on the first frame. On native targets (or when the JS hook is absent in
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
        FONT_REVISION
            .with(Cell::get)
            .wrapping_add(self.fallback.measurement_revision())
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
