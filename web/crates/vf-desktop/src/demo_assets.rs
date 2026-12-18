use vf_web::demo::all_demo_images;

/// Synthetic demo image pixel buffer in `BGRA8Unorm` layout.
pub struct DemoImageData {
    pub width: u32,
    pub height: u32,
    pub bgra: Vec<u8>,
}

/// Interactive click substate captured after the base demo scene renders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClickSubstate {
    pub scene: &'static str,
    pub action: &'static str,
    pub payload: &'static str,
    pub suffix: &'static str,
}

/// Four click substates captured alongside the 301 static demo scenes.
pub const CLICK_SUBSTATES: &[ClickSubstate] = &[
    ClickSubstate {
        scene: "plugin-view-split",
        action: "view:edit",
        payload: "s0/1",
        suffix: "number-focus",
    },
    ClickSubstate {
        scene: "plugin-view-split",
        action: "view:edit",
        payload: "s0/3",
        suffix: "input-focus",
    },
    ClickSubstate {
        scene: "plugin-view-offline",
        action: "view:menu",
        payload: "s0/0",
        suffix: "choice-open",
    },
    ClickSubstate {
        scene: "plugin-view-studio-recipes-offline",
        action: "global:tab",
        payload: "image-studio/gallery",
        suffix: "gallery-open",
    },
];

const STARTS: [[f32; 3]; 5] = [
    [36.0, 99.0, 235.0],
    [15.0, 118.0, 110.0],
    [180.0, 83.0, 9.0],
    [124.0, 58.0, 237.0],
    [190.0, 18.0, 60.0],
];
const END: [f32; 3] = [227.0, 179.0, 65.0];

/// Looks up `(declaration_index, width, height)` for a demo image hash.
pub fn demo_image_info(hash: &str) -> Option<(usize, u32, u32)> {
    all_demo_images()
        .enumerate()
        .find_map(|(i, (h, [w, hgt]))| (h == hash).then_some((i, w, hgt)))
}

/// Synthesizes one demo fixture image matching `capture_visual_fixtures.mjs`.
pub fn generate_demo_image(index: usize, width: u32, height: u32) -> DemoImageData {
    let st = STARTS
        .get(index % STARTS.len())
        .copied()
        .unwrap_or(STARTS[0]);
    let (wf, hf) = (width as f32, height as f32);
    let inv = 1.0 / (wf * wf + hf * hf).max(1.0);
    let (bx0, bx1, by0, by1) = (wf * 0.08, wf * 0.38, hf * 0.10, hf * 0.30);
    let mut bgra = Vec::with_capacity(
        (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4),
    );
    for y in 0..height {
        let (py, in_y) = (
            y as f32 + 0.5,
            (y as f32 + 0.5) >= by0 && (y as f32 + 0.5) < by1,
        );
        for x in 0..width {
            let px = x as f32 + 0.5;
            let t = ((px * wf + py * hf) * inv).clamp(0.0, 1.0);
            let (mut r, mut g, mut b) = (
                st[0] + (END[0] - st[0]) * t,
                st[1] + (END[1] - st[1]) * t,
                st[2] + (END[2] - st[2]) * t,
            );
            if in_y && px >= bx0 && px < bx1 {
                (r, g, b) = (r * 0.15 + 216.75, g * 0.15 + 216.75, b * 0.15 + 216.75);
            }
            bgra.extend_from_slice(&[b.round() as u8, g.round() as u8, r.round() as u8, 255]);
        }
    }
    DemoImageData {
        width,
        height,
        bgra,
    }
}

#[cfg(test)]
mod tests {
    use vf_web::demo::all_demo_images;

    use super::{CLICK_SUBSTATES, demo_image_info, generate_demo_image};

    #[test]
    fn synthesizes_all_31_demo_images_and_substate_table() {
        let entries: Vec<_> = all_demo_images().collect();
        assert_eq!(entries.len(), 31);
        assert_eq!(CLICK_SUBSTATES.len(), 4);
        for (idx, (hash, [w, h])) in entries.into_iter().enumerate() {
            assert_eq!(demo_image_info(hash), Some((idx, w, h)));
            let img = generate_demo_image(idx, w.min(32), h.min(32));
            assert_eq!(img.bgra.len(), (img.width * img.height * 4) as usize);
            assert!(img.bgra.iter().any(|&b| b > 0));
        }
    }
}
