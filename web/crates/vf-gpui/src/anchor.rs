use serde::{Deserialize, Serialize};

use crate::layout::Rect;

/// Validates that a sandboxed `Surface` entrypoint stays inside controlled plugin static assets.
pub fn is_safe_surface_entrypoint(entrypoint: &str) -> bool {
    if entrypoint.is_empty() || entrypoint.len() > 512 {
        return false;
    }
    if entrypoint.chars().any(char::is_control) {
        return false;
    }
    if entrypoint.starts_with("/v1/")
        || entrypoint.starts_with("/blob")
        || entrypoint.starts_with("/recovery")
        || entrypoint.contains(':')
        || entrypoint.contains("//")
        || entrypoint.contains("..")
        || entrypoint.contains('\\')
    {
        return false;
    }
    let Some(rest) = entrypoint.strip_prefix("/plugins/") else {
        return false;
    };
    let Some((plugin_seg, tail)) = rest.split_once("/surfaces/") else {
        return false;
    };
    !plugin_seg.is_empty() && !plugin_seg.contains('/') && !tail.is_empty()
}

/// Identifies which native DOM overlay element a GPUI layout slot anchors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DomAnchorKind {
    /// The resident composer `<textarea>`. The host never disables or removes it, so an input
    /// method composition survives every layout change.
    ComposerTextarea,
    /// The short lived `<input>` for the command palette and inline filters. It has its own undo
    /// stack, and focus returns to the composer when its anchor goes away. `text` is the value
    /// the host writes while no composition runs.
    EphemeralInput {
        purpose: String,
        placeholder: String,
        text: String,
    },
    SurfaceIframe {
        surface_id: String,
        entrypoint: String,
    },
}

/// Frame-synchronized geometry handle passed to the host browser shell.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DomAnchor {
    pub id: String,
    pub kind: DomAnchorKind,
    pub rect: Rect,
    pub visible: bool,
    pub z_order: u16,
    #[serde(default)]
    pub inert: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder_reason: Option<String>,
    /// Vertical compositor offset in CSS pixels. The host keeps `rect` as the element's layout
    /// box and moves it only with `translate3d(0, offset_y, 0)`, which never reflows the page or
    /// disturbs an input method candidate window.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub offset_y: f32,
}

fn is_zero(value: &f32) -> bool {
    *value == 0.0
}

impl DomAnchor {
    /// Builds a visible Composer `<textarea>` anchor at `rect`.
    pub fn composer(id: impl Into<String>, rect: Rect, visible: bool) -> Self {
        Self {
            id: id.into(),
            kind: DomAnchorKind::ComposerTextarea,
            rect,
            visible,
            z_order: 10,
            inert: false,
            placeholder_reason: None,
            offset_y: 0.0,
        }
    }

    /// Builds the ephemeral `<input>` anchor for `purpose`, such as `palette` or `filter`.
    pub fn ephemeral_input(
        id: impl Into<String>,
        purpose: impl Into<String>,
        rect: Rect,
        placeholder: impl Into<String>,
        text: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            kind: DomAnchorKind::EphemeralInput {
                purpose: purpose.into(),
                placeholder: placeholder.into(),
                text: text.into(),
            },
            rect,
            visible: true,
            z_order: 11,
            inert: false,
            placeholder_reason: None,
            offset_y: 0.0,
        }
    }

    /// Moves the element by `dy` on the compositor while its layout box stays at `rect`.
    pub fn with_offset_y(mut self, dy: f32) -> Self {
        self.offset_y = if dy.is_finite() { dy } else { 0.0 };
        self
    }

    /// Builds a sandboxed `Surface` iframe anchor, collapsing it to a placeholder when obscured or unsafe.
    pub fn surface(
        id: impl Into<String>,
        surface_id: impl Into<String>,
        entrypoint: impl Into<String>,
        rect: Rect,
        obscured: bool,
    ) -> Self {
        let ep = entrypoint.into();
        let safe = is_safe_surface_entrypoint(&ep);
        let placeholder_reason = if !safe {
            Some("Blocked unsafe surface entrypoint".to_owned())
        } else if obscured {
            Some("Paused while a security dialog is open".to_owned())
        } else {
            None
        };
        Self {
            id: id.into(),
            kind: DomAnchorKind::SurfaceIframe {
                surface_id: surface_id.into(),
                entrypoint: ep,
            },
            rect,
            visible: safe && !obscured && rect.w > 0.0 && rect.h >= 16.0,
            z_order: 5,
            inert: false,
            placeholder_reason,
            offset_y: 0.0,
        }
    }

    /// Marks whether pointer and focus input on the anchored iframe are suspended.
    pub fn with_inert(mut self, inert: bool) -> Self {
        self.inert = inert;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn input_anchors_serialize_offset_only_when_moving() -> Result<(), serde_json::Error> {
        let rect = Rect::new(10.0, 20.0, 300.0, 40.0);
        let resting = serde_json::to_value(DomAnchor::composer("composer", rect, true))?;
        assert!(resting.get("offset_y").is_none());
        let moving = DomAnchor::composer("composer", rect, true).with_offset_y(-212.5);
        assert_eq!(
            serde_json::to_value(&moving)?
                .get("offset_y")
                .and_then(serde_json::Value::as_f64),
            Some(-212.5)
        );
        assert_eq!(DomAnchor::composer("c", rect, true).with_offset_y(f32::NAN).offset_y, 0.0);
        let palette = DomAnchor::ephemeral_input("palette", "palette", rect, "Search", "mod");
        assert_eq!(
            serde_json::to_value(&palette)?.get("kind"),
            Some(&serde_json::json!({"kind": "ephemeral_input", "purpose": "palette",
                "placeholder": "Search", "text": "mod"}))
        );
        assert!(palette.z_order > DomAnchor::composer("c", rect, true).z_order);
        Ok(())
    }

    #[test]
    fn surface_entrypoint_allowlist_blocks_schemes_and_traversal() {
        assert!(is_safe_surface_entrypoint(
            "/plugins/openpencil/surfaces/index.html"
        ));
        assert!(is_safe_surface_entrypoint(
            "/plugins/repo.check/surfaces/view/main.html"
        ));

        for bad in [
            "javascript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "blob:https://example.com/123",
            "https://evil.example/index.html",
            "http://127.0.0.1:8080/x.html",
            "//evil.example/x.html",
            "/v1/sessions/s1/branches/main",
            "/blob/deadbeef",
            "/plugins/demo/surfaces/../../secret.html",
            "/plugins//surfaces/index.html",
            "/plugins/demo/surfaces/\nindex.html",
            "index.html",
        ] {
            assert!(
                !is_safe_surface_entrypoint(bad),
                "expected {bad} to be rejected"
            );
            let anchor =
                DomAnchor::surface("s1", "surf", bad, Rect::new(0.0, 40.0, 300.0, 200.0), false);
            assert!(!anchor.visible);
            assert!(anchor.placeholder_reason.is_some());
        }
    }
}
