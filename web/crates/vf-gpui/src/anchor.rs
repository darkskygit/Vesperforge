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
    ComposerTextarea,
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
        }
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
