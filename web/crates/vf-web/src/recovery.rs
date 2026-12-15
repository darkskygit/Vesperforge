use serde::{Deserialize, Serialize};

/// Summary row rendered in the zero-Wasm `/recovery` plugin table.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryPluginRow {
    pub plugin_id: String,
    pub scope: String,
    pub short_hash: String,
    pub state: String,
    pub last_error: String,
    pub enabled: bool,
}

/// Complete model describing the static `/recovery` document contract.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryStatusModel {
    pub core_version: String,
    pub uptime_label: String,
    pub db_status: String,
    pub plugins: Vec<RecoveryPluginRow>,
    pub breaker_log: Vec<String>,
}

/// Verifies that the static `/recovery` HTML and CSS satisfy all zero-Wasm rules.
pub fn validate_static_recovery_assets(html: &str, css: &str) -> Result<(), String> {
    if html.contains("<script") || html.contains("wasm") {
        return Err("recovery.html must not depend on JavaScript or Wasm".to_owned());
    }
    if !html.contains("recovery-theme.css") {
        return Err("recovery.html must link recovery-theme.css".to_owned());
    }
    for required_action in [
        "action=\"/recovery/plugins/disable-project\"",
        "action=\"/recovery/plugin/toggle\"",
        "action=\"/recovery/layout/reset\"",
        "href=\"/?safe=1\"",
        "href=\"/recovery/diagnostics.json\"",
    ] {
        if !html.contains(required_action) {
            return Err(format!(
                "recovery.html missing required control: {required_action}"
            ));
        }
    }
    for required_var in [
        "--ring0-surface:",
        "--ring0-ink:",
        "--ring0-accent:",
        "--host-island-height: 40px",
        "--paper:",
        "--ink:",
        "--accent:",
        "--err:",
        "--sep:",
        "--scrim:",
    ] {
        if !css.contains(required_var) {
            return Err(format!(
                "recovery-theme.css missing required token: {required_var}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

    const RECOVERY_HTML: &str = include_str!("../../../recovery.html");
    const INDEX_HTML: &str = include_str!("../../../index.html");
    const RECOVERY_CSS: &str = include_str!("../../../assets/recovery-theme.css");

    fn used_vars(source: &str) -> Vec<&str> {
        source
            .split("var(--")
            .skip(1)
            .filter_map(|rest| rest.split(')').next())
            .collect()
    }

    #[test]
    fn recovery_page_links_theme_css_and_works_without_javascript() {
        assert_eq!(
            validate_static_recovery_assets(RECOVERY_HTML, RECOVERY_CSS),
            Ok(())
        );
        let (light, dark) = RECOVERY_CSS
            .split_once("@media (prefers-color-scheme: dark)")
            .expect("dark block");
        let store = ThemeTokenStore::from_embedded();
        for name in store.semantic_token_names() {
            for (block, mode) in [(light, ThemeMode::Light), (dark, ThemeMode::Dark)] {
                let decl = format!("--{name}: {};", store.color(mode, name).to_css());
                assert!(block.contains(&decl), "{} lacks {decl}", mode.as_str());
            }
        }
        for (block, mode) in [(light, ThemeMode::Light), (dark, ThemeMode::Dark)] {
            let decl = format!("--scrim: {};", store.scrim(mode).to_css());
            assert!(block.contains(&decl), "{} lacks {decl}", mode.as_str());
        }
        for (var, token) in [
            ("surface", "card-raised"),
            ("ink", "ink"),
            ("accent", "accent"),
            ("on-accent", "canvas"),
        ] {
            let decl = format!(
                "--ring0-{var}: {};",
                store.default_color(ThemeMode::Dark, token).to_css()
            );
            assert!(light.contains(&decl) && !dark.contains(&format!("--ring0-{var}:")));
        }
        for html in [RECOVERY_HTML, INDEX_HTML] {
            for var in used_vars(html) {
                let definition = format!("--{var}:");
                assert!(RECOVERY_CSS.contains(&definition) || html.contains(&definition),
                    "undefined --{var}");
            }
        }
    }
}
