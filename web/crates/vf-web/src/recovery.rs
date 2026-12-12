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
        "--ring0-bar:",
        "--ring0-bar-foreground:",
        "--ring0-bar-border:",
        "--ring0-bar-height: 28px",
        "--background:",
        "--foreground:",
        "--primary:",
        "--status-error:",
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

    const RECOVERY_HTML: &str = include_str!("../../../recovery.html");
    const RECOVERY_CSS: &str = include_str!("../../../assets/recovery-theme.css");

    #[test]
    fn recovery_page_links_theme_css_and_works_without_javascript() {
        assert_eq!(
            validate_static_recovery_assets(RECOVERY_HTML, RECOVERY_CSS),
            Ok(())
        );
    }
}
