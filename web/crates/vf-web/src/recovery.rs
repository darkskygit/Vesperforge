#[cfg(test)]
mod tests {
    use vf_gpui::theme::{ThemeMode, ThemeTokenStore};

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
    fn recovery_theme_defines_shared_tokens() {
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
            assert!(RECOVERY_CSS.contains(required_var), "missing {required_var}");
        }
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
        for var in used_vars(INDEX_HTML) {
            let definition = format!("--{var}:");
            assert!(
                RECOVERY_CSS.contains(&definition) || INDEX_HTML.contains(&definition),
                "undefined --{var}"
            );
        }
    }
}
