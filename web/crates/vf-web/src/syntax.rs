pub use vf_gpui::syntax::{SyntaxKind, SyntaxSpan, highlight_line};
use vf_gpui::theme::Color;

use crate::tokens::Palette2026;

/// Maps a shared `vf_gpui::syntax::SyntaxKind` to its 2026 palette color.
pub const fn syntax_color(kind: SyntaxKind, pal: &Palette2026) -> Color {
    match kind {
        SyntaxKind::Keyword => pal.syntax_k,
        SyntaxKind::Function => pal.syntax_f,
        SyntaxKind::Number => pal.syntax_n,
        SyntaxKind::Type => pal.syntax_t,
        SyntaxKind::String => pal.syntax_s,
        SyntaxKind::Comment => pal.syntax_c,
        SyntaxKind::Operator => pal.syntax_o,
        SyntaxKind::Plain => pal.syntax_p,
    }
}

/// Infers a language tag from a file path extension.
pub fn lang_from_path(path: &str) -> &'static str {
    let ext = path.rsplit('.').next().unwrap_or("");
    match ext {
        "rs" => "rust",
        "js" | "mjs" | "cjs" => "js",
        "ts" | "tsx" | "jsx" => "ts",
        "json" => "json",
        "py" => "python",
        "sh" | "bash" | "zsh" => "bash",
        "diff" | "patch" => "diff",
        _ => "plain",
    }
}
