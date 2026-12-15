//! Line syntax highlighting for code blocks and diffs.
//!
//! A small hand written lexer per language family maps each line to contiguous spans of eight
//! token kinds. The kinds name the `syntax.*` theme tokens. Carry a `LineState` from line to
//! line so block comments and multi-line strings stay colored.

use serde::{Deserialize, Serialize};

/// Token kind. Each kind has one theme color.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyntaxKind {
    Keyword,
    Function,
    Number,
    Type,
    String,
    Comment,
    Operator,
    Plain,
}

impl SyntaxKind {
    pub const ALL: [Self; 8] = [
        Self::Keyword,
        Self::Function,
        Self::Number,
        Self::Type,
        Self::String,
        Self::Comment,
        Self::Operator,
        Self::Plain,
    ];

    /// Theme token that colors this kind.
    pub const fn token(self) -> &'static str {
        match self {
            Self::Keyword => "syntax.keyword",
            Self::Function => "syntax.function",
            Self::Number => "syntax.number",
            Self::Type => "syntax.type",
            Self::String => "syntax.string",
            Self::Comment => "syntax.comment",
            Self::Operator => "syntax.operator",
            Self::Plain => "syntax.plain",
        }
    }
}

/// Byte range `start..end` of one line and its kind.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyntaxSpan {
    pub start: usize,
    pub end: usize,
    pub kind: SyntaxKind,
}

/// Language family of a code block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Lang {
    Rust,
    JavaScript,
    TypeScript,
    Json,
    Python,
    Bash,
    Diff,
    Plain,
}

impl Lang {
    /// Maps a fence tag or file extension, such as `rs`, `tsx` or `shell`, to a language.
    pub fn from_tag(tag: &str) -> Self {
        match tag.trim().to_ascii_lowercase().as_str() {
            "rs" | "rust" => Self::Rust,
            "js" | "jsx" | "mjs" | "cjs" | "javascript" => Self::JavaScript,
            "ts" | "tsx" | "mts" | "cts" | "typescript" => Self::TypeScript,
            "json" | "jsonc" | "json5" => Self::Json,
            "py" | "python" | "python3" => Self::Python,
            "sh" | "bash" | "zsh" | "shell" | "console" => Self::Bash,
            "diff" | "patch" => Self::Diff,
            _ => Self::Plain,
        }
    }
}

/// Lexer state carried across lines.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum LineState {
    #[default]
    Normal,
    BlockComment,
    Str(Quote),
}

/// Open string delimiter.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Quote {
    Double,
    Single,
    Backtick,
    TripleDouble,
    TripleSingle,
    /// Rust raw string closed by `"` and this many `#`.
    Raw(u8),
    /// Shell single quotes, which have no escapes.
    Verbatim,
}

/// Highlights one line on its own, with no state from earlier lines.
pub fn highlight_line(lang: &str, line: &str) -> Vec<SyntaxSpan> {
    highlight_line_with_state(Lang::from_tag(lang), line, &mut LineState::Normal)
}

/// Highlights every line of `text`, carrying state between lines.
pub fn highlight_block(lang: Lang, text: &str) -> Vec<Vec<SyntaxSpan>> {
    let mut state = LineState::Normal;
    text.lines()
        .map(|line| highlight_line_with_state(lang, line, &mut state))
        .collect()
}

/// Highlights one line and updates `state` for the next one. The spans cover the whole line in
/// order with no gaps.
pub fn highlight_line_with_state(
    lang: Lang,
    line: &str,
    state: &mut LineState,
) -> Vec<SyntaxSpan> {
    let mut lexer = Lexer {
        lang,
        line,
        chars: line.char_indices().collect(),
        pos: 0,
        out: Vec::new(),
        prev_word: None,
        command_start: true,
    };
    match lang {
        Lang::Plain => lexer.emit_to(SyntaxKind::Plain, lexer.chars.len()),
        Lang::Diff => lexer.diff(),
        _ => lexer.code(state),
    }
    lexer.out
}

struct Lexer<'a> {
    lang: Lang,
    line: &'a str,
    chars: Vec<(usize, char)>,
    /// Index into `chars`.
    pos: usize,
    out: Vec<SyntaxSpan>,
    /// Last keyword seen, which names what the next identifier declares.
    prev_word: Option<&'static str>,
    /// Shell only: the next word is a command name.
    command_start: bool,
}

impl Lexer<'_> {
    fn at(&self, idx: usize) -> Option<char> {
        self.chars.get(idx).map(|&(_, ch)| ch)
    }

    fn peek(&self, ahead: usize) -> Option<char> {
        self.at(self.pos + ahead)
    }

    fn starts_with(&self, text: &str) -> bool {
        self.byte(self.pos)
            .and_then(|start| self.line.get(start..))
            .is_some_and(|rest| rest.starts_with(text))
    }

    fn byte(&self, idx: usize) -> Option<usize> {
        match self.chars.get(idx) {
            Some(&(byte, _)) => Some(byte),
            None if idx == self.chars.len() => Some(self.line.len()),
            None => None,
        }
    }

    /// Emits `kind` from the current position up to char index `end` and moves there.
    fn emit_to(&mut self, kind: SyntaxKind, end: usize) {
        let end = end.min(self.chars.len());
        if end <= self.pos {
            return;
        }
        let (Some(start), Some(stop)) = (self.byte(self.pos), self.byte(end)) else {
            return;
        };
        self.pos = end;
        if let Some(last) = self.out.last_mut()
            && last.kind == kind
            && last.end == start
        {
            last.end = stop;
            return;
        }
        self.out.push(SyntaxSpan {
            start,
            end: stop,
            kind,
        });
    }

    fn diff(&mut self) {
        let kind = if ["+++", "---", "diff ", "index "]
            .iter()
            .any(|p| self.starts_with(p))
        {
            SyntaxKind::Comment
        } else if self.starts_with("@@") {
            SyntaxKind::Function
        } else if self.starts_with("+") {
            SyntaxKind::String
        } else if self.starts_with("-") {
            SyntaxKind::Keyword
        } else {
            SyntaxKind::Plain
        };
        self.emit_to(kind, self.chars.len());
    }

    fn code(&mut self, state: &mut LineState) {
        match *state {
            LineState::BlockComment => {
                if !self.block_comment_body() {
                    return;
                }
                *state = LineState::Normal;
            }
            LineState::Str(quote) => {
                if !self.string_body(quote) {
                    return;
                }
                *state = LineState::Normal;
            }
            LineState::Normal => {}
        }
        while let Some(ch) = self.peek(0) {
            if ch.is_whitespace() {
                let mut end = self.pos;
                while self.at(end).is_some_and(char::is_whitespace) {
                    end += 1;
                }
                self.emit_to(SyntaxKind::Plain, end);
                continue;
            }
            if self.line_comment_starts() {
                self.emit_to(SyntaxKind::Comment, self.chars.len());
                return;
            }
            if self.c_like() && self.starts_with("/*") {
                let start = self.pos;
                self.pos += 2;
                let closed = self.block_comment_scan();
                let end = self.pos;
                self.pos = start;
                self.emit_to(SyntaxKind::Comment, end);
                if !closed {
                    *state = LineState::BlockComment;
                    return;
                }
                continue;
            }
            if let Some((quote, prefix)) = self.string_start() {
                let start = self.pos;
                self.pos += prefix;
                let closed = self.string_scan(quote);
                let end = self.pos;
                self.pos = start;
                let kind = if self.lang == Lang::Json && closed && self.followed_by_colon(end) {
                    SyntaxKind::Type
                } else {
                    SyntaxKind::String
                };
                self.emit_to(kind, end);
                if !closed {
                    if multiline(self.lang, quote) {
                        *state = LineState::Str(quote);
                    }
                    return;
                }
                self.command_start = false;
                continue;
            }
            if self.lang == Lang::Rust && ch == '\'' && self.lifetime() {
                continue;
            }
            if ch.is_ascii_digit() || (ch == '.' && self.peek(1).is_some_and(|c| c.is_ascii_digit()))
            {
                self.number();
                continue;
            }
            if self.lang == Lang::Bash && ch == '$' {
                self.shell_variable();
                continue;
            }
            if self.lang == Lang::Python && ch == '@' && self.peek(1).is_some_and(ident_start) {
                let mut end = self.pos + 1;
                while self.at(end).is_some_and(|c| ident_continue(c) || c == '.') {
                    end += 1;
                }
                self.emit_to(SyntaxKind::Function, end);
                continue;
            }
            if ident_start(ch) || (ch == '$' && self.c_like()) {
                self.word();
                continue;
            }
            self.punct(ch);
        }
    }

    fn c_like(&self) -> bool {
        matches!(self.lang, Lang::Rust | Lang::JavaScript | Lang::TypeScript)
    }

    fn line_comment_starts(&self) -> bool {
        match self.lang {
            Lang::Rust | Lang::JavaScript | Lang::TypeScript | Lang::Json => {
                self.starts_with("//")
            }
            Lang::Python => self.peek(0) == Some('#'),
            // `#` starts a comment only at the start of a shell word.
            Lang::Bash => {
                self.peek(0) == Some('#')
                    && (self.pos == 0 || self.at(self.pos - 1).is_some_and(char::is_whitespace))
            }
            Lang::Diff | Lang::Plain => false,
        }
    }

    /// Scans past `*/`. Returns whether it was found.
    fn block_comment_scan(&mut self) -> bool {
        while self.pos < self.chars.len() {
            if self.starts_with("*/") {
                self.pos += 2;
                return true;
            }
            self.pos += 1;
        }
        false
    }

    fn block_comment_body(&mut self) -> bool {
        let start = self.pos;
        let closed = self.block_comment_scan();
        let end = self.pos;
        self.pos = start;
        self.emit_to(SyntaxKind::Comment, end);
        closed
    }

    fn string_body(&mut self, quote: Quote) -> bool {
        let start = self.pos;
        let closed = self.string_scan(quote);
        let end = self.pos;
        self.pos = start;
        self.emit_to(SyntaxKind::String, end);
        closed
    }

    /// Quote that opens at the current position and the length of its opening, if any.
    fn string_start(&self) -> Option<(Quote, usize)> {
        let ch = self.peek(0)?;
        match self.lang {
            Lang::Rust => {
                let mut idx = 0;
                if ch == 'b' {
                    idx = 1;
                }
                if self.peek(idx) == Some('r') {
                    let mut hashes = 0usize;
                    while self.peek(idx + 1 + hashes) == Some('#') {
                        hashes += 1;
                    }
                    if self.peek(idx + 1 + hashes) == Some('"') {
                        let hashes = u8::try_from(hashes).unwrap_or(u8::MAX);
                        return Some((Quote::Raw(hashes), idx + 2 + usize::from(hashes)));
                    }
                }
                (self.peek(idx) == Some('"')).then_some((Quote::Double, idx + 1))
            }
            Lang::JavaScript | Lang::TypeScript => match ch {
                '"' => Some((Quote::Double, 1)),
                '\'' => Some((Quote::Single, 1)),
                '`' => Some((Quote::Backtick, 1)),
                _ => None,
            },
            Lang::Json => (ch == '"').then_some((Quote::Double, 1)),
            Lang::Python => {
                let mut idx = 0;
                while idx < 2
                    && self
                        .peek(idx)
                        .is_some_and(|c| matches!(c.to_ascii_lowercase(), 'r' | 'b' | 'f' | 'u'))
                {
                    idx += 1;
                }
                let q = self.peek(idx)?;
                if q != '"' && q != '\'' {
                    return None;
                }
                let triple = self.peek(idx + 1) == Some(q) && self.peek(idx + 2) == Some(q);
                Some(match (q, triple) {
                    ('"', true) => (Quote::TripleDouble, idx + 3),
                    ('"', false) => (Quote::Double, idx + 1),
                    (_, true) => (Quote::TripleSingle, idx + 3),
                    (_, false) => (Quote::Single, idx + 1),
                })
            }
            Lang::Bash => match ch {
                '"' => Some((Quote::Double, 1)),
                '\'' => Some((Quote::Verbatim, 1)),
                _ => None,
            },
            Lang::Diff | Lang::Plain => None,
        }
    }

    /// Scans a string body to just past its closing quote. Returns whether it closed.
    fn string_scan(&mut self, quote: Quote) -> bool {
        let escapes = !matches!(quote, Quote::Raw(_) | Quote::Verbatim);
        while let Some(ch) = self.peek(0) {
            if escapes && ch == '\\' {
                self.pos += 2;
                continue;
            }
            let close = match quote {
                Quote::Double => (ch == '"').then_some(1),
                Quote::Single | Quote::Verbatim => (ch == '\'').then_some(1),
                Quote::Backtick => (ch == '`').then_some(1),
                Quote::TripleDouble => self.starts_with("\"\"\"").then_some(3),
                Quote::TripleSingle => self.starts_with("'''").then_some(3),
                Quote::Raw(hashes) => {
                    let n = usize::from(hashes);
                    (ch == '"' && (1..=n).all(|i| self.peek(i) == Some('#'))).then_some(1 + n)
                }
            };
            if let Some(len) = close {
                self.pos += len;
                return true;
            }
            self.pos += 1;
        }
        self.pos = self.pos.min(self.chars.len());
        false
    }

    fn followed_by_colon(&self, end: usize) -> bool {
        let mut idx = end;
        while self.at(idx).is_some_and(char::is_whitespace) {
            idx += 1;
        }
        self.at(idx) == Some(':')
    }

    /// Rust `'a` lifetimes and `'x'` character literals. Returns `false` to leave the quote
    /// to the operator path.
    fn lifetime(&mut self) -> bool {
        let next = self.peek(1);
        if next == Some('\\') {
            let mut end = self.pos + 2;
            while self.at(end).is_some_and(|c| c != '\'') {
                end += 1;
            }
            self.emit_to(SyntaxKind::String, end + 1);
            return true;
        }
        if next.is_some() && self.peek(2) == Some('\'') {
            self.emit_to(SyntaxKind::String, self.pos + 3);
            return true;
        }
        if next.is_some_and(ident_start) {
            let mut end = self.pos + 1;
            while self.at(end).is_some_and(ident_continue) {
                end += 1;
            }
            self.emit_to(SyntaxKind::Type, end);
            return true;
        }
        false
    }

    fn number(&mut self) {
        let hex = self.peek(0) == Some('0') && matches!(self.peek(1), Some('x' | 'X'));
        let mut end = self.pos;
        let mut seen_dot = false;
        while let Some(ch) = self.at(end) {
            let prev = end.checked_sub(1).and_then(|i| self.at(i));
            let accept = ch.is_ascii_alphanumeric()
                || ch == '_'
                || (ch == '.'
                    && !seen_dot
                    && !hex
                    && self.at(end + 1).is_some_and(|c| c.is_ascii_digit()))
                || (matches!(ch, '+' | '-') && !hex && matches!(prev, Some('e' | 'E')));
            if !accept {
                break;
            }
            seen_dot |= ch == '.';
            end += 1;
        }
        self.emit_to(SyntaxKind::Number, end);
        self.command_start = false;
    }

    fn shell_variable(&mut self) {
        let mut end = self.pos + 1;
        match self.at(end) {
            Some('{') => {
                while self.at(end).is_some_and(|c| c != '}') {
                    end += 1;
                }
                end += 1;
            }
            Some('(') => {
                self.emit_to(SyntaxKind::Operator, end + 1);
                self.command_start = true;
                return;
            }
            Some(c) if ident_start(c) => {
                while self.at(end).is_some_and(ident_continue) {
                    end += 1;
                }
            }
            Some(c) if c.is_ascii_digit() || "?#@*!$-".contains(c) => end += 1,
            _ => {}
        }
        self.emit_to(SyntaxKind::Type, end);
        self.command_start = false;
    }

    fn word(&mut self) {
        let mut end = self.pos + 1;
        let shell = self.lang == Lang::Bash;
        while self.at(end).is_some_and(|c| {
            ident_continue(c) || (c == '$' && self.c_like()) || (shell && matches!(c, '-' | '.' | '/'))
        }) {
            end += 1;
        }
        let (Some(a), Some(b)) = (self.byte(self.pos), self.byte(end)) else {
            self.pos = end;
            return;
        };
        let word = self.line.get(a..b).unwrap_or_default();
        let declared = self.prev_word.take();
        let mut next = end;
        while self.at(next).is_some_and(char::is_whitespace) {
            next += 1;
        }
        let keyword = keyword(self.lang, word);
        let kind = if let Some(kw) = keyword {
            self.prev_word = Some(kw);
            SyntaxKind::Keyword
        } else if is_builtin_type(self.lang, word) {
            SyntaxKind::Type
        } else if shell {
            if self.command_start {
                SyntaxKind::Function
            } else {
                SyntaxKind::Plain
            }
        } else if self.lang == Lang::Json {
            SyntaxKind::Plain
        } else if matches!(declared, Some("fn" | "function" | "def")) {
            SyntaxKind::Function
        } else if self.lang == Lang::Rust
            && self.at(end) == Some('!')
            && self.at(end + 1) != Some('=')
        {
            end += 1;
            SyntaxKind::Function
        } else if self.at(next) == Some('(') {
            SyntaxKind::Function
        } else if matches!(declared, Some("class" | "struct" | "enum" | "trait" | "interface" | "type"))
            || word.chars().next().is_some_and(char::is_uppercase)
        {
            SyntaxKind::Type
        } else {
            SyntaxKind::Plain
        };
        self.emit_to(kind, end);
        if shell {
            self.command_start = keyword.is_some_and(|kw| {
                matches!(kw, "then" | "do" | "else" | "elif" | "if" | "while" | "until" | "time")
            });
        }
    }

    fn punct(&mut self, ch: char) {
        const OPERATORS: &str = "+-*/%=<>!&|^~?:.@";
        let kind = if OPERATORS.contains(ch) {
            SyntaxKind::Operator
        } else {
            SyntaxKind::Plain
        };
        let mut end = self.pos + 1;
        if kind == SyntaxKind::Operator {
            while self.at(end).is_some_and(|c| OPERATORS.contains(c)) {
                end += 1;
            }
        }
        self.emit_to(kind, end);
        if self.lang == Lang::Bash {
            self.command_start = matches!(ch, '|' | ';' | '&' | '(' | '`' | '{');
        }
    }
}

fn multiline(lang: Lang, quote: Quote) -> bool {
    match lang {
        Lang::Rust => matches!(quote, Quote::Double | Quote::Raw(_)),
        Lang::JavaScript | Lang::TypeScript => quote == Quote::Backtick,
        Lang::Python => matches!(quote, Quote::TripleDouble | Quote::TripleSingle),
        Lang::Bash => matches!(quote, Quote::Double | Quote::Verbatim),
        Lang::Json | Lang::Diff | Lang::Plain => false,
    }
}

fn ident_start(ch: char) -> bool {
    ch.is_alphabetic() || ch == '_'
}

fn ident_continue(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

const RUST_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "const", "continue", "crate", "dyn", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub",
    "ref", "return", "self", "Self", "static", "struct", "super", "trait", "true", "type",
    "unsafe", "use", "where", "while", "yield",
];

const JS_KEYWORDS: &[&str] = &[
    "as", "async", "await", "break", "case", "catch", "class", "const", "continue", "debugger",
    "default", "delete", "do", "else", "export", "extends", "false", "finally", "for", "from",
    "function", "get", "if", "import", "in", "instanceof", "let", "new", "null", "of", "return",
    "set", "static", "super", "switch", "this", "throw", "true", "try", "typeof", "undefined",
    "var", "void", "while", "with", "yield",
];

const TS_KEYWORDS: &[&str] = &[
    "abstract", "declare", "enum", "implements", "infer", "interface", "is", "keyof",
    "namespace", "private", "protected", "public", "readonly", "satisfies", "type",
];

const PYTHON_KEYWORDS: &[&str] = &[
    "False", "None", "True", "and", "as", "assert", "async", "await", "break", "case", "class",
    "continue", "def", "del", "elif", "else", "except", "finally", "for", "from", "global", "if",
    "import", "in", "is", "lambda", "match", "nonlocal", "not", "or", "pass", "raise", "return",
    "self", "try", "while", "with", "yield",
];

const BASH_KEYWORDS: &[&str] = &[
    "case", "declare", "do", "done", "elif", "else", "esac", "export", "fi", "for", "function",
    "if", "in", "local", "readonly", "return", "select", "then", "time", "until", "while",
];

const JSON_KEYWORDS: &[&str] = &["false", "null", "true"];

fn keyword(lang: Lang, word: &str) -> Option<&'static str> {
    let find = |list: &[&'static str]| list.iter().copied().find(|kw| *kw == word);
    match lang {
        Lang::Rust => find(RUST_KEYWORDS),
        Lang::JavaScript => find(JS_KEYWORDS),
        Lang::TypeScript => find(JS_KEYWORDS).or_else(|| find(TS_KEYWORDS)),
        Lang::Python => find(PYTHON_KEYWORDS),
        Lang::Bash => find(BASH_KEYWORDS),
        Lang::Json => find(JSON_KEYWORDS),
        Lang::Diff | Lang::Plain => None,
    }
}

fn is_builtin_type(lang: Lang, word: &str) -> bool {
    let list: &[&str] = match lang {
        Lang::Rust => &[
            "bool", "char", "str", "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32",
            "i64", "i128", "isize", "f32", "f64",
        ],
        Lang::TypeScript => &[
            "any", "bigint", "boolean", "never", "number", "object", "string", "symbol",
            "unknown",
        ],
        Lang::Python => &[
            "bool", "bytes", "dict", "float", "int", "list", "object", "set", "str", "tuple",
        ],
        _ => &[],
    };
    list.contains(&word)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Renders spans as `kind:text` pairs and checks they tile the line.
    fn tokens(lang: Lang, line: &str, state: &mut LineState) -> Vec<(SyntaxKind, String)> {
        let spans = highlight_line_with_state(lang, line, state);
        let mut cursor = 0;
        for span in &spans {
            assert_eq!(span.start, cursor, "gap before {span:?} in {line:?}");
            assert!(span.end > span.start);
            cursor = span.end;
        }
        assert_eq!(cursor, line.len(), "spans must reach the end of {line:?}");
        spans
            .iter()
            .filter(|span| span.kind != SyntaxKind::Plain)
            .map(|span| (span.kind, line[span.start..span.end].to_owned()))
            .collect()
    }

    fn one(lang: Lang, line: &str) -> Vec<(SyntaxKind, String)> {
        tokens(lang, line, &mut LineState::Normal)
    }

    fn t(kind: SyntaxKind, text: &str) -> (SyntaxKind, String) {
        (kind, text.to_owned())
    }

    use SyntaxKind::{Comment, Function, Keyword, Number, Operator, String as Str, Type};

    #[test]
    fn rust_line_covers_keywords_types_calls_macros_and_literals() {
        assert_eq!(
            one(Lang::Rust, r#"pub fn load<'a>(n: u32) -> Vec<Item> { println!("{n}", 0x1F); x.len() } // done"#),
            vec![
                t(Keyword, "pub"),
                t(Keyword, "fn"),
                t(Function, "load"),
                t(Operator, "<"),
                t(Type, "'a"),
                t(Operator, ">"),
                t(Operator, ":"),
                t(Type, "u32"),
                t(Operator, "->"),
                t(Type, "Vec"),
                t(Operator, "<"),
                t(Type, "Item"),
                t(Operator, ">"),
                t(Function, "println!"),
                t(Str, "\"{n}\""),
                t(Number, "0x1F"),
                t(Operator, "."),
                t(Function, "len"),
                t(Comment, "// done"),
            ]
        );
        assert_eq!(
            one(Lang::Rust, "for i in 0..10 { let c = '\\n'; let r = 1.5e-3f64; }"),
            vec![
                t(Keyword, "for"),
                t(Keyword, "in"),
                t(Number, "0"),
                t(Operator, ".."),
                t(Number, "10"),
                t(Keyword, "let"),
                t(Operator, "="),
                t(Str, "'\\n'"),
                t(Keyword, "let"),
                t(Operator, "="),
                t(Number, "1.5e-3f64"),
            ]
        );
    }

    #[test]
    fn rust_block_comments_and_raw_strings_continue_across_lines() {
        let mut state = LineState::Normal;
        assert_eq!(
            tokens(Lang::Rust, "let s = r#\"a \"quoted\"", &mut state),
            vec![t(Keyword, "let"), t(Operator, "="), t(Str, "r#\"a \"quoted\"")]
        );
        assert_eq!(state, LineState::Str(Quote::Raw(1)));
        assert_eq!(
            tokens(Lang::Rust, "tail\"#; /* open", &mut state),
            vec![t(Str, "tail\"#"), t(Comment, "/* open")]
        );
        assert_eq!(state, LineState::BlockComment);
        assert_eq!(
            tokens(Lang::Rust, "still */ x", &mut state),
            vec![t(Comment, "still */")]
        );
        assert_eq!(state, LineState::Normal);
    }

    #[test]
    fn javascript_and_typescript_classify_templates_and_types() {
        assert_eq!(
            one(Lang::JavaScript, "const $el = await fetch(`/v1/${id}`); // go"),
            vec![
                t(Keyword, "const"),
                t(Operator, "="),
                t(Keyword, "await"),
                t(Function, "fetch"),
                t(Str, "`/v1/${id}`"),
                t(Comment, "// go"),
            ]
        );
        assert_eq!(
            one(Lang::TypeScript, "interface Row { id: number; tags?: string[] }"),
            vec![
                t(Keyword, "interface"),
                t(Type, "Row"),
                t(Operator, ":"),
                t(Type, "number"),
                t(Operator, "?:"),
                t(Type, "string"),
            ]
        );
        let mut state = LineState::Normal;
        tokens(Lang::TypeScript, "const q = `line one", &mut state);
        assert_eq!(state, LineState::Str(Quote::Backtick));
        assert_eq!(
            tokens(Lang::TypeScript, "two` + 1", &mut state).first(),
            Some(&t(Str, "two`"))
        );
    }

    #[test]
    fn json_keys_are_types_and_values_are_strings() {
        assert_eq!(
            one(Lang::Json, r#"{"model": "demo", "ctx": 1048576, "warm": true, "n": null}"#),
            vec![
                t(Type, "\"model\""),
                t(Operator, ":"),
                t(Str, "\"demo\""),
                t(Type, "\"ctx\""),
                t(Operator, ":"),
                t(Number, "1048576"),
                t(Type, "\"warm\""),
                t(Operator, ":"),
                t(Keyword, "true"),
                t(Type, "\"n\""),
                t(Operator, ":"),
                t(Keyword, "null"),
            ]
        );
    }

    #[test]
    fn python_handles_decorators_defs_triple_quotes_and_prefixes() {
        assert_eq!(one(Lang::Python, "@cache"), vec![t(Function, "@cache")]);
        assert_eq!(
            one(Lang::Python, "def run(n: int) -> None:  # entry"),
            vec![
                t(Keyword, "def"),
                t(Function, "run"),
                t(Operator, ":"),
                t(Type, "int"),
                t(Operator, "->"),
                t(Keyword, "None"),
                t(Operator, ":"),
                t(Comment, "# entry"),
            ]
        );
        assert_eq!(one(Lang::Python, "x = f'{a}'"), vec![t(Operator, "="), t(Str, "f'{a}'")]);
        let mut state = LineState::Normal;
        tokens(Lang::Python, "doc = \"\"\"Start", &mut state);
        assert_eq!(state, LineState::Str(Quote::TripleDouble));
        assert_eq!(
            tokens(Lang::Python, "end\"\"\" + 1", &mut state),
            vec![t(Str, "end\"\"\""), t(Operator, "+"), t(Number, "1")]
        );
    }

    #[test]
    fn bash_marks_commands_variables_and_word_start_comments() {
        assert_eq!(
            one(Lang::Bash, "if [ -n \"$HOME\" ]; then cargo test --locked | tee log#1 # run"),
            vec![
                t(Keyword, "if"),
                t(Operator, "-"),
                t(Str, "\"$HOME\""),
                t(Keyword, "then"),
                t(Function, "cargo"),
                t(Operator, "--"),
                t(Operator, "|"),
                t(Function, "tee"),
                t(Number, "1"),
                t(Comment, "# run"),
            ]
        );
        assert_eq!(
            one(Lang::Bash, "echo ${PATH} $1 $(date)"),
            vec![
                t(Function, "echo"),
                t(Type, "${PATH}"),
                t(Type, "$1"),
                t(Operator, "$("),
                t(Function, "date"),
            ]
        );
    }

    #[test]
    fn diff_lines_take_one_kind_each() {
        for (line, kind) in [
            ("diff --git a/x b/x", Comment),
            ("+++ b/x", Comment),
            ("@@ -1,2 +1,3 @@ fn main", Function),
            ("+let added = 1;", Str),
            ("-let removed = 0;", Keyword),
        ] {
            assert_eq!(one(Lang::Diff, line), vec![t(kind, line)], "{line}");
        }
        assert_eq!(one(Lang::Diff, " context"), vec![]);
    }

    #[test]
    fn tags_map_to_languages_and_unknown_tags_stay_plain() {
        assert_eq!(Lang::from_tag("TSX"), Lang::TypeScript);
        assert_eq!(Lang::from_tag(" shell "), Lang::Bash);
        assert_eq!(Lang::from_tag("patch"), Lang::Diff);
        assert_eq!(Lang::from_tag("cobol"), Lang::Plain);
        assert_eq!(
            highlight_line("cobol", "MOVE A TO B."),
            vec![SyntaxSpan {
                start: 0,
                end: 12,
                kind: SyntaxKind::Plain
            }]
        );
        assert!(highlight_line("rs", "").is_empty());
    }

    #[test]
    fn every_kind_names_its_theme_token() {
        let tokens: Vec<&str> = SyntaxKind::ALL.iter().map(|kind| kind.token()).collect();
        assert_eq!(
            tokens,
            [
                "syntax.keyword",
                "syntax.function",
                "syntax.number",
                "syntax.type",
                "syntax.string",
                "syntax.comment",
                "syntax.operator",
                "syntax.plain"
            ]
        );
    }

    #[test]
    fn multibyte_text_keeps_byte_ranges_on_char_boundaries() {
        let mut state = LineState::Normal;
        let line = "let 名前 = \"値\"; // 注釈";
        let spans = highlight_line_with_state(Lang::Rust, line, &mut state);
        for span in &spans {
            assert!(line.is_char_boundary(span.start) && line.is_char_boundary(span.end));
        }
        assert_eq!(spans.last().map(|s| &line[s.start..s.end]), Some("// 注釈"));
        assert_eq!(highlight_block(Lang::Rust, "/* a\nb */ c").len(), 2);
    }
}
