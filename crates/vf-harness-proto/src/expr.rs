use std::cmp::Ordering;
use std::fmt;
use std::io::Write;

use serde_json::{Map, Number, Value};

const MAX_FUNCTION_ARGS: usize = 16;

/// Execution bounds enforced by both parser and evaluator to guarantee total termination.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EvalBudget {
    pub max_ops: usize,
    pub max_depth: usize,
    pub max_array_len: usize,
    pub max_string_len: usize,
}

impl Default for EvalBudget {
    fn default() -> Self {
        Self {
            max_ops: 4096,
            max_depth: 32,
            max_array_len: 2048,
            max_string_len: 16384,
        }
    }
}

/// Read-only evaluation inputs shared by server L0 rules and client `ViewSpec` rendering.
#[derive(Copy, Clone, Debug)]
pub struct EvalContext<'a> {
    pub doc: &'a Value,
    pub local: &'a Value,
    pub item: Option<&'a Value>,
}

/// Deterministic error returned when parsing or evaluating a bounded micro-expression fails.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EvalError {
    ParseError {
        pos: usize,
        message: String,
    },
    DepthExceeded {
        depth: usize,
        max: usize,
    },
    BudgetExceeded {
        ops: usize,
        max: usize,
    },
    TypeMismatch {
        expected: &'static str,
        found: &'static str,
    },
    UnknownRoot {
        name: String,
    },
    UnknownFunction {
        name: String,
    },
    ArityMismatch {
        name: String,
        expected: &'static str,
        got: usize,
    },
    DuplicateObjectKey(String),
    ArrayLimitExceeded {
        len: usize,
        max: usize,
    },
    StringLimitExceeded {
        len: usize,
        max: usize,
    },
}

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ParseError { pos, message } => {
                write!(f, "expression parse error at char {pos}: {message}")
            }
            Self::DepthExceeded { depth, max } => {
                write!(f, "expression depth {depth} exceeds limit {max}")
            }
            Self::BudgetExceeded { ops, max } => {
                write!(f, "expression operation count {ops} exceeds budget {max}")
            }
            Self::TypeMismatch { expected, found } => {
                write!(f, "type mismatch: expected {expected}, found {found}")
            }
            Self::UnknownRoot { name } => write!(f, "unknown expression root ${name}"),
            Self::UnknownFunction { name } => write!(f, "unknown expression function {name}"),
            Self::ArityMismatch {
                name,
                expected,
                got,
            } => write!(f, "function {name} expects {expected} args, got {got}"),
            Self::DuplicateObjectKey(key) => write!(f, "duplicate object key {key:?}"),
            Self::ArrayLimitExceeded { len, max } => {
                write!(f, "array length {len} exceeds limit {max}")
            }
            Self::StringLimitExceeded { len, max } => {
                write!(f, "string length {len} exceeds limit {max}")
            }
        }
    }
}

impl std::error::Error for EvalError {}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RootKind {
    Doc,
    Local,
    Item,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PathSegment {
    Field(String),
    Index(usize),
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Not,
    Neg,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TemplateSegment {
    Literal(String),
    Expr(Expr),
}

/// Compiled pure-function micro-expression AST.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Literal(Value),
    Template(Vec<TemplateSegment>),
    Path {
        root: RootKind,
        segments: Vec<PathSegment>,
    },
    Field {
        target: Box<Expr>,
        segment: PathSegment,
    },
    Unary {
        op: UnaryOp,
        expr: Box<Expr>,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        then_branch: Box<Expr>,
        else_branch: Box<Expr>,
    },
    Call {
        name: String,
        args: Vec<Expr>,
    },
}

#[derive(Clone, Debug, PartialEq)]
enum TokenKind {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Template(Vec<RawTemplatePart>),
    Root(RootKind),
    Ident(String),
    Dot,
    Comma,
    Question,
    Colon,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Bang,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Minus,
}

#[derive(Clone, Debug, PartialEq)]
enum RawTemplatePart {
    Literal(String),
    ExprSrc { pos: usize, src: String },
}

#[derive(Clone, Debug)]
struct Token {
    pos: usize,
    kind: TokenKind,
}

struct Lexer {
    chars: Vec<char>,
    pos: usize,
    budget: EvalBudget,
}

impl Lexer {
    fn new(src: &str, budget: EvalBudget) -> Result<Self, EvalError> {
        if src.len() > budget.max_string_len {
            return Err(EvalError::StringLimitExceeded {
                len: src.len(),
                max: budget.max_string_len,
            });
        }
        Ok(Self {
            chars: src.chars().collect(),
            pos: 0,
            budget,
        })
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<char> {
        self.chars.get(self.pos + 1).copied()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += 1;
        Some(ch)
    }

    fn tokenize(mut self) -> Result<Vec<Token>, EvalError> {
        let mut tokens = Vec::new();
        while let Some(ch) = self.peek() {
            if tokens.len() >= self.budget.max_ops {
                return Err(EvalError::BudgetExceeded {
                    ops: tokens.len() + 1,
                    max: self.budget.max_ops,
                });
            }
            if ch.is_ascii_whitespace() {
                self.advance();
                continue;
            }
            let start = self.pos;
            match ch {
                '.' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Dot,
                    });
                }
                ',' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Comma,
                    });
                }
                '?' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Question,
                    });
                }
                ':' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Colon,
                    });
                }
                '(' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::LParen,
                    });
                }
                ')' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::RParen,
                    });
                }
                '[' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::LBracket,
                    });
                }
                ']' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::RBracket,
                    });
                }
                '-' => {
                    self.advance();
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Minus,
                    });
                }
                '!' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::BangEq,
                        });
                    } else {
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::Bang,
                        });
                    }
                }
                '=' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::EqEq,
                        });
                    } else {
                        return Err(EvalError::ParseError {
                            pos: start,
                            message: "expected '=='".to_owned(),
                        });
                    }
                }
                '<' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::Le,
                        });
                    } else {
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::Lt,
                        });
                    }
                }
                '>' => {
                    self.advance();
                    if self.peek() == Some('=') {
                        self.advance();
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::Ge,
                        });
                    } else {
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::Gt,
                        });
                    }
                }
                '&' => {
                    self.advance();
                    if self.peek() == Some('&') {
                        self.advance();
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::AndAnd,
                        });
                    } else {
                        return Err(EvalError::ParseError {
                            pos: start,
                            message: "expected '&&'".to_owned(),
                        });
                    }
                }
                '|' => {
                    self.advance();
                    if self.peek() == Some('|') {
                        self.advance();
                        tokens.push(Token {
                            pos: start,
                            kind: TokenKind::OrOr,
                        });
                    } else {
                        return Err(EvalError::ParseError {
                            pos: start,
                            message: "expected '||'".to_owned(),
                        });
                    }
                }
                '"' | '\'' => {
                    let s = self.lex_quoted(ch)?;
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Str(s),
                    });
                }
                '`' => {
                    let parts = self.lex_backtick_template()?;
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Template(parts),
                    });
                }
                '$' => {
                    self.advance();
                    let name = self.lex_ident_str();
                    let root = match name.as_str() {
                        "doc" => RootKind::Doc,
                        "local" => RootKind::Local,
                        "item" => RootKind::Item,
                        _ => return Err(EvalError::UnknownRoot { name }),
                    };
                    tokens.push(Token {
                        pos: start,
                        kind: TokenKind::Root(root),
                    });
                }
                c if c.is_ascii_digit() => {
                    let kind = self.lex_number(start)?;
                    tokens.push(Token { pos: start, kind });
                }
                c if is_ident_start(c) => {
                    let ident = self.lex_ident_str();
                    let kind = match ident.as_str() {
                        "null" => TokenKind::Null,
                        "true" => TokenKind::Bool(true),
                        "false" => TokenKind::Bool(false),
                        _ => TokenKind::Ident(ident),
                    };
                    tokens.push(Token { pos: start, kind });
                }
                other => {
                    return Err(EvalError::ParseError {
                        pos: start,
                        message: format!("unexpected character '{other}'"),
                    });
                }
            }
        }
        Ok(tokens)
    }

    fn lex_ident_str(&mut self) -> String {
        let mut out = String::new();
        while let Some(ch) = self.peek() {
            if is_ident_continue(ch) {
                out.push(ch);
                self.advance();
            } else {
                break;
            }
        }
        out
    }

    fn lex_number(&mut self, start: usize) -> Result<TokenKind, EvalError> {
        let mut raw = String::new();
        let mut is_float = false;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                raw.push(ch);
                self.advance();
            } else if ch == '.' && !is_float && self.peek_next().is_some_and(|n| n.is_ascii_digit())
            {
                is_float = true;
                raw.push(ch);
                self.advance();
            } else {
                break;
            }
        }
        if is_float {
            let val: f64 = raw.parse().map_err(|_| EvalError::ParseError {
                pos: start,
                message: format!("invalid float literal '{raw}'"),
            })?;
            if !val.is_finite() {
                return Err(EvalError::ParseError {
                    pos: start,
                    message: "non-finite float literal".to_owned(),
                });
            }
            Ok(TokenKind::Float(val))
        } else {
            let val: i64 = raw.parse().map_err(|_| EvalError::ParseError {
                pos: start,
                message: format!("invalid integer literal '{raw}'"),
            })?;
            Ok(TokenKind::Int(val))
        }
    }

    fn lex_escape(&mut self, pos: usize) -> Result<char, EvalError> {
        let Some(esc) = self.advance() else {
            return Err(EvalError::ParseError {
                pos,
                message: "unterminated escape sequence".to_owned(),
            });
        };
        match esc {
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            '\\' => Ok('\\'),
            '"' => Ok('"'),
            '\'' => Ok('\''),
            '`' => Ok('`'),
            '$' => Ok('$'),
            other => Err(EvalError::ParseError {
                pos,
                message: format!("unsupported escape '\\{other}'"),
            }),
        }
    }

    fn lex_quoted(&mut self, quote: char) -> Result<String, EvalError> {
        let start = self.pos;
        self.advance();
        let mut out = String::new();
        while let Some(ch) = self.advance() {
            if ch == quote {
                return Ok(out);
            }
            if ch == '\\' {
                out.push(self.lex_escape(self.pos)?);
            } else {
                out.push(ch);
            }
            if out.len() > self.budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: out.len(),
                    max: self.budget.max_string_len,
                });
            }
        }
        Err(EvalError::ParseError {
            pos: start,
            message: "unterminated string literal".to_owned(),
        })
    }

    fn lex_backtick_template(&mut self) -> Result<Vec<RawTemplatePart>, EvalError> {
        let start = self.pos;
        self.advance();
        scan_template_parts(&self.chars, &mut self.pos, true, &self.budget).map_err(|err| match err
        {
            EvalError::ParseError { message, .. } if message == "unterminated template literal" => {
                EvalError::ParseError {
                    pos: start,
                    message,
                }
            }
            other => other,
        })
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ScanMode {
    BraceExpr { brace_depth: usize },
    BacktickTemplate,
    Quoted(char),
}

fn lex_escape_from_chars(chars: &[char], pos: &mut usize) -> Result<char, EvalError> {
    let err_pos = *pos;
    let Some(esc) = chars.get(*pos).copied() else {
        return Err(EvalError::ParseError {
            pos: err_pos,
            message: "unterminated escape sequence".to_owned(),
        });
    };
    *pos += 1;
    match esc {
        'n' => Ok('\n'),
        'r' => Ok('\r'),
        't' => Ok('\t'),
        '\\' => Ok('\\'),
        '"' => Ok('"'),
        '\'' => Ok('\''),
        '`' => Ok('`'),
        '$' => Ok('$'),
        other => Err(EvalError::ParseError {
            pos: err_pos,
            message: format!("unsupported escape '\\{other}'"),
        }),
    }
}

fn scan_template_parts(
    chars: &[char],
    pos: &mut usize,
    stop_at_backtick: bool,
    budget: &EvalBudget,
) -> Result<Vec<RawTemplatePart>, EvalError> {
    let start = *pos;
    let mut parts = Vec::new();
    let mut lit = String::new();
    while let Some(ch) = chars.get(*pos).copied() {
        *pos += 1;
        if stop_at_backtick && ch == '`' {
            if !lit.is_empty() {
                parts.push(RawTemplatePart::Literal(lit));
            }
            return Ok(parts);
        }
        if ch == '\\' {
            if stop_at_backtick {
                lit.push(lex_escape_from_chars(chars, pos)?);
            } else if let Some(next) = chars.get(*pos).copied()
                && (next == '$' || next == '\\')
            {
                lit.push(next);
                *pos += 1;
            } else {
                lit.push(ch);
            }
            if lit.len() > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: lit.len(),
                    max: budget.max_string_len,
                });
            }
            continue;
        }
        if ch == '$' && chars.get(*pos).copied() == Some('{') {
            *pos += 1;
            if !lit.is_empty() {
                parts.push(RawTemplatePart::Literal(std::mem::take(&mut lit)));
            }
            let expr_pos = *pos;
            let expr_src = scan_brace_expr_from_chars(chars, pos, budget)?;
            parts.push(RawTemplatePart::ExprSrc {
                pos: expr_pos,
                src: expr_src,
            });
            continue;
        }
        lit.push(ch);
        if lit.len() > budget.max_string_len {
            return Err(EvalError::StringLimitExceeded {
                len: lit.len(),
                max: budget.max_string_len,
            });
        }
    }
    if stop_at_backtick {
        return Err(EvalError::ParseError {
            pos: start,
            message: "unterminated template literal".to_owned(),
        });
    }
    if !lit.is_empty() {
        parts.push(RawTemplatePart::Literal(lit));
    }
    Ok(parts)
}

fn scan_brace_expr_from_chars(
    chars: &[char],
    pos: &mut usize,
    budget: &EvalBudget,
) -> Result<String, EvalError> {
    let start = *pos;
    let mut expr_src = String::new();
    let mut stack = vec![ScanMode::BraceExpr { brace_depth: 1 }];
    while let Some(ch) = chars.get(*pos).copied() {
        *pos += 1;
        let Some(top) = stack.last_mut() else {
            return Ok(expr_src);
        };
        match top {
            ScanMode::Quoted(q) => {
                let quote = *q;
                expr_src.push(ch);
                if ch == '\\' {
                    if let Some(next) = chars.get(*pos).copied() {
                        expr_src.push(next);
                        *pos += 1;
                    }
                } else if ch == quote {
                    stack.pop();
                }
            }
            ScanMode::BacktickTemplate => {
                if ch == '\\' {
                    expr_src.push(ch);
                    if let Some(next) = chars.get(*pos).copied() {
                        expr_src.push(next);
                        *pos += 1;
                    }
                } else if ch == '`' {
                    expr_src.push(ch);
                    stack.pop();
                } else if ch == '$' && chars.get(*pos).copied() == Some('{') {
                    *pos += 1;
                    expr_src.push_str("${");
                    stack.push(ScanMode::BraceExpr { brace_depth: 1 });
                    if stack.len() > budget.max_depth {
                        return Err(EvalError::DepthExceeded {
                            depth: stack.len(),
                            max: budget.max_depth,
                        });
                    }
                } else {
                    expr_src.push(ch);
                }
            }
            ScanMode::BraceExpr { brace_depth } => match ch {
                '"' | '\'' => {
                    expr_src.push(ch);
                    stack.push(ScanMode::Quoted(ch));
                    if stack.len() > budget.max_depth {
                        return Err(EvalError::DepthExceeded {
                            depth: stack.len(),
                            max: budget.max_depth,
                        });
                    }
                }
                '`' => {
                    expr_src.push(ch);
                    stack.push(ScanMode::BacktickTemplate);
                    if stack.len() > budget.max_depth {
                        return Err(EvalError::DepthExceeded {
                            depth: stack.len(),
                            max: budget.max_depth,
                        });
                    }
                }
                '{' => {
                    *brace_depth += 1;
                    if *brace_depth > budget.max_depth {
                        return Err(EvalError::DepthExceeded {
                            depth: *brace_depth,
                            max: budget.max_depth,
                        });
                    }
                    expr_src.push(ch);
                }
                '}' => {
                    *brace_depth -= 1;
                    if *brace_depth == 0 {
                        stack.pop();
                        if stack.is_empty() {
                            return Ok(expr_src);
                        }
                    }
                    expr_src.push(ch);
                }
                other => expr_src.push(other),
            },
        }
        if expr_src.len() > budget.max_string_len {
            return Err(EvalError::StringLimitExceeded {
                len: expr_src.len(),
                max: budget.max_string_len,
            });
        }
    }
    Err(EvalError::ParseError {
        pos: start,
        message: "unterminated template interpolation".to_owned(),
    })
}

fn is_ident_start(ch: char) -> bool {
    ch.is_ascii_alphabetic() || ch == '_'
}

fn is_ident_continue(ch: char) -> bool {
    ch.is_ascii_alphanumeric() || ch == '_' || ch == '-'
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    budget: EvalBudget,
}

impl Parser {
    fn new(tokens: Vec<Token>, budget: EvalBudget) -> Self {
        Self {
            tokens,
            pos: 0,
            budget,
        }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn advance(&mut self) -> Option<&Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn check_depth(&self, depth: usize) -> Result<(), EvalError> {
        if depth > self.budget.max_depth {
            return Err(EvalError::DepthExceeded {
                depth,
                max: self.budget.max_depth,
            });
        }
        Ok(())
    }

    fn parse_ternary(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let cond = self.parse_or(depth)?;
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Question)) {
            self.advance();
            let then_branch = self.parse_ternary(depth + 1)?;
            match self.advance() {
                Some(Token {
                    kind: TokenKind::Colon,
                    ..
                }) => {}
                Some(tok) => {
                    return Err(EvalError::ParseError {
                        pos: tok.pos,
                        message: "expected ':' in ternary expression".to_owned(),
                    });
                }
                None => {
                    return Err(EvalError::ParseError {
                        pos: 0,
                        message: "unexpected end of input before ':'".to_owned(),
                    });
                }
            }
            let else_branch = self.parse_ternary(depth + 1)?;
            Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_branch: Box::new(then_branch),
                else_branch: Box::new(else_branch),
            })
        } else {
            Ok(cond)
        }
    }

    fn parse_or(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let mut left = self.parse_and(depth)?;
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::OrOr)) {
            self.advance();
            let right = self.parse_and(depth)?;
            left = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_and(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let mut left = self.parse_equality(depth)?;
        while matches!(self.peek().map(|t| &t.kind), Some(TokenKind::AndAnd)) {
            self.advance();
            let right = self.parse_equality(depth)?;
            left = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_equality(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let mut left = self.parse_comparison(depth)?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::EqEq) => BinaryOp::Eq,
                Some(TokenKind::BangEq) => BinaryOp::Ne,
                _ => break,
            };
            self.advance();
            let right = self.parse_comparison(depth)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_comparison(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let mut left = self.parse_unary(depth)?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Lt) => BinaryOp::Lt,
                Some(TokenKind::Le) => BinaryOp::Le,
                Some(TokenKind::Gt) => BinaryOp::Gt,
                Some(TokenKind::Ge) => BinaryOp::Ge,
                _ => break,
            };
            self.advance();
            let right = self.parse_unary(depth)?;
            left = Expr::Binary {
                op,
                left: Box::new(left),
                right: Box::new(right),
            };
        }
        Ok(left)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        match self.peek().map(|t| &t.kind) {
            Some(TokenKind::Bang) => {
                self.advance();
                let inner = self.parse_unary(depth + 1)?;
                Ok(Expr::Unary {
                    op: UnaryOp::Not,
                    expr: Box::new(inner),
                })
            }
            Some(TokenKind::Minus) => {
                self.advance();
                let inner = self.parse_unary(depth + 1)?;
                Ok(Expr::Unary {
                    op: UnaryOp::Neg,
                    expr: Box::new(inner),
                })
            }
            _ => self.parse_postfix(depth),
        }
    }

    fn parse_postfix(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let mut expr = self.parse_primary(depth)?;
        loop {
            match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Dot) => {
                    self.advance();
                    let next_pos = self.peek().map_or(0, |t| t.pos);
                    let segment_or_method = match self.advance() {
                        Some(Token {
                            kind: TokenKind::Ident(name),
                            ..
                        }) => Ok((name.clone(), None)),
                        Some(Token {
                            kind: TokenKind::Int(idx),
                            pos,
                        }) if *idx >= 0 => {
                            let idx_usize =
                                usize::try_from(*idx).map_err(|_| EvalError::ParseError {
                                    pos: *pos,
                                    message: "index exceeds platform usize".to_owned(),
                                })?;
                            Ok((String::new(), Some(idx_usize)))
                        }
                        Some(tok) => Err(EvalError::ParseError {
                            pos: tok.pos,
                            message: "expected field name or non-negative index after '.'"
                                .to_owned(),
                        }),
                        None => Err(EvalError::ParseError {
                            pos: next_pos,
                            message: "expected field name after '.'".to_owned(),
                        }),
                    }?;

                    if let Some(idx) = segment_or_method.1 {
                        expr = push_segment(expr, PathSegment::Index(idx));
                    } else {
                        let name = segment_or_method.0;
                        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                            let mut args = vec![expr];
                            args.extend(self.parse_arg_list(depth + 1)?);
                            expr = Expr::Call { name, args };
                        } else {
                            expr = push_segment(expr, PathSegment::Field(name));
                        }
                    }
                }
                Some(TokenKind::LBracket) => {
                    self.advance();
                    let seg = match self.advance() {
                        Some(Token {
                            kind: TokenKind::Int(idx),
                            pos,
                        }) if *idx >= 0 => {
                            let idx_usize =
                                usize::try_from(*idx).map_err(|_| EvalError::ParseError {
                                    pos: *pos,
                                    message: "index exceeds platform usize".to_owned(),
                                })?;
                            PathSegment::Index(idx_usize)
                        }
                        Some(Token {
                            kind: TokenKind::Str(key),
                            ..
                        }) => PathSegment::Field(key.clone()),
                        Some(tok) => {
                            return Err(EvalError::ParseError {
                                pos: tok.pos,
                                message:
                                    "expected non-negative integer or string index inside '[]'"
                                        .to_owned(),
                            });
                        }
                        None => {
                            return Err(EvalError::ParseError {
                                pos: 0,
                                message: "unterminated '['".to_owned(),
                            });
                        }
                    };
                    match self.advance() {
                        Some(Token {
                            kind: TokenKind::RBracket,
                            ..
                        }) => {}
                        Some(tok) => {
                            return Err(EvalError::ParseError {
                                pos: tok.pos,
                                message: "expected ']'".to_owned(),
                            });
                        }
                        None => {
                            return Err(EvalError::ParseError {
                                pos: 0,
                                message: "unterminated '['".to_owned(),
                            });
                        }
                    }
                    expr = push_segment(expr, seg);
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self, depth: usize) -> Result<Expr, EvalError> {
        self.check_depth(depth)?;
        let Some(tok) = self.advance().cloned() else {
            return Err(EvalError::ParseError {
                pos: 0,
                message: "unexpected end of expression".to_owned(),
            });
        };
        match tok.kind {
            TokenKind::Null => Ok(Expr::Literal(Value::Null)),
            TokenKind::Bool(b) => Ok(Expr::Literal(Value::Bool(b))),
            TokenKind::Int(i) => Ok(Expr::Literal(Value::Number(Number::from(i)))),
            TokenKind::Float(v) => {
                let Some(num) = Number::from_f64(v) else {
                    return Err(EvalError::ParseError {
                        pos: tok.pos,
                        message: "non-finite float literal".to_owned(),
                    });
                };
                Ok(Expr::Literal(Value::Number(num)))
            }
            TokenKind::Str(s) => Ok(Expr::Literal(Value::String(s))),
            TokenKind::Template(raw_parts) => {
                let segments = compile_template_parts(raw_parts, &self.budget, depth + 1)?;
                Ok(Expr::Template(segments))
            }
            TokenKind::Root(root) => Ok(Expr::Path {
                root,
                segments: Vec::new(),
            }),
            TokenKind::Ident(name) => {
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    let args = self.parse_arg_list(depth + 1)?;
                    Ok(Expr::Call { name, args })
                } else {
                    Err(EvalError::ParseError {
                        pos: tok.pos,
                        message: format!(
                            "unexpected identifier '{name}' (paths must start with $doc, $local, or $item)"
                        ),
                    })
                }
            }
            TokenKind::LParen => {
                let inner = self.parse_ternary(depth + 1)?;
                match self.advance() {
                    Some(Token {
                        kind: TokenKind::RParen,
                        ..
                    }) => Ok(inner),
                    Some(other) => Err(EvalError::ParseError {
                        pos: other.pos,
                        message: "expected ')'".to_owned(),
                    }),
                    None => Err(EvalError::ParseError {
                        pos: tok.pos,
                        message: "unterminated '('".to_owned(),
                    }),
                }
            }
            _ => Err(EvalError::ParseError {
                pos: tok.pos,
                message: "expected literal, path, call, or parenthesized expression".to_owned(),
            }),
        }
    }

    fn parse_arg_list(&mut self, depth: usize) -> Result<Vec<Expr>, EvalError> {
        self.check_depth(depth)?;
        match self.advance() {
            Some(Token {
                kind: TokenKind::LParen,
                ..
            }) => {}
            Some(tok) => {
                return Err(EvalError::ParseError {
                    pos: tok.pos,
                    message: "expected '('".to_owned(),
                });
            }
            None => {
                return Err(EvalError::ParseError {
                    pos: 0,
                    message: "expected '('".to_owned(),
                });
            }
        }
        let mut args = Vec::new();
        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen)) {
            self.advance();
            return Ok(args);
        }
        loop {
            args.push(self.parse_ternary(depth + 1)?);
            if args.len() > MAX_FUNCTION_ARGS {
                return Err(EvalError::ParseError {
                    pos: self.peek().map_or(0, |t| t.pos),
                    message: format!("function call exceeds maximum {MAX_FUNCTION_ARGS} arguments"),
                });
            }
            match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Comma) => {
                    self.advance();
                    if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RParen)) {
                        self.advance();
                        break;
                    }
                }
                Some(TokenKind::RParen) => {
                    self.advance();
                    break;
                }
                Some(_) => {
                    let pos = self.peek().map_or(0, |t| t.pos);
                    return Err(EvalError::ParseError {
                        pos,
                        message: "expected ',' or ')' in argument list".to_owned(),
                    });
                }
                None => {
                    return Err(EvalError::ParseError {
                        pos: 0,
                        message: "unterminated argument list".to_owned(),
                    });
                }
            }
        }
        Ok(args)
    }
}

fn push_segment(expr: Expr, seg: PathSegment) -> Expr {
    match expr {
        Expr::Path { root, mut segments } => {
            segments.push(seg);
            Expr::Path { root, segments }
        }
        other => Expr::Field {
            target: Box::new(other),
            segment: seg,
        },
    }
}

fn parse_expr_with_depth(src: &str, budget: &EvalBudget, depth: usize) -> Result<Expr, EvalError> {
    if depth > budget.max_depth {
        return Err(EvalError::DepthExceeded {
            depth,
            max: budget.max_depth,
        });
    }
    let lexer = Lexer::new(src, *budget)?;
    let tokens = lexer.tokenize()?;
    if tokens.is_empty() {
        return Err(EvalError::ParseError {
            pos: 0,
            message: "empty expression".to_owned(),
        });
    }
    let mut parser = Parser::new(tokens, *budget);
    let expr = parser.parse_ternary(depth)?;
    if let Some(extra) = parser.peek() {
        return Err(EvalError::ParseError {
            pos: extra.pos,
            message: "unexpected trailing tokens".to_owned(),
        });
    }
    Ok(expr)
}

/// Parses an expression string into a reusable AST while enforcing depth and length limits.
pub fn parse_expr(src: &str, budget: &EvalBudget) -> Result<Expr, EvalError> {
    parse_expr_with_depth(src, budget, 1)
}

/// Parses and evaluates an expression string in one call.
pub fn eval_expr(
    src: &str,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
) -> Result<Value, EvalError> {
    let parsed = parse_expr(src, budget)?;
    eval_parsed(&parsed, ctx, budget)
}

/// Evaluates a pre-parsed expression AST under strict op-count and depth budgets.
pub fn eval_parsed(
    expr: &Expr,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
) -> Result<Value, EvalError> {
    let mut ops = 0;
    eval_inner(expr, ctx, budget, &mut ops, 1)
}

fn compile_template_parts(
    raw_parts: Vec<RawTemplatePart>,
    budget: &EvalBudget,
    depth: usize,
) -> Result<Vec<TemplateSegment>, EvalError> {
    let mut segments = Vec::with_capacity(raw_parts.len());
    for part in raw_parts {
        match part {
            RawTemplatePart::Literal(s) => segments.push(TemplateSegment::Literal(s)),
            RawTemplatePart::ExprSrc { pos, src } => {
                let parsed =
                    parse_expr_with_depth(&src, budget, depth).map_err(|err| match err {
                        EvalError::ParseError { message, .. } => {
                            EvalError::ParseError { pos, message }
                        }
                        other => other,
                    })?;
                segments.push(TemplateSegment::Expr(parsed));
            }
        }
    }
    Ok(segments)
}

/// Parses a template string containing `${expr}` interpolations into reusable segments.
pub fn parse_template(
    template: &str,
    budget: &EvalBudget,
) -> Result<Vec<TemplateSegment>, EvalError> {
    if template.len() > budget.max_string_len {
        return Err(EvalError::StringLimitExceeded {
            len: template.len(),
            max: budget.max_string_len,
        });
    }
    let chars: Vec<char> = template.chars().collect();
    let mut pos = 0;
    let raw_parts = scan_template_parts(&chars, &mut pos, false, budget)?;
    compile_template_parts(raw_parts, budget, 1)
}

/// Validates a template string and all embedded `${expr}` interpolations statically.
pub fn validate_template(template: &str, budget: &EvalBudget) -> Result<(), EvalError> {
    parse_template(template, budget).map(|_| ())
}

/// Evaluates a string template containing `${expr}` interpolations under a shared budget.
pub fn eval_template(
    template: &str,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
) -> Result<String, EvalError> {
    let segments = parse_template(template, budget)?;
    let mut ops = 0;
    eval_template_segments(&segments, ctx, budget, &mut ops, 1)
}

fn eval_template_segments(
    segments: &[TemplateSegment],
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
    ops: &mut usize,
    depth: usize,
) -> Result<String, EvalError> {
    let mut out = String::new();
    for seg in segments {
        match seg {
            TemplateSegment::Literal(s) => {
                let next_len = out.len().saturating_add(s.len());
                if next_len > budget.max_string_len {
                    return Err(EvalError::StringLimitExceeded {
                        len: next_len,
                        max: budget.max_string_len,
                    });
                }
                out.push_str(s);
            }
            TemplateSegment::Expr(inner) => {
                let val = eval_inner(inner, ctx, budget, ops, depth)?;
                append_formatted_value(&mut out, &val, budget)?;
            }
        }
    }
    Ok(out)
}

fn step(ops: &mut usize, budget: &EvalBudget) -> Result<(), EvalError> {
    *ops = ops.saturating_add(1);
    if *ops > budget.max_ops {
        return Err(EvalError::BudgetExceeded {
            ops: *ops,
            max: budget.max_ops,
        });
    }
    Ok(())
}

fn step_n(ops: &mut usize, n: usize, budget: &EvalBudget) -> Result<(), EvalError> {
    *ops = ops.saturating_add(n);
    if *ops > budget.max_ops {
        return Err(EvalError::BudgetExceeded {
            ops: *ops,
            max: budget.max_ops,
        });
    }
    Ok(())
}

fn eval_inner(
    expr: &Expr,
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
    ops: &mut usize,
    depth: usize,
) -> Result<Value, EvalError> {
    if depth > budget.max_depth {
        return Err(EvalError::DepthExceeded {
            depth,
            max: budget.max_depth,
        });
    }
    step(ops, budget)?;

    match expr {
        Expr::Literal(v) => Ok(v.clone()),
        Expr::Template(segments) => {
            let out = eval_template_segments(segments, ctx, budget, ops, depth + 1)?;
            Ok(Value::String(out))
        }
        Expr::Path { root, segments } => {
            let base = match root {
                RootKind::Doc => ctx.doc,
                RootKind::Local => ctx.local,
                RootKind::Item => ctx.item.unwrap_or(&Value::Null),
            };
            resolve_segments(base, segments, budget, ops)
        }
        Expr::Field { target, segment } => {
            let base = eval_inner(target, ctx, budget, ops, depth + 1)?;
            resolve_one_segment(&base, segment)
        }
        Expr::Unary { op, expr } => {
            let val = eval_inner(expr, ctx, budget, ops, depth + 1)?;
            match op {
                UnaryOp::Not => Ok(Value::Bool(!is_truthy(&val))),
                UnaryOp::Neg => negate_number(&val),
            }
        }
        Expr::Binary { op, left, right } => match op {
            BinaryOp::And => {
                let lhs = eval_inner(left, ctx, budget, ops, depth + 1)?;
                if !is_truthy(&lhs) {
                    return Ok(Value::Bool(false));
                }
                let rhs = eval_inner(right, ctx, budget, ops, depth + 1)?;
                Ok(Value::Bool(is_truthy(&rhs)))
            }
            BinaryOp::Or => {
                let lhs = eval_inner(left, ctx, budget, ops, depth + 1)?;
                if is_truthy(&lhs) {
                    return Ok(Value::Bool(true));
                }
                let rhs = eval_inner(right, ctx, budget, ops, depth + 1)?;
                Ok(Value::Bool(is_truthy(&rhs)))
            }
            BinaryOp::Eq => {
                let lhs = eval_inner(left, ctx, budget, ops, depth + 1)?;
                let rhs = eval_inner(right, ctx, budget, ops, depth + 1)?;
                Ok(Value::Bool(values_equal(
                    &lhs,
                    &rhs,
                    budget,
                    ops,
                    depth + 1,
                )?))
            }
            BinaryOp::Ne => {
                let lhs = eval_inner(left, ctx, budget, ops, depth + 1)?;
                let rhs = eval_inner(right, ctx, budget, ops, depth + 1)?;
                Ok(Value::Bool(!values_equal(
                    &lhs,
                    &rhs,
                    budget,
                    ops,
                    depth + 1,
                )?))
            }
            BinaryOp::Lt | BinaryOp::Le | BinaryOp::Gt | BinaryOp::Ge => {
                let lhs = eval_inner(left, ctx, budget, ops, depth + 1)?;
                let rhs = eval_inner(right, ctx, budget, ops, depth + 1)?;
                let ord = compare_ordered(&lhs, &rhs)?;
                let matched = matches!(
                    (op, ord),
                    (BinaryOp::Lt, Ordering::Less)
                        | (BinaryOp::Le, Ordering::Less | Ordering::Equal)
                        | (BinaryOp::Gt, Ordering::Greater)
                        | (BinaryOp::Ge, Ordering::Greater | Ordering::Equal)
                );
                Ok(Value::Bool(matched))
            }
        },
        Expr::Ternary {
            cond,
            then_branch,
            else_branch,
        } => {
            let cond_val = eval_inner(cond, ctx, budget, ops, depth + 1)?;
            if is_truthy(&cond_val) {
                eval_inner(then_branch, ctx, budget, ops, depth + 1)
            } else {
                eval_inner(else_branch, ctx, budget, ops, depth + 1)
            }
        }
        Expr::Call { name, args } => eval_call(name, args, ctx, budget, ops, depth),
    }
}

fn eval_call(
    name: &str,
    args: &[Expr],
    ctx: &EvalContext<'_>,
    budget: &EvalBudget,
    ops: &mut usize,
    depth: usize,
) -> Result<Value, EvalError> {
    match name {
        "concat" => {
            let mut out = Vec::new();
            for arg in args {
                let values = match eval_inner(arg, ctx, budget, ops, depth + 1)? {
                    Value::Null => continue,
                    Value::Array(values) => values,
                    other => return Err(EvalError::TypeMismatch { expected: "array or null", found: type_name(&other) }),
                };
                let len = out.len().saturating_add(values.len());
                if len > budget.max_array_len {
                    return Err(EvalError::ArrayLimitExceeded { len, max: budget.max_array_len });
                }
                step_n(ops, values.len(), budget)?;
                out.extend(values);
            }
            Ok(Value::Array(out))
        }
        "object" => {
            if args.len() > MAX_FUNCTION_ARGS || !args.len().is_multiple_of(2) {
                return Err(EvalError::ArityMismatch { name: name.into(), expected: "zero to four key and value pairs", got: args.len() });
            }
            let mut values = Map::new();
            for [key, value] in args.as_chunks::<2>().0 {
                let key = eval_inner(key, ctx, budget, ops, depth + 1)?;
                let Value::String(key) = key else {
                    return Err(EvalError::TypeMismatch { expected: "string", found: type_name(&key) });
                };
                if key.len() > budget.max_string_len {
                    return Err(EvalError::StringLimitExceeded { len: key.len(), max: budget.max_string_len });
                }
                if values.contains_key(&key) { return Err(EvalError::DuplicateObjectKey(key)); }
                values.insert(key, eval_inner(value, ctx, budget, ops, depth + 1)?);
            }
            Ok(Value::Object(values))
        }
        "len" => {
            let [arg] = args else {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "1",
                    got: args.len(),
                });
            };
            let val = eval_inner(arg, ctx, budget, ops, depth + 1)?;
            let len = match val {
                Value::Array(arr) => arr.len(),
                Value::String(s) => s.chars().count(),
                Value::Object(map) => map.len(),
                other => {
                    return Err(EvalError::TypeMismatch {
                        expected: "array, string, or object",
                        found: type_name(&other),
                    });
                }
            };
            let len_i64 = i64::try_from(len).unwrap_or(i64::MAX);
            Ok(Value::Number(Number::from(len_i64)))
        }
        "take" => {
            let [arr_expr, count_expr] = args else {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "2",
                    got: args.len(),
                });
            };
            let arr_val = eval_inner(arr_expr, ctx, budget, ops, depth + 1)?;
            let Value::Array(arr) = arr_val else {
                return Err(EvalError::TypeMismatch {
                    expected: "array",
                    found: type_name(&arr_val),
                });
            };
            if arr.len() > budget.max_array_len {
                return Err(EvalError::ArrayLimitExceeded {
                    len: arr.len(),
                    max: budget.max_array_len,
                });
            }
            let count_val = eval_inner(count_expr, ctx, budget, ops, depth + 1)?;
            let count = expect_int(&count_val)?;
            let keep = if count <= 0 {
                0
            } else {
                usize::try_from(count).unwrap_or(usize::MAX).min(arr.len())
            };
            step_n(ops, keep, budget)?;
            Ok(Value::Array(arr.into_iter().take(keep).collect()))
        }
        "filter" | "flat_map" => {
            let [arr_expr, pred_expr] = args else {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "2",
                    got: args.len(),
                });
            };
            let arr_val = eval_inner(arr_expr, ctx, budget, ops, depth + 1)?;
            let Value::Array(arr) = arr_val else {
                return Err(EvalError::TypeMismatch {
                    expected: "array",
                    found: type_name(&arr_val),
                });
            };
            if arr.len() > budget.max_array_len {
                return Err(EvalError::ArrayLimitExceeded {
                    len: arr.len(),
                    max: budget.max_array_len,
                });
            }
            let mut out = Vec::new();
            for item in arr {
                step(ops, budget)?;
                let item_ctx = EvalContext {
                    doc: ctx.doc,
                    local: ctx.local,
                    item: Some(&item),
                };
                let result = eval_inner(pred_expr, &item_ctx, budget, ops, depth + 1)?;
                if name == "filter" {
                    if is_truthy(&result) { out.push(item); }
                    continue;
                }
                match result {
                    Value::Array(mut values) => {
                        step_n(ops, values.len(), budget)?;
                        out.append(&mut values);
                    }
                    Value::Object(_) => out.push(result),
                    Value::Null => {}
                    other => return Err(EvalError::TypeMismatch {
                        expected: "array, object, or null",
                        found: type_name(&other),
                    }),
                }
                if out.len() > budget.max_array_len {
                    return Err(EvalError::ArrayLimitExceeded { len: out.len(), max: budget.max_array_len });
                }
            }
            Ok(Value::Array(out))
        }
        "sort" => {
            if args.is_empty() || args.len() > 3 {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "1..=3",
                    got: args.len(),
                });
            }
            let Some(arr_expr) = args.first() else {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "1..=3",
                    got: args.len(),
                });
            };
            let descending = match args.get(2) {
                Some(dir_expr) => {
                    let dir_val = eval_inner(dir_expr, ctx, budget, ops, depth + 1)?;
                    let Value::String(dir) = dir_val else {
                        return Err(EvalError::TypeMismatch {
                            expected: "string",
                            found: type_name(&dir_val),
                        });
                    };
                    match dir.as_str() {
                        "asc" => false,
                        "desc" => true,
                        _ => {
                            return Err(EvalError::TypeMismatch {
                                expected: "\"asc\" or \"desc\"",
                                found: "string",
                            });
                        }
                    }
                }
                None => false,
            };

            let arr_val = eval_inner(arr_expr, ctx, budget, ops, depth + 1)?;
            let Value::Array(arr) = arr_val else {
                return Err(EvalError::TypeMismatch {
                    expected: "array",
                    found: type_name(&arr_val),
                });
            };
            if arr.len() > budget.max_array_len {
                return Err(EvalError::ArrayLimitExceeded {
                    len: arr.len(),
                    max: budget.max_array_len,
                });
            }

            let mut keyed = Vec::with_capacity(arr.len());
            for (idx, item) in arr.into_iter().enumerate() {
                step(ops, budget)?;
                let key = match args.get(1) {
                    Some(key_expr) => {
                        let item_ctx = EvalContext {
                            doc: ctx.doc,
                            local: ctx.local,
                            item: Some(&item),
                        };
                        eval_inner(key_expr, &item_ctx, budget, ops, depth + 1)?
                    }
                    None => item.clone(),
                };
                keyed.push((key, idx, item));
            }

            let n = keyed.len();
            if n > 1 {
                let log2_ceil = (usize::BITS - (n - 1).leading_zeros()) as usize;
                step_n(ops, n.saturating_mul(log2_ceil), budget)?;
            }
            keyed.sort_by(|a, b| {
                let ord = compare_sort_keys(&a.0, &b.0);
                let ordered = if descending { ord.reverse() } else { ord };
                ordered.then_with(|| a.1.cmp(&b.1))
            });

            Ok(Value::Array(
                keyed.into_iter().map(|(_, _, item)| item).collect(),
            ))
        }
        "contains" | "starts_with" | "ends_with" => {
            let [hay_expr, needle_expr] = args else {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "2",
                    got: args.len(),
                });
            };
            let hay_val = eval_inner(hay_expr, ctx, budget, ops, depth + 1)?;
            let needle_val = eval_inner(needle_expr, ctx, budget, ops, depth + 1)?;
            let Value::String(hay) = hay_val else {
                return Err(EvalError::TypeMismatch {
                    expected: "string",
                    found: type_name(&hay_val),
                });
            };
            let Value::String(needle) = needle_val else {
                return Err(EvalError::TypeMismatch {
                    expected: "string",
                    found: type_name(&needle_val),
                });
            };
            if hay.len() > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: hay.len(),
                    max: budget.max_string_len,
                });
            }
            if needle.len() > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: needle.len(),
                    max: budget.max_string_len,
                });
            }
            step_n(ops, hay.len() / 64, budget)?;
            let matched = match name {
                "contains" => hay.contains(&needle),
                "starts_with" => hay.starts_with(&needle),
                _ => hay.ends_with(&needle),
            };
            Ok(Value::Bool(matched))
        }
        "lower" => {
            let [arg] = args else {
                return Err(EvalError::ArityMismatch {
                    name: name.to_owned(),
                    expected: "1",
                    got: args.len(),
                });
            };
            let val = eval_inner(arg, ctx, budget, ops, depth + 1)?;
            let Value::String(s) = val else {
                return Err(EvalError::TypeMismatch {
                    expected: "string",
                    found: type_name(&val),
                });
            };
            if s.len() > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: s.len(),
                    max: budget.max_string_len,
                });
            }
            step_n(ops, s.len() / 64, budget)?;
            let lowered = s.to_lowercase();
            if lowered.len() > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: lowered.len(),
                    max: budget.max_string_len,
                });
            }
            Ok(Value::String(lowered))
        }
        _ => Err(EvalError::UnknownFunction {
            name: name.to_owned(),
        }),
    }
}

fn resolve_segments(
    base: &Value,
    segments: &[PathSegment],
    budget: &EvalBudget,
    ops: &mut usize,
) -> Result<Value, EvalError> {
    let mut cur = base;
    for seg in segments {
        step(ops, budget)?;
        cur = match (cur, seg) {
            (Value::Object(map), PathSegment::Field(key)) => map.get(key).unwrap_or(&Value::Null),
            (Value::Array(arr), PathSegment::Index(idx)) => arr.get(*idx).unwrap_or(&Value::Null),
            _ => &Value::Null,
        };
    }
    Ok(cur.clone())
}

fn resolve_one_segment(base: &Value, seg: &PathSegment) -> Result<Value, EvalError> {
    let found = match (base, seg) {
        (Value::Object(map), PathSegment::Field(key)) => map.get(key).unwrap_or(&Value::Null),
        (Value::Array(arr), PathSegment::Index(idx)) => arr.get(*idx).unwrap_or(&Value::Null),
        _ => &Value::Null,
    };
    Ok(found.clone())
}

struct BoundedWriter {
    buf: Vec<u8>,
    max_bytes: usize,
}

impl Write for BoundedWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.max_bytes {
            return Err(std::io::Error::other("string limit exceeded"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn append_formatted_value(
    out: &mut String,
    val: &Value,
    budget: &EvalBudget,
) -> Result<(), EvalError> {
    match val {
        Value::Null => Ok(()),
        Value::Bool(b) => {
            let chunk = if *b { "true" } else { "false" };
            let next_len = out.len().saturating_add(chunk.len());
            if next_len > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: next_len,
                    max: budget.max_string_len,
                });
            }
            out.push_str(chunk);
            Ok(())
        }
        Value::Number(n) => {
            let chunk = n.to_string();
            let next_len = out.len().saturating_add(chunk.len());
            if next_len > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: next_len,
                    max: budget.max_string_len,
                });
            }
            out.push_str(&chunk);
            Ok(())
        }
        Value::String(s) => {
            let next_len = out.len().saturating_add(s.len());
            if next_len > budget.max_string_len {
                return Err(EvalError::StringLimitExceeded {
                    len: next_len,
                    max: budget.max_string_len,
                });
            }
            out.push_str(s);
            Ok(())
        }
        Value::Array(_) | Value::Object(_) => {
            let remaining = budget.max_string_len.saturating_sub(out.len());
            let mut writer = BoundedWriter {
                buf: Vec::new(),
                max_bytes: remaining,
            };
            if serde_json::to_writer(&mut writer, val).is_err() {
                return Err(EvalError::StringLimitExceeded {
                    len: budget.max_string_len.saturating_add(1),
                    max: budget.max_string_len,
                });
            }
            let Ok(chunk) = String::from_utf8(writer.buf) else {
                return Err(EvalError::StringLimitExceeded {
                    len: budget.max_string_len.saturating_add(1),
                    max: budget.max_string_len,
                });
            };
            out.push_str(&chunk);
            Ok(())
        }
    }
}

fn is_truthy(val: &Value) -> bool {
    match val {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else {
                n.as_f64().is_some_and(|f| f != 0.0 && !f.is_nan())
            }
        }
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn type_name(val: &Value) -> &'static str {
    match val {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn expect_int(val: &Value) -> Result<i64, EvalError> {
    let Value::Number(num) = val else {
        return Err(EvalError::TypeMismatch {
            expected: "integer",
            found: type_name(val),
        });
    };
    if let Some(i) = num.as_i64() {
        Ok(i)
    } else if let Some(u) = num.as_u64() {
        i64::try_from(u).map_err(|_| EvalError::TypeMismatch {
            expected: "i64 integer",
            found: "out-of-range u64",
        })
    } else {
        Err(EvalError::TypeMismatch {
            expected: "integer",
            found: "float",
        })
    }
}

fn negate_number(val: &Value) -> Result<Value, EvalError> {
    let Value::Number(num) = val else {
        return Err(EvalError::TypeMismatch {
            expected: "number",
            found: type_name(val),
        });
    };
    if let Some(i) = num.as_i64() {
        let negated = i.checked_neg().ok_or(EvalError::TypeMismatch {
            expected: "negatable i64",
            found: "i64::MIN",
        })?;
        Ok(Value::Number(Number::from(negated)))
    } else if let Some(f) = num.as_f64() {
        let Some(neg) = Number::from_f64(-f) else {
            return Err(EvalError::TypeMismatch {
                expected: "finite number",
                found: "non-finite float",
            });
        };
        Ok(Value::Number(neg))
    } else {
        Err(EvalError::TypeMismatch {
            expected: "i64 or f64",
            found: "out-of-range u64",
        })
    }
}

fn normalize_zero(f: f64) -> f64 {
    if f == 0.0 { 0.0 } else { f }
}

fn cmp_i64_f64(i: i64, f: f64) -> Ordering {
    let f = normalize_zero(f);
    if !f.is_finite() {
        return if f.is_nan() {
            Ordering::Less
        } else if f.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    const MIN_I64_F64: f64 = -9223372036854775808.0;
    const BOUND_POS_I64_F64: f64 = 9223372036854775808.0;
    if f < MIN_I64_F64 {
        return Ordering::Greater;
    }
    if f >= BOUND_POS_I64_F64 {
        return Ordering::Less;
    }
    let t = f.trunc() as i64;
    match i.cmp(&t) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            let frac = normalize_zero(f.fract());
            0.0_f64.total_cmp(&frac)
        }
    }
}

fn cmp_u64_f64(u: u64, f: f64) -> Ordering {
    let f = normalize_zero(f);
    if !f.is_finite() {
        return if f.is_nan() {
            Ordering::Less
        } else if f.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    const BOUND_POS_U64_F64: f64 = 18446744073709551616.0;
    if f < 0.0 {
        return Ordering::Greater;
    }
    if f >= BOUND_POS_U64_F64 {
        return Ordering::Less;
    }
    let t = f.trunc() as u64;
    match u.cmp(&t) {
        Ordering::Less => Ordering::Less,
        Ordering::Greater => Ordering::Greater,
        Ordering::Equal => {
            let frac = normalize_zero(f.fract());
            0.0_f64.total_cmp(&frac)
        }
    }
}

fn compare_numbers(a: &Number, b: &Number) -> Ordering {
    if let (Some(ia), Some(ib)) = (a.as_i64(), b.as_i64()) {
        return ia.cmp(&ib);
    }
    if let (Some(ua), Some(ub)) = (a.as_u64(), b.as_u64()) {
        return ua.cmp(&ub);
    }
    if let (Some(ia), Some(ub)) = (a.as_i64(), b.as_u64()) {
        return if ia < 0 {
            Ordering::Less
        } else {
            (ia as u64).cmp(&ub)
        };
    }
    if let (Some(ua), Some(ib)) = (a.as_u64(), b.as_i64()) {
        return if ib < 0 {
            Ordering::Greater
        } else {
            ua.cmp(&(ib as u64))
        };
    }
    match (a.as_i64(), a.as_u64(), b.as_i64(), b.as_u64()) {
        (Some(ia), _, None, None) => cmp_i64_f64(ia, b.as_f64().unwrap_or(0.0)),
        (_, Some(ua), None, None) => cmp_u64_f64(ua, b.as_f64().unwrap_or(0.0)),
        (None, None, Some(ib), _) => cmp_i64_f64(ib, a.as_f64().unwrap_or(0.0)).reverse(),
        (None, None, _, Some(ub)) => cmp_u64_f64(ub, a.as_f64().unwrap_or(0.0)).reverse(),
        _ => {
            let fa = normalize_zero(a.as_f64().unwrap_or(0.0));
            let fb = normalize_zero(b.as_f64().unwrap_or(0.0));
            fa.total_cmp(&fb)
        }
    }
}

fn numbers_equal(a: &Number, b: &Number) -> bool {
    if let (Some(fa), Some(fb)) = (a.as_f64(), b.as_f64())
        && (!fa.is_finite() || !fb.is_finite())
    {
        return false;
    }
    compare_numbers(a, b) == Ordering::Equal
}

fn values_equal(
    a: &Value,
    b: &Value,
    budget: &EvalBudget,
    ops: &mut usize,
    depth: usize,
) -> Result<bool, EvalError> {
    if depth > budget.max_depth {
        return Err(EvalError::DepthExceeded {
            depth,
            max: budget.max_depth,
        });
    }
    step(ops, budget)?;
    match (a, b) {
        (Value::Null, Value::Null) => Ok(true),
        (Value::Bool(x), Value::Bool(y)) => Ok(x == y),
        (Value::Number(x), Value::Number(y)) => Ok(numbers_equal(x, y)),
        (Value::String(x), Value::String(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            step_n(ops, x.len() / 64, budget)?;
            Ok(x == y)
        }
        (Value::Array(xs), Value::Array(ys)) => {
            if xs.len() != ys.len() {
                return Ok(false);
            }
            for (x, y) in xs.iter().zip(ys.iter()) {
                if !values_equal(x, y, budget, ops, depth + 1)? {
                    return Ok(false);
                }
            }
            Ok(true)
        }
        (Value::Object(mx), Value::Object(my)) => objects_equal(mx, my, budget, ops, depth),
        _ => Ok(false),
    }
}

fn objects_equal(
    mx: &Map<String, Value>,
    my: &Map<String, Value>,
    budget: &EvalBudget,
    ops: &mut usize,
    depth: usize,
) -> Result<bool, EvalError> {
    if mx.len() != my.len() {
        return Ok(false);
    }
    for (k, vx) in mx {
        let Some(vy) = my.get(k) else {
            return Ok(false);
        };
        if !values_equal(vx, vy, budget, ops, depth + 1)? {
            return Ok(false);
        }
    }
    Ok(true)
}

fn compare_ordered(a: &Value, b: &Value) -> Result<Ordering, EvalError> {
    match (a, b) {
        (Value::Number(na), Value::Number(nb)) => Ok(compare_numbers(na, nb)),
        (Value::String(sa), Value::String(sb)) => Ok(sa.cmp(sb)),
        (Value::Number(_), other) => Err(EvalError::TypeMismatch {
            expected: "number",
            found: type_name(other),
        }),
        (Value::String(_), other) => Err(EvalError::TypeMismatch {
            expected: "string",
            found: type_name(other),
        }),
        (other, _) => Err(EvalError::TypeMismatch {
            expected: "number or string",
            found: type_name(other),
        }),
    }
}

fn sort_rank(val: &Value) -> u8 {
    match val {
        Value::Null => 0,
        Value::Bool(_) => 1,
        Value::Number(_) => 2,
        Value::String(_) => 3,
        Value::Array(_) => 4,
        Value::Object(_) => 5,
    }
}

fn compare_sort_keys(a: &Value, b: &Value) -> Ordering {
    let rank_cmp = sort_rank(a).cmp(&sort_rank(b));
    if rank_cmp != Ordering::Equal {
        return rank_cmp;
    }
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        (Value::Number(x), Value::Number(y)) => compare_numbers(x, y),
        (Value::String(x), Value::String(y)) => x.cmp(y),
        _ => Ordering::Equal,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn must<T, E: fmt::Display>(res: Result<T, E>) -> T {
        match res {
            Ok(val) => val,
            Err(err) => panic!("unexpected error: {err}"),
        }
    }

    fn sample_doc() -> Value {
        json!({
            "cmd": "git commit -m 'wip'",
            "verified": false,
            "score": 92.5,
            "count": 3,
            "meta": { "branch": "main" },
            "cases": [
                { "name": "test_alpha", "status": "passed", "ms": 12 },
                { "name": "test_beta_slow", "status": "failed", "ms": 85 },
                { "name": "lint_check", "status": "failed", "ms": 40 }
            ]
        })
    }

    #[test]
    fn object_builds_typed_arguments_within_expression_bounds() {
        let doc = json!({"id": "lock.front", "rev": 3});
        let local = json!({"value": false});
        let ctx = EvalContext { doc: &doc, local: &local, item: None };
        let budget = EvalBudget::default();
        assert_eq!(eval_expr(r#"object("entity_id", $doc.id, "on", $local.value, "rev", $doc.rev)"#, &ctx, &budget),
            Ok(json!({"entity_id":"lock.front","on":false,"rev":3})));
        assert_eq!(eval_expr("object()", &ctx, &budget), Ok(json!({})));
        assert!(matches!(eval_expr(r#"object("id")"#, &ctx, &budget), Err(EvalError::ArityMismatch { .. })));
        assert!(matches!(eval_expr("object(3, true)", &ctx, &budget), Err(EvalError::TypeMismatch { .. })));
        assert_eq!(eval_expr(r#"object("id", 1, "id", 2)"#, &ctx, &budget), Err(EvalError::DuplicateObjectKey("id".into())));
        assert!(parse_expr(r#"object("a", 1, "b", 2, "c", 3, "d", 4, "e", 5, "f", 6, "g", 7, "h", 8)"#, &budget).is_ok());
        assert!(parse_expr(r#"object("a", 1, "b", 2, "c", 3, "d", 4, "e", 5, "f", 6, "g", 7, "h", 8, "i")"#, &budget).is_err());
        assert!(eval_expr(r#"object("id", $doc.id)"#, &ctx, &EvalBudget { max_ops: 2, ..budget }).is_err());
        assert!(eval_expr(r#"object("a", object("b", object()))"#, &ctx, &EvalBudget { max_depth: 2, ..budget }).is_err());
    }

    #[test]
    fn flat_map_binds_each_item_and_flattens_one_level_in_order() {
        let doc = json!({"rows": [{"parts":[{"track":1},[2]]},{"parts":{"track":3}},{"parts":null}]});
        let ctx = EvalContext { doc: &doc, local: &Value::Null, item: None };
        assert_eq!(eval_expr("flat_map($doc.rows, $item.parts)", &ctx, &EvalBudget::default()),
            Ok(json!([{"track":1}, [2], {"track":3}])));
    }

    #[test]
    fn flat_map_checks_shape_and_expansion_budget() {
        let doc = json!({"rows":[[1,2], [3,4]]});
        let ctx = EvalContext { doc: &doc, local: &Value::Null, item: None };
        let budget = EvalBudget { max_array_len: 3, ..EvalBudget::default() };
        assert_eq!(eval_expr("flat_map($doc.rows, $item)", &ctx, &budget),
            Err(EvalError::ArrayLimitExceeded { len: 4, max: 3 }));
        assert!(matches!(eval_expr("flat_map($doc.rows, 42)", &ctx, &budget), Err(EvalError::TypeMismatch { .. })));
    }

    #[test]
    fn concat_preserves_order_and_checks_array_budget() {
        let doc = json!({"a":[1,[2]],"b":[3],"left":vec![0; 1024],"right":vec![1; 1024]});
        let ctx = EvalContext { doc: &doc, local: &Value::Null, item: None };
        let budget = EvalBudget::default();
        assert_eq!(eval_expr("concat($doc.a, null, $doc.b, $doc.missing)", &ctx, &budget),
            Ok(json!([1, [2], 3])));
        assert_eq!(eval_expr("concat(null, null)", &ctx, &budget), Ok(json!([])));
        assert!(matches!(eval_expr("concat($doc.a, 1)", &ctx, &budget), Err(EvalError::TypeMismatch { .. })));
        let joined = eval_expr("concat($doc.left, $doc.right)", &ctx, &budget).unwrap();
        assert_eq!(joined.as_array().unwrap().len(), 2048);
        assert_eq!(eval_expr("concat($doc.left, $doc.right, $doc.b)", &ctx, &budget),
            Err(EvalError::ArrayLimitExceeded { len: 2049, max: 2048 }));
    }

    #[test]
    fn evaluates_paths_literals_comparisons_logic_and_ternary() {
        let doc = sample_doc();
        let local = json!({ "only_failed": true, "query": "beta", "threshold": 90 });
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let budget = EvalBudget::default();

        assert_eq!(eval_expr("null", &ctx, &budget), Ok(Value::Null));
        assert_eq!(eval_expr("true", &ctx, &budget), Ok(json!(true)));
        assert_eq!(eval_expr("-42", &ctx, &budget), Ok(json!(-42)));
        assert_eq!(eval_expr("3.5", &ctx, &budget), Ok(json!(3.5)));
        assert_eq!(
            eval_expr("$doc.meta.branch", &ctx, &budget),
            Ok(json!("main"))
        );
        assert_eq!(
            eval_expr("$doc.missing.deep", &ctx, &budget),
            Ok(Value::Null)
        );
        assert_eq!(
            eval_expr("$doc.cases[1].name", &ctx, &budget),
            Ok(json!("test_beta_slow"))
        );
        assert_eq!(
            eval_expr(
                "$doc.score >= $local.threshold && $doc.count == 3.0",
                &ctx,
                &budget
            ),
            Ok(json!(true))
        );
        assert_eq!(
            eval_expr(
                "contains($doc.cmd, \"git commit\") && !$doc.verified ? \"deny\" : \"allow\"",
                &ctx,
                &budget
            ),
            Ok(json!("deny"))
        );
        assert_eq!(
            eval_expr(
                "starts_with($doc.cmd, \"git\") && ends_with($doc.cmd, \"'\")",
                &ctx,
                &budget
            ),
            Ok(json!(true))
        );
    }

    #[test]
    fn short_circuit_avoids_type_error_on_skipped_branch() {
        let doc = json!({ "has_name": false, "name": 123 });
        let local = json!({});
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let budget = EvalBudget::default();

        assert_eq!(
            eval_expr("$doc.has_name && contains($doc.name, \"x\")", &ctx, &budget),
            Ok(json!(false))
        );
        assert_eq!(
            eval_expr(
                "!$doc.has_name || contains($doc.name, \"x\")",
                &ctx,
                &budget
            ),
            Ok(json!(true))
        );
        assert_eq!(
            eval_expr(
                "$doc.has_name ? contains($doc.name, \"x\") : \"none\"",
                &ctx,
                &budget
            ),
            Ok(json!("none"))
        );
    }

    #[test]
    fn evaluates_templates_and_bounded_array_pipeline() {
        let doc = sample_doc();
        let local = json!({ "query": "test_" });
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let budget = EvalBudget::default();

        let filtered = must(eval_expr(
            "take(sort(filter($doc.cases, $item.status == \"failed\" || contains($item.name, $local.query)), $item.ms, \"desc\"), 2)",
            &ctx,
            &budget,
        ));
        assert_eq!(
            filtered,
            json!([
                { "name": "test_beta_slow", "status": "failed", "ms": 85 },
                { "name": "lint_check", "status": "failed", "ms": 40 }
            ])
        );
        assert_eq!(
            eval_expr(
                "len(filter($doc.cases, $item.status == \"failed\"))",
                &ctx,
                &budget
            ),
            Ok(json!(2))
        );

        let msg = must(eval_template(
            "Branch ${$doc.meta.branch}: ${len($doc.cases)} cases (escaped \\${ok})",
            &ctx,
            &budget,
        ));
        assert_eq!(msg, "Branch main: 3 cases (escaped ${ok})");

        let backtick = must(eval_expr("`count=${$doc.count}`", &ctx, &budget));
        assert_eq!(backtick, json!("count=3"));
    }

    #[test]
    fn enforces_op_budget_and_depth_bounds() {
        let items: Vec<Value> = (0..100).map(|i| json!({ "v": i })).collect();
        let doc = json!({ "items": items });
        let local = json!({});
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let tight_ops = EvalBudget {
            max_ops: 25,
            max_depth: 16,
            max_array_len: 1000,
            max_string_len: 4096,
        };
        assert!(matches!(
            eval_expr("filter($doc.items, $item.v > 10)", &ctx, &tight_ops),
            Err(EvalError::BudgetExceeded { .. })
        ));

        let shallow = EvalBudget {
            max_ops: 4096,
            max_depth: 3,
            max_array_len: 1000,
            max_string_len: 4096,
        };
        assert!(matches!(
            eval_expr("((((true))))", &ctx, &shallow),
            Err(EvalError::DepthExceeded { .. })
        ));

        let small_arr = EvalBudget {
            max_ops: 4096,
            max_depth: 16,
            max_array_len: 10,
            max_string_len: 4096,
        };
        assert!(matches!(
            eval_expr("filter($doc.items, true)", &ctx, &small_arr),
            Err(EvalError::ArrayLimitExceeded { len: 100, max: 10 })
        ));

        let sort_tight = EvalBudget {
            max_ops: 250,
            max_depth: 16,
            max_array_len: 1000,
            max_string_len: 4096,
        };
        assert!(matches!(
            eval_expr("sort($doc.items, $item.v, \"desc\")", &ctx, &sort_tight),
            Err(EvalError::BudgetExceeded { .. })
        ));
    }

    #[test]
    fn linear_precedence_does_not_inflate_parser_depth() {
        let doc = sample_doc();
        let local = json!({ "query": "beta" });
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let moderate_depth = EvalBudget {
            max_ops: 4096,
            max_depth: 10,
            max_array_len: 2048,
            max_string_len: 16384,
        };
        let res = must(eval_expr(
            "take(sort(filter($doc.cases, $item.ms > 10 && $item.status == \"failed\"), $item.ms, \"desc\"), 1)",
            &ctx,
            &moderate_depth,
        ));
        assert_eq!(
            res,
            json!([{ "name": "test_beta_slow", "status": "failed", "ms": 85 }])
        );
    }

    #[test]
    fn exact_total_order_on_mixed_numbers_and_signed_zero() {
        let doc = json!({
            "mixed": [9_007_199_254_740_993_i64, 9_007_199_254_740_992.0_f64, 9_007_199_254_740_992_i64],
            "neg_zero": -0.0_f64,
            "pos_zero": 0.0_f64,
            "neg_int": -1_i64,
            "big_u64": u64::MAX
        });
        let local = json!({});
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let budget = EvalBudget::default();

        assert_eq!(
            eval_expr("$doc.neg_zero == $doc.pos_zero", &ctx, &budget),
            Ok(json!(true))
        );
        assert_eq!(
            eval_expr(
                "$doc.neg_zero <= $doc.pos_zero && $doc.neg_zero >= $doc.pos_zero",
                &ctx,
                &budget
            ),
            Ok(json!(true))
        );
        assert_eq!(
            eval_expr(
                "$doc.neg_int < $doc.big_u64 && $doc.big_u64 > $doc.neg_int",
                &ctx,
                &budget
            ),
            Ok(json!(true))
        );
        assert_eq!(
            eval_expr("$doc.mixed[0] == $doc.mixed[1]", &ctx, &budget),
            Ok(json!(false))
        );
        assert_eq!(
            eval_expr("$doc.mixed[0] > $doc.mixed[1]", &ctx, &budget),
            Ok(json!(true))
        );

        let sorted = must(eval_expr("sort($doc.mixed)", &ctx, &budget));
        assert_eq!(
            sorted,
            json!([
                9_007_199_254_740_992.0_f64,
                9_007_199_254_740_992_i64,
                9_007_199_254_740_993_i64
            ])
        );
    }

    #[test]
    fn nested_backtick_interpolation_and_bounded_template_serialization() {
        let big_list: Vec<Value> = (0..50).map(|i| json!({ "idx": i })).collect();
        let doc = json!({ "big": big_list, "expand": "İ" });
        let local = json!({});
        let ctx = EvalContext {
            doc: &doc,
            local: &local,
            item: None,
        };
        let budget = EvalBudget::default();

        let nested_expr = must(eval_expr("`${`a ${\"}\"}`}`", &ctx, &budget));
        assert_eq!(nested_expr, json!("a }"));

        let nested_tmpl = must(eval_template("${`a ${\"}\"}`}", &ctx, &budget));
        assert_eq!(nested_tmpl, "a }");

        let small_str = EvalBudget {
            max_ops: 4096,
            max_depth: 32,
            max_array_len: 2048,
            max_string_len: 32,
        };
        assert!(matches!(
            eval_template("${$doc.big}", &ctx, &small_str),
            Err(EvalError::StringLimitExceeded { .. })
        ));

        let tiny_lower = EvalBudget {
            max_ops: 4096,
            max_depth: 32,
            max_array_len: 2048,
            max_string_len: 2,
        };
        assert!(matches!(
            eval_expr("lower($doc.expand)", &ctx, &tiny_lower),
            Err(EvalError::StringLimitExceeded { .. })
        ));
    }
}
