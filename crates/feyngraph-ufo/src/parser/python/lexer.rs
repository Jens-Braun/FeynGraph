use logos::Logos;
use util::parsing::{PSLexer, Sep, Skip};

pub(crate) type Lexer<'s> = PSLexer<'s, Token<'s>>;

fn trim_str<'s>(lex: &mut logos::Lexer<'s, Token<'s>>) -> Option<&'s str> {
    if lex.slice().starts_with(&['"', '\'']) {
        Some(&lex.slice()[1..lex.slice().len() - 1])
    } else {
        Some(&lex.slice()[2..lex.slice().len() - 1])
    }
}

#[derive(Debug, Clone, Logos)]
#[logos(skip r"[ \t]+")]
#[logos(skip(r"#.*\n", allow_greedy = true))]
pub(crate) enum Token<'s> {
    #[regex("[\n\r]+")]
    Newline,
    // ========== Python Literals ==========
    // Due to Rust `FromStr` not accepting '_', they are not accepted in the
    // numeric literals even though Python allows them
    #[token("True", |_| true)]
    #[token("False", |_| false)]
    Bool(bool),
    #[regex(r"[+-]?\d+", |lex| lex.slice().parse::<i64>().unwrap())]
    Int(i64),
    #[regex(
        r"[+-]?((\d+\.\d*([eE][+-]?\d+)?)|(\.\d+([eE][+-]?\d+)?)|(\d+[eE][+-]?\d+))",
        |lex| lex.slice().parse::<f64>().unwrap()
    )]
    Float(f64),
    #[regex(
        r"([+-]?((\d+\.\d*([eE][+-]?\d+)?)|(\.\d+([eE][+-]?\d+)?)|(\d+[eE][+-]?\d+)))[jJ]",
        |lex| lex.slice()[..lex.slice().len()-1].parse::<f64>().unwrap()
    )]
    Imaginary(f64),
    #[regex(r#"[brftu]?(("([^"]|\\")*")|('([^']|\\')*'))"#, trim_str)]
    String(&'s str),
    #[regex(r"[\p{XID_START}_]\p{XID_CONTINUE}*", priority = 1)]
    Ident(&'s str),

    // ========= Keywords for Imports and Exceptions ==========
    #[token("import")]
    Import,
    #[token("as")]
    As,
    #[token("from")]
    From,
    #[token("try")]
    Try,
    #[token("except")]
    Except,
    #[token("else")]
    Else,
    #[token("pass")]
    Pass,

    // ======== Characters ==========
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("[")]
    LBrack,
    #[token("]")]
    RBrack,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token(",")]
    Comma,
    #[token(".")]
    Dot,
    #[token("=")]
    Eq,
    #[token(":")]
    Colon,
    #[token("/")]
    Div,
}

impl<'s> Token<'s> {
    pub(crate) fn bool(self) -> bool {
        match self {
            Self::Bool(b) => return b,
            _ => unreachable!(),
        }
    }
    pub(crate) fn int(self) -> i64 {
        match self {
            Self::Int(i) => return i,
            _ => unreachable!(),
        }
    }
    pub(crate) fn float(self) -> f64 {
        match self {
            Self::Float(f) => return f,
            _ => unreachable!(),
        }
    }
    pub(crate) fn imaginary(self) -> f64 {
        match self {
            Self::Imaginary(i) => return i,
            _ => unreachable!(),
        }
    }
    pub(crate) fn ident(self) -> &'s str {
        match self {
            Self::Ident(s) => return s,
            _ => unreachable!(),
        }
    }
    pub(crate) fn str(self) -> &'s str {
        match self {
            Self::String(s) => return s,
            _ => unreachable!(),
        }
    }
}

impl<'s> Sep for Token<'s> {
    fn is_sep(&self) -> bool {
        match self {
            Self::LParen
            | Self::RParen
            | Self::LBrack
            | Self::RBrack
            | Self::LBrace
            | Self::RBrace
            | Self::Comma
            | Self::Dot
            | Self::Eq
            | Self::Colon
            | Self::Div
            | Self::Import
            | Self::As
            | Self::From
            | Self::Try
            | Self::Except
            | Self::Pass
            | Self::Newline => {
                return true;
            }
            _ => return false,
        }
    }
}

impl<'s> Skip for Token<'s> {
    fn skip(&self) -> bool {
        matches!(self, Self::Newline)
    }
}
