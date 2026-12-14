use logos::Logos;
use util::parsing::{PSLexer, Sep};

pub(crate) type MathLex<'a> = PSLexer<'a, Token<'a>>;

#[derive(Logos, Clone)]
#[logos(skip(r"[ \r\t\n]+"))]
#[logos(subpattern id_start = r"[a-zA-Z]")]
#[logos(subpattern id_continue = r"[a-zA-Z0-9_]")]
pub(crate) enum Token<'a> {
    #[regex(r"[+-]?\d+", |lex| lex.slice().parse::<i64>().unwrap())]
    Int(i64),
    #[regex(r"[+-]?((\d+\.\d*([eE][+-]?\d+)?)|(\.\d+([eE][+-]?\d+)?))", |lex| lex.slice().parse::<f64>().unwrap())]
    Float(f64),
    #[regex(r"(?&id_start)(?&id_continue)*")]
    Ident(&'a str),

    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token(",")]
    Comma,
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Mul,
    #[token("/")]
    Div,
    #[token("**")]
    Power,
    #[token(".")]
    Dot,
}

impl<'s> Token<'s> {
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

    pub(crate) fn ident(self) -> &'s str {
        match self {
            Self::Ident(s) => return s,
            _ => unreachable!(),
        }
    }
}

impl<'s> Sep for Token<'s> {
    fn is_sep(&self) -> bool {
        matches!(
            self,
            Self::Comma
                | Self::Dot
                | Self::LParen
                | Self::RParen
                | Self::Plus
                | Self::Minus
                | Self::Mul
                | Self::Div
                | Self::Power
        )
    }
}
