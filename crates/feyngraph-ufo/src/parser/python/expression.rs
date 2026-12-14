use std::ops::Range;

use util::{
    HashMap,
    parsing::{DiagnosticSink, Sep, Spanned, UnexpectedInput},
};

use crate::parser::python::dot_path;

use super::atom::{Atom, atom};
use super::consume_until_sep;
use super::lexer::{Lexer, Token};

#[derive(Debug, PartialEq, Clone)]
pub(crate) struct Call {
    pub(crate) path: Vec<String>,
    pub(crate) ident: String,
    pub(crate) span: Range<usize>,
    pub(crate) args: Vec<Atom>,
    pub(crate) kwargs: HashMap<String, Atom>,
}

#[derive(Debug, PartialEq, Clone)]
pub(crate) enum Expr {
    Atom(Atom),
    Call(Call),
}

pub(super) fn expression<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Expr> {
    match lex.peek_report_skip("expression", sink)?.inner {
        Ok(Token::Ident(_)) => {
            let path = dot_path(lex, sink);
            match lex.peek_skip() {
                Some(Spanned { inner: Ok(Token::LParen), .. }) => call_continue(lex, sink, path).map(|c| Expr::Call(c)),
                _ => path.map(|p| Expr::Atom(Atom::Path(p))),
            }
        }
        Ok(
            Token::Bool(_)
            | Token::Int(_)
            | Token::Float(_)
            | Token::Imaginary(_)
            | Token::String(_)
            | Token::LParen
            | Token::LBrack
            | Token::LBrace,
        ) => atom(lex, sink).map(|a| Expr::Atom(a)),
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("expression", span));
            None
        }
    }
}

fn call_continue<'s>(
    lex: &mut Lexer<'s>,
    sink: &mut DiagnosticSink,
    path: Option<Vec<Spanned<String>>>,
) -> Option<Call> {
    let mut args = Vec::new();
    let mut kwargs = HashMap::default();
    let mut success = true;
    match &lex.peek_report_skip("(", sink)?.inner {
        Ok(Token::LParen) => {
            let _ = lex.next();
            while lex.peek_skip().is_some() {
                if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::Newline), .. })) {
                    let _ = lex.next();
                    continue;
                }
                if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::RParen), .. })) {
                    let _ = lex.next();
                    break;
                }
                match atom(lex, sink) {
                    Some(Atom::Ident(k)) => {
                        if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::Eq), .. })) {
                            let _ = lex.next();
                            let value = atom(lex, sink);
                            if let Some(v) = value {
                                kwargs.insert(k.inner, v);
                            } else {
                                success = false;
                            }
                        } else {
                            args.push(Atom::Ident(k));
                        }
                    }
                    Some(v) => args.push(v),
                    None => success = false,
                }
                match lex.peek_report_skip(",", sink)?.tup() {
                    (_, Ok(Token::Comma)) => {
                        let _ = lex.next();
                    }
                    (_, Ok(Token::RParen)) => {
                        let _ = lex.next();
                        break;
                    }
                    (_, Ok(tok)) if tok.is_sep() => break,
                    _ => {
                        success = false;
                        let span = consume_until_sep(lex);
                        sink.push(UnexpectedInput::expected_list(&[",", ")"], span));
                    }
                }
            }
        }
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("(", span));
            return None;
        }
    }
    if success && let Some(mut path) = path {
        let ident = path.pop().unwrap();
        Some(Call {
            path: path.into_iter().map(|s| s.inner).collect(),
            span: ident.span,
            ident: ident.inner,
            args,
            kwargs,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use util::{
        HashMap,
        parsing::{DiagnosticSink, Spanned},
    };

    use crate::parser::python::{
        atom::Atom,
        expression::{Expr, expression},
        lexer::Lexer,
        literal::Literal,
    };

    #[test]
    fn basic_call_test() {
        let input = r#"Particle("u", "u~", 2, spin = 2, color = 3)"#;
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let call = expression(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("basic_call_test", input).unwrap();
        assert!(call.is_some());
        let call = call.unwrap();
        let call = match call {
            Expr::Call(c) => c,
            _ => panic!(),
        };
        assert!(call.path.is_empty());
        assert_eq!(call.ident, "Particle".to_owned());
        assert_eq!(
            call.args,
            vec![
                Atom::Literal(Spanned {
                    inner: Literal::String("u".to_owned()),
                    span: 0..0
                }),
                Atom::Literal(Spanned {
                    inner: Literal::String("u~".to_owned()),
                    span: 0..0
                }),
                Atom::Literal(Spanned {
                    inner: Literal::Int(2),
                    span: 0..0
                })
            ]
        );
        assert_eq!(
            call.kwargs,
            HashMap::from_iter([
                (
                    "spin".to_owned(),
                    Atom::Literal(Spanned {
                        inner: Literal::Int(2),
                        span: 0..0
                    })
                ),
                (
                    "color".to_owned(),
                    Atom::Literal(Spanned {
                        inner: Literal::Int(3),
                        span: 0..0
                    })
                )
            ])
        );
    }
}
