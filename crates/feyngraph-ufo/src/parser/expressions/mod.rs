use std::ops::Range;

use crate::parser::diagnostic::{InvalidIdent, UnclosedList};
use expression::{Expression, ExpressionAtom};
use lexer::{MathLex, Token};
use util::parsing::{DiagnosticSink, InvalidFloat, InvalidInt, Sep, Spanned, UnexpectedInput};

mod color;
mod coupling;
mod lexer;
mod lorentz;
mod parameter;

pub use color::parse_color;
pub(crate) use coupling::RawCouplingValue;
pub use coupling::parse_coupling;
pub use lorentz::parse_lorentz;
pub use parameter::parse_parameter;
pub(crate) use parameter::{RawCTParameterValue, RawParameterValue};

pub(crate) fn expression<'s, T: ExpressionAtom>(
    lex: &mut MathLex<'s>,
    sink: &mut DiagnosticSink,
    atom: &impl Fn(&mut MathLex, &mut DiagnosticSink) -> Option<Expression<T>>,
) -> Option<Expression<T>> {
    expr_impl(lex, sink, atom, 0)
}

fn expr_impl<'s, T: ExpressionAtom>(
    lex: &mut MathLex<'s>,
    sink: &mut DiagnosticSink,
    atom: &impl Fn(&mut MathLex, &mut DiagnosticSink) -> Option<Expression<T>>,
    min_bp: usize,
) -> Option<Expression<T>> {
    let mut lhs = match lex.peek_report("expression", sink)?.tup() {
        (span, Err(_)) => {
            let _ = consume_atom(lex);
            sink.push(UnexpectedInput::expected_list(&["atomic", "operator"], span));
            None
        }
        (start, Ok(Token::LParen)) => {
            let _ = lex.next();
            let lhs = expr_impl(lex, sink, atom, 0);
            match lex.peek_report(")", sink)?.tup() {
                (_, Ok(Token::RParen)) => {
                    let _ = lex.next();
                }
                (span, _) => {
                    sink.push(UnclosedList::new(start, span));
                }
            }
            lhs
        }
        (_, Ok(tok)) if !tok.is_sep() => atom(lex, sink),
        (span, Ok(_)) => {
            let tok = lex.next().unwrap().inner.unwrap();
            match prefix(&tok) {
                None => {
                    sink.push(UnexpectedInput::expected_list(&["literal", "prefix operator"], span));
                    None
                }
                Some(bp) => {
                    let rhs = expr_impl(lex, sink, atom, bp);
                    match rhs {
                        None => None,
                        Some(rhs) => Some(fold_prefix(&tok, rhs)),
                    }
                }
            }
        }
    };

    loop {
        let (l_bp, r_bp) = match lex.peek() {
            None => break,
            Some(tok) => match tok.tup() {
                (span, Err(_)) => {
                    let _ = consume_atom(lex);
                    sink.push(UnexpectedInput::expected_list(&["+", "-", "*", "/", "**"], span));
                    lhs = None;
                    continue;
                }
                (_, Ok(Token::RParen | Token::Comma)) => break,
                (_, Ok(tok)) => match infix(tok) {
                    Some(bp) => bp,
                    None => {
                        let span = match tok {
                            tok if tok.is_sep() => lex.next().unwrap().span,
                            _ => consume_atom(lex),
                        };
                        lhs = None;
                        sink.push(UnexpectedInput::expected_list(&["+", "-", "*", "/", "**"], span));
                        continue;
                    }
                },
            },
        };
        if l_bp < min_bp {
            break;
        }
        let op = lex.next().unwrap().inner.unwrap();
        let rhs = match expr_impl(lex, sink, atom, r_bp) {
            Some(rhs) => rhs,
            None => {
                lhs = None;
                continue;
            }
        };
        lhs = lhs.map(|lhs| fold_infix(&op, lhs, rhs));
    }

    lhs
}

fn prefix<'s>(tok: &Token<'s>) -> Option<usize> {
    match tok {
        Token::Plus | Token::Minus => Some(7),
        _ => None,
    }
}

fn fold_prefix<'s, T: ExpressionAtom>(tok: &Token<'s>, expr: Expression<T>) -> Expression<T> {
    match tok {
        Token::Plus => expr,
        Token::Minus => -expr,
        _ => unreachable!(),
    }
}

fn infix<'s>(tok: &Token<'s>) -> Option<(usize, usize)> {
    match tok {
        Token::Plus | Token::Minus => Some((1, 2)),
        Token::Mul | Token::Div => Some((3, 4)),
        Token::Power => Some((6, 5)),
        _ => None,
    }
}

fn fold_infix<'s, T: ExpressionAtom>(tok: &Token<'s>, lhs: Expression<T>, rhs: Expression<T>) -> Expression<T> {
    match tok {
        Token::Plus => lhs + rhs,
        Token::Minus => lhs - rhs,
        Token::Mul => lhs * rhs,
        Token::Div => lhs / rhs,
        Token::Power => Expression::Power(Box::new(lhs), Box::new(rhs)),
        _ => unreachable!(),
    }
}

pub(crate) fn atom<'s>(
    lex: &mut MathLex<'s>,
    sink: &mut DiagnosticSink,
) -> Option<(Spanned<&'s str>, Option<Vec<Spanned<i64>>>)> {
    if lex.peek_report("atom", sink).is_some() {
        let head = ident(lex, sink);
        if let Some(head) = head {
            match lex.peek() {
                Some(Spanned { inner: Ok(Token::LParen), .. }) => {
                    let start = lex.next().unwrap().span;
                    let mut res = Vec::new();
                    let mut success = true;
                    loop {
                        if lex.peek().is_none() {
                            sink.push(UnclosedList::new(start, lex.span()));
                            break;
                        }
                        match int(lex, sink) {
                            Some(v) => res.push(v),
                            None => success = false,
                        }
                        match lex.peek_report("','", sink)?.tup() {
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
                                sink.push(UnexpectedInput::expected("','", span));
                            }
                        }
                    }
                    if success {
                        return Some((head, Some(res)));
                    } else {
                        return None;
                    }
                }
                _ => return Some((head, None)),
            }
        } else {
            let span = consume_until_sep(lex);
            let _ = consume_list(lex);
            sink.push(InvalidIdent::new(span));
            return None;
        }
    } else {
        let id_span = consume_until_sep(lex);
        sink.push(InvalidIdent::new(id_span));
        let _ = consume_list(lex);
        return None;
    }
}

pub(crate) fn int<'s>(lex: &mut MathLex<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<i64>> {
    match &lex.peek_report("integer", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidInt::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Int(_) => {
                let Spanned { span, inner } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned {
                        span,
                        inner: inner.unwrap().int(),
                    });
                } else {
                    let rest = consume_until_sep(lex);
                    sink.push(InvalidInt::new(span.start..rest.end));
                    return None;
                }
            }
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("integer", span));
                return None;
            }
        },
    }
}

pub(crate) fn float<'s>(lex: &mut MathLex<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<f64>> {
    match &lex.peek_report("float", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidFloat::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Float(_) => {
                let Spanned { span, inner } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned {
                        span,
                        inner: inner.unwrap().float(),
                    });
                } else {
                    return None;
                }
            }
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("float", span));
                return None;
            }
        },
    }
}

pub(crate) fn ident<'s>(lex: &mut MathLex<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<&'s str>> {
    match &lex.peek_report("ident", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidIdent::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Ident(_) => {
                let Spanned { span, inner } = lex.next().unwrap();
                let s = inner.unwrap().ident();
                if lex.peek_sep() {
                    return Some(Spanned { inner: s, span });
                } else {
                    return None;
                }
            }
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("ident", span));
                return None;
            }
        },
    }
}

pub(crate) fn consume_until_sep<'s>(lex: &mut MathLex<'s>) -> Range<usize> {
    let mut span = lex.span();
    match lex.peek() {
        None => return span,
        Some(t) => span = t.span.clone(),
    }
    while lex.peek().is_some() && !lex.peek_sep() {
        let t = lex.next().unwrap();
        span.end = t.span.end;
    }
    return span;
}

pub(crate) fn consume_atom<'s>(lex: &mut MathLex<'s>) -> Range<usize> {
    let mut span = lex.span();
    match lex.peek() {
        None => return span,
        Some(t) => span = t.span.clone(),
    }
    while let Some(tok) = lex.peek()
        && !matches!(
            tok.inner,
            Ok(Token::Plus | Token::Minus | Token::Mul | Token::Div | Token::Power | Token::RParen)
        )
    {
        let t = lex.next().unwrap();
        span.end = t.span.end;
    }
    return span;
}

pub(crate) fn consume_list<'s>(lex: &mut MathLex<'s>) -> Range<usize> {
    let mut span = lex.span();
    match lex.peek() {
        Some(Spanned { inner: Ok(Token::LParen), .. }) => {
            span = lex.next().unwrap().span;
        }
        _ => return span,
    }
    while let Some(t) = lex.peek()
        && !matches!(t.inner, Ok(Token::RParen))
    {
        let t = lex.next().unwrap();
        span.end = t.span.end;
    }
    match lex.peek() {
        None => return span,
        Some(_) => {
            span.end = lex.next().unwrap().span.end;
        }
    }
    return span;
}

#[cfg(test)]
mod tests {
    use util::parsing::DiagnosticSink;

    use super::{atom, float, int};
    use crate::parser::expressions::lexer::MathLex;

    #[test]
    fn parse_int_test() {
        assert_eq!(
            -1249931,
            int(&mut MathLex::new("-1249931"), &mut DiagnosticSink::new())
                .unwrap()
                .inner
        );
    }

    #[test]
    fn parse_int_error_test() {
        let mut sink = DiagnosticSink::new();
        assert_eq!(None, int(&mut MathLex::new("18xu"), &mut sink));
        #[cfg(feature = "emit_test_reports")]
        sink.emit("test", "18xu").unwrap();
    }

    #[test]
    fn parse_atom_argument_test() {
        let res = atom(&mut MathLex::new("test_atom(-5, 22, 7)"), &mut DiagnosticSink::new());
        let (head, args) = res.unwrap();
        assert_eq!(head.inner, "test_atom");
        let args = args.unwrap();
        assert_eq!(args, vec![-5i64, 22, 7]);
    }

    #[test]
    fn parse_atom_error_test() {
        let mut sink = DiagnosticSink::new();
        let input = "atom(2, -4, 1, x)";
        assert_eq!(None, atom(&mut MathLex::new(input), &mut sink));
        #[cfg(feature = "emit_test_reports")]
        sink.emit("test", input).unwrap();
    }

    #[test]
    fn parse_float_test() {
        assert_eq!(
            14.13e-2,
            float(&mut MathLex::new("14.13e-2"), &mut DiagnosticSink::new())
                .unwrap()
                .inner
        );
    }
}
