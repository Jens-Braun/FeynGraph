use util::parsing::{DiagnosticSink, InvalidFloat, InvalidInt, Spanned, UnexpectedInput, diagnostic::InvalidString};

use super::consume_until_sep;
use super::lexer::{Lexer, Token};
use crate::parser::diagnostic::{InvalidBool, InvalidIdent, InvalidImaginary};

#[derive(Debug, PartialEq, Clone)]
pub(crate) enum Literal {
    Bool(bool),
    Int(i64),
    Float(f64),
    Imaginary(f64),
    String(String),
}

pub(super) fn literal<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<Literal>> {
    match &lex.peek_report("literal", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("literal", span));
            None
        }
        Ok(t) => match t {
            Token::Bool(_) => bool(lex, sink).map(|b| b.map(|b| Literal::Bool(b))),
            Token::Int(_) | Token::Float(_) => real_numeric(lex, sink),
            Token::Imaginary(_) => imaginary(lex, sink).map(|i| i.map(|i| Literal::Imaginary(i))),
            Token::String(_) => string(lex, sink).map(|s| s.map(|s| Literal::String(s.to_owned()))),
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("literal", span));
                None
            }
        },
    }
}

pub(super) fn real_numeric<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<Literal>> {
    let numerator = match &lex.peek_report("numeric", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("numeric", span));
            None
        }
        Ok(t) => match t {
            Token::Int(_) => int(lex, sink).map(|i| i.map(|i| Literal::Int(i))),
            Token::Float(_) => float(lex, sink).map(|f| f.map(|f| Literal::Float(f))),
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("numeric", span));
                None
            }
        },
    };
    if matches!(lex.peek(), Some(Spanned { inner: Ok(Token::Div), .. })) {
        let _ = lex.next();
        let denominator = match &lex.peek_report("numeric", sink)?.inner {
            Err(_) => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("numeric", span));
                None
            }
            Ok(t) => match t {
                Token::Int(_) => int(lex, sink).map(|i| i.map(|i| Literal::Int(i))),
                Token::Float(_) => float(lex, sink).map(|f| f.map(|f| Literal::Float(f))),
                _ => {
                    let span = consume_until_sep(lex);
                    sink.push(UnexpectedInput::expected("numeric", span));
                    None
                }
            },
        };
        if let Some(numerator) = numerator
            && let Some(denominator) = denominator
        {
            let span = numerator.span.start..denominator.span.end;
            Some(Spanned {
                span,
                inner: Literal::Float(match (numerator.inner, denominator.inner) {
                    (Literal::Int(n), Literal::Int(d)) => n as f64 / d as f64,
                    (Literal::Int(n), Literal::Float(d)) => n as f64 / d,
                    (Literal::Float(n), Literal::Int(d)) => n / d as f64,
                    (Literal::Float(n), Literal::Float(d)) => n / d,
                    (_, _) => return None,
                }),
            })
        } else {
            None
        }
    } else {
        numerator
    }
}

pub(super) fn bool<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<bool>> {
    match &lex.peek_report("bool", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidBool::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Bool(_) => {
                let Spanned { span, inner: b } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned { span, inner: b.unwrap().bool() });
                } else {
                    return None;
                }
            }
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("bool", span));
                return None;
            }
        },
    }
}

pub(super) fn int<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<i64>> {
    match &lex.peek_report("integer", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidInt::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Int(_) => {
                let Spanned { span, inner: i } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned { span, inner: i.unwrap().int() });
                } else {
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

pub(super) fn float<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<f64>> {
    match &lex.peek_report("float", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidFloat::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Float(_) => {
                let Spanned { span, inner: f } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned {
                        span,
                        inner: f.unwrap().float(),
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

pub(super) fn imaginary<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<f64>> {
    match &lex.peek_report("imaginary", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidImaginary::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::Imaginary(_) => {
                let Spanned { span, inner: i } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned {
                        span,
                        inner: i.unwrap().imaginary(),
                    });
                } else {
                    return None;
                }
            }
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("imaginary", span));
                return None;
            }
        },
    }
}

pub(super) fn string<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<&'s str>> {
    match &lex.peek_report("string", sink)?.inner {
        Err(_) => {
            let span = consume_until_sep(lex);
            sink.push(InvalidString::new(span));
            return None;
        }
        Ok(t) => match t {
            Token::String(_) => {
                let Spanned { span, inner: s } = lex.next().unwrap();
                if lex.peek_sep() || lex.peek().is_none() {
                    return Some(Spanned { span, inner: s.unwrap().str() });
                } else {
                    return None;
                }
            }
            _ => {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("string", span));
                return None;
            }
        },
    }
}

pub(super) fn ident<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Spanned<&'s str>> {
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
                if lex.peek_sep() || matches!(lex.peek(), None | Some(Spanned { inner: Ok(Token::Eq), .. })) {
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

#[cfg(test)]
mod tests {
    use util::parsing::DiagnosticSink;

    use crate::parser::python::{
        lexer::Lexer,
        literal::{real_numeric, string},
    };

    #[test]
    fn mod_string_test() {
        let input = r#"r'\bar{u}'"#;
        let mut lex = Lexer::new(&input);
        let mut sink = DiagnosticSink::new();
        let s = string(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("mod_string_test", &input).unwrap();
        assert!(s.is_some());
    }

    #[test]
    fn ratio_test() {
        let input = "2/3";
        let mut lex = Lexer::new(&input);
        let mut sink = DiagnosticSink::new();
        let s = real_numeric(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("ratio_test", &input).unwrap();
        assert!(s.is_some());
    }
}
