use super::lexer::{Lexer, Token};
use super::literal::{Literal, literal};
use super::{consume_until_sep, dot_path};
use crate::parser::diagnostic::UnclosedList;
use std::ops::Range;
use util::parsing::{DiagnosticSink, Sep, Spanned, UnexpectedInput};

#[derive(Debug, PartialEq, Clone)]
pub(crate) enum Atom {
    Ident(Spanned<String>),
    Path(Vec<Spanned<String>>),
    Literal(Spanned<Literal>),
    List(Vec<Atom>),
    Tuple(Vec<Atom>),
    Dict(Vec<(Atom, Atom)>),
}

impl Atom {
    pub(crate) fn span(&self) -> Range<usize> {
        match self {
            Self::Ident(x) => x.span.clone(),
            Self::Literal(x) => x.span.clone(),
            Self::Path(v) => {
                let (start, end) = v
                    .iter()
                    .map(|v| (v.span.start, v.span.end))
                    .reduce(|(r11, r12), (r21, r22)| (r11.min(r21), r12.max(r22)))
                    .unwrap_or((0, 0));
                start..end
            }
            Self::List(v) | Self::Tuple(v) => {
                let (start, end) = v
                    .iter()
                    .map(|v| {
                        let span = v.span();
                        (span.start, span.end)
                    })
                    .reduce(|(r11, r12), (r21, r22)| (r11.min(r21), r12.max(r22)))
                    .unwrap_or((0, 0));
                start..end
            }
            Self::Dict(v) => {
                let (start, end) = v
                    .iter()
                    .map(|v| {
                        let span0 = v.0.span();
                        let span1 = v.1.span();
                        (span0.start.min(span1.start), span0.end.max(span1.end))
                    })
                    .reduce(|(r11, r12), (r21, r22)| (r11.min(r21), r12.max(r22)))
                    .unwrap_or((0, 0));
                start..end
            }
        }
    }
}

pub(super) fn atom<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Atom> {
    match lex.peek_report_skip("atom", sink)?.inner {
        Ok(Token::Dot | Token::Ident(_)) => dot_path(lex, sink).map(|mut path| {
            if path.len() == 1 {
                Atom::Ident(path.pop().unwrap().map(|s| s.to_owned()))
            } else {
                Atom::Path(path)
            }
        }),
        Ok(Token::Bool(_) | Token::Int(_) | Token::Float(_) | Token::Imaginary(_) | Token::String(_)) => {
            literal(lex, sink).map(|l| Atom::Literal(l))
        }
        Ok(Token::LParen) => tuple(lex, sink).map(|t| Atom::Tuple(t)),
        Ok(Token::LBrack) => list(lex, sink).map(|t| Atom::List(t)),
        Ok(Token::LBrace) => dict(lex, sink).map(|t| Atom::Dict(t)),
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("atom", span));
            None
        }
    }
}

fn dict<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Vec<(Atom, Atom)>> {
    match &lex.peek_report_skip("dict", sink)?.inner {
        Ok(Token::LBrace) => {
            let _ = lex.next();
            let mut res = Vec::new();
            let mut success = true;
            while lex.peek_skip().is_some() {
                if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::RBrace), .. })) {
                    let _ = lex.next();
                    break;
                }
                if let Some(key) = atom(lex, sink) {
                    match lex.peek_report_skip(":", sink)?.tup() {
                        (_, Ok(Token::Colon)) => {
                            let _ = lex.next();
                            if let Some(value) = atom(lex, sink) {
                                res.push((key, value));
                            } else {
                                success = false;
                            }
                        }
                        _ => {
                            success = false;
                            let span = consume_until_sep(lex);
                            sink.push(UnexpectedInput::expected(":", span));
                        }
                    }
                } else {
                    success = false;
                }
                match lex.peek_report_skip(",", sink)?.tup() {
                    (_, Ok(Token::Comma)) => {
                        let _ = lex.next();
                    }
                    (_, Ok(Token::RBrace)) => {
                        let _ = lex.next();
                        break;
                    }
                    (_, Ok(tok)) if tok.is_sep() => break,
                    _ => {
                        success = false;
                        let span = consume_until_sep(lex);
                        sink.push(UnexpectedInput::expected_list(&[",", "}"], span));
                    }
                }
            }
            if success {
                return Some(res);
            } else {
                return None;
            }
        }
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("dict", span));
            return None;
        }
    }
}

fn tuple<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Vec<Atom>> {
    match &lex.peek_report_skip("tuple", sink)?.inner {
        Ok(Token::LParen) => {
            let _ = lex.next();
            let mut res = Vec::new();
            let mut success = true;
            while lex.peek_skip().is_some() {
                if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::RParen), .. })) {
                    let _ = lex.next();
                    break;
                }
                match atom(lex, sink) {
                    Some(v) => {
                        res.push(v);
                    }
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
            if success {
                return Some(res);
            } else {
                return None;
            }
        }
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("tuple", span));
            return None;
        }
    }
}

fn list<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Vec<Atom>> {
    match &lex.peek_report_skip("list", sink)?.inner {
        Ok(Token::LBrack) => {
            let start = lex.next().unwrap().span;
            let mut res = Vec::new();
            let mut success = true;
            while lex.peek_skip().is_some() {
                if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::RBrack), .. })) {
                    let _ = lex.next();
                    break;
                }
                match atom(lex, sink) {
                    Some(v) => {
                        res.push(v);
                    }
                    None => success = false,
                }
                match lex.peek_report_skip(",", sink)?.tup() {
                    (_, Ok(Token::Comma)) => {
                        let _ = lex.next();
                    }
                    (span, Ok(Token::RParen)) => {
                        sink.push(UnclosedList::new(start, span));
                        break;
                    }
                    (_, Ok(Token::RBrack)) => {
                        let _ = lex.next();
                        break;
                    }
                    (_, Ok(tok)) if tok.is_sep() => break,
                    _ => {
                        success = false;
                        let span = consume_until_sep(lex);
                        sink.push(UnexpectedInput::expected_list(&[",", "]"], span));
                    }
                }
            }
            if success {
                return Some(res);
            } else {
                return None;
            }
        }
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected("list", span));
            return None;
        }
    }
}

#[cfg(test)]
mod tests {
    use util::parsing::DiagnosticSink;

    use crate::parser::python::{atom::atom, lexer::Lexer};

    #[test]
    fn complex_list_test() {
        let input = r#"[ 'f(-1,1,2)*f(3,4,-1)', 'f(-1,1,3)*f(2,4,-1)', 'f(-1,1,4)*f(2,3,-1)' ]"#;
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let call = atom(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("complex_list_test", input).unwrap();
        assert!(call.is_some());
    }
}
