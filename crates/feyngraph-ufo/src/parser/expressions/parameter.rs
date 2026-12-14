use expression::Expression;
use util::{
    HashMap,
    parsing::{DiagnosticSink, Sep, Spanned, UnexpectedInput, diagnostic::DiagnosticContainer},
};

use super::lexer::{MathLex, Token};
use crate::{
    components::{ParameterAtom, ParameterExpression},
    parser::{
        diagnostic::UnclosedList,
        expressions::{consume_until_sep, expression, float, ident, int},
    },
};

pub(crate) enum RawParameterValue {
    ExternalReal(f64),
    ExternalComplex(num_complex::Complex<f64>),
    InternalReal(String),
    InternalComplex(String),
}

pub(crate) enum RawCTParameterValue {
    Finite(String),
    Expansion(HashMap<i64, String>),
}

pub fn parse_parameter(input: &str, name: &str) -> DiagnosticContainer<ParameterExpression> {
    let mut lex = MathLex::new(input);
    let mut sink = DiagnosticSink::new();
    let expr = expression(&mut lex, &mut sink, &parameter_atom);
    DiagnosticContainer::single(expr, sink, name, input)
}

pub(crate) fn parameter_atom<'s>(
    lex: &mut MathLex<'s>,
    sink: &mut DiagnosticSink,
) -> Option<Expression<ParameterAtom>> {
    match lex.peek_report("parameter atom", sink)?.inner {
        Ok(Token::Int(_)) => int(lex, sink).map(|i| Expression::IConst(i.inner)),
        Ok(Token::Float(_)) => float(lex, sink).map(|f| Expression::FConst(f.inner)),
        Ok(Token::Ident(_)) => {
            let first = ident(lex, sink);
            let mut second = None;
            let mut args = None;
            match lex.peek() {
                Some(Spanned { inner: Ok(Token::Dot), .. }) => {
                    let _ = lex.next();
                    second = ident(lex, sink);
                    if matches!(lex.peek(), Some(Spanned { inner: Ok(Token::LParen), .. })) {
                        args = function_arguments(lex, sink);
                    }
                }
                Some(Spanned { inner: Ok(Token::LParen), .. }) => {
                    args = function_arguments(lex, sink);
                }
                _ => (),
            }
            return match (first, second, args) {
                (Some(m), Some(f), Some(args)) => Some(Expression::Function {
                    module: Some(m.inner.to_owned()),
                    name: f.inner.to_owned(),
                    exprs: args,
                }),
                (Some(_), Some(c), None) => Some(Expression::Atom(ParameterAtom::Constant(c.inner.to_owned()))),
                (Some(f), None, Some(args)) => {
                    if f.inner == "complex" && args == vec![Expression::IConst(0), Expression::IConst(1)] {
                        return Some(Expression::Atom(ParameterAtom::I));
                    } else {
                        Some(Expression::Function {
                            module: None,
                            name: f.inner.to_owned(),
                            exprs: args,
                        })
                    }
                }
                (Some(p), None, None) => Some(Expression::Atom(ParameterAtom::Parameter(p.inner.to_owned()))),
                _ => None,
            };
        }
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected_list(
                &["integer", "float", "parameter atom", "function"],
                span,
            ));
            return None;
        }
    }
}

fn function_arguments<'s>(lex: &mut MathLex<'s>, sink: &mut DiagnosticSink) -> Option<Vec<Expression<ParameterAtom>>> {
    let start = lex.next().unwrap().span;
    let mut res = Vec::new();
    let mut success = true;
    loop {
        if lex.peek().is_none() {
            sink.push(UnclosedList::new(start, lex.span()));
            break;
        }
        match expression(lex, sink, &parameter_atom) {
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
    if success { Some(res) } else { None }
}

#[cfg(test)]
mod tests {
    use expression::Expression;

    use super::parse_parameter;
    use crate::components::ParameterAtom;

    #[test]
    fn parse_complex_parameter_test() {
        let input = "cmath.sqrt(MZ**2/2. + cmath.sqrt(MZ**4/4. - (aEW*cmath.pi*MZ**2)/(Gf*cmath.sqrt(2))))";
        let res = parse_parameter(input, "P1").get().unwrap();
        let reference = Expression::Function {
            module: Some("cmath".into()),
            name: "sqrt".into(),
            exprs: vec![Expression::Sum(vec![
                Expression::Product(vec![
                    Expression::FConst(0.5),
                    Expression::Power(
                        Box::new(Expression::Atom(ParameterAtom::Parameter("MZ".into()))),
                        Box::new(Expression::IConst(2)),
                    ),
                ]),
                Expression::Function {
                    module: Some("cmath".into()),
                    name: "sqrt".into(),
                    exprs: vec![Expression::Sum(vec![
                        Expression::Product(vec![
                            Expression::FConst(0.25),
                            Expression::Power(
                                Box::new(Expression::Atom(ParameterAtom::Parameter("MZ".into()))),
                                Box::new(Expression::IConst(4)),
                            ),
                        ]),
                        Expression::Product(vec![
                            Expression::IConst(-1),
                            Expression::Product(vec![
                                Expression::Atom(ParameterAtom::Parameter("aEW".into())),
                                Expression::Atom(ParameterAtom::Constant("pi".into())),
                                Expression::Power(
                                    Box::new(Expression::Atom(ParameterAtom::Parameter("MZ".into()))),
                                    Box::new(Expression::IConst(2)),
                                ),
                            ]),
                            Expression::Inverse(Box::new(Expression::Product(vec![
                                Expression::Atom(ParameterAtom::Parameter("Gf".into())),
                                Expression::Function {
                                    module: Some("cmath".into()),
                                    name: "sqrt".into(),
                                    exprs: vec![Expression::IConst(2)],
                                },
                            ]))),
                        ]),
                    ])],
                },
            ])],
        };
        println!("{res}");
        assert_eq!(res.normalize(), reference.normalize());
    }
}
