use expression::Expression;
use util::parsing::{DiagnosticSink, Spanned, UnexpectedInput, diagnostic::DiagnosticContainer};

use super::lexer::{MathLex, Token};
use crate::{
    components::{LorentzAtom, LorentzExpression},
    parser::{
        diagnostic::{InvalidAtomArgumentNumber, UnknownLorentzAtom},
        expressions::{atom, consume_until_sep, expression, float, int},
    },
};

pub fn parse_lorentz(input: &str, name: &str) -> DiagnosticContainer<LorentzExpression> {
    let mut lex = MathLex::new(input);
    let mut sink = DiagnosticSink::new();
    let expr = expression(&mut lex, &mut sink, &lorentz_atom);
    DiagnosticContainer::single(expr, sink, name, input)
}

pub(crate) fn lorentz_atom<'s>(lex: &mut MathLex<'s>, sink: &mut DiagnosticSink) -> Option<Expression<LorentzAtom>> {
    match lex.peek_report("lorentz atom", sink)?.inner {
        Ok(Token::Int(_)) => int(lex, sink).map(|i| Expression::IConst(i.inner)),
        Ok(Token::Float(_)) => float(lex, sink).map(|f| Expression::FConst(f.inner)),
        Ok(Token::Ident(_)) => match atom(lex, sink) {
            None => None,
            Some((head, args)) => match expexted_args(head.inner) {
                None => {
                    sink.push(UnknownLorentzAtom::new(head.inner, head.span));
                    return None;
                }
                Some(n) => match args {
                    None => {
                        sink.push(InvalidAtomArgumentNumber::new(head.inner, n, 0, head.span));
                        return None;
                    }
                    Some(args) => match args.len() {
                        m if n == m => {
                            return Some(Expression::Atom(to_atom(head.inner, &args)));
                        }
                        m if m < n => {
                            sink.push(InvalidAtomArgumentNumber::new(
                                head.inner,
                                n,
                                m,
                                args.last().unwrap().span.clone(),
                            ));
                            return None;
                        }
                        m => {
                            let span = args[n].span.start..args.last().unwrap().span.end;
                            sink.push(InvalidAtomArgumentNumber::new(head.inner, n, m, span));
                            return None;
                        }
                    },
                },
            },
        },
        _ => {
            let span = consume_until_sep(lex);
            sink.push(UnexpectedInput::expected_list(&["integer", "float", "lorentz atom"], span));
            return None;
        }
    }
}

fn expexted_args(head: &str) -> Option<usize> {
    match head {
        "Identity" => Some(2),
        "IdentityL" => Some(2),
        "Gamma" => Some(3),
        "Gamma5" => Some(2),
        "ProjM" => Some(2),
        "ProjP" => Some(2),
        "Sigma" => Some(4),
        "C" => Some(2),
        "Metric" => Some(2),
        "P" => Some(2),
        "Epsilon" => Some(4),
        _ => None,
    }
}

fn to_atom(head: &str, args: &Vec<Spanned<i64>>) -> LorentzAtom {
    match head {
        "Identity" => LorentzAtom::Identity(args[0].inner, args[1].inner),
        "IdentityL" => LorentzAtom::IdentityL(args[0].inner, args[1].inner),
        "Gamma" => LorentzAtom::Gamma(args[0].inner, args[1].inner, args[2].inner),
        "Gamma5" => LorentzAtom::Gamma5(args[0].inner, args[1].inner),
        "ProjM" => LorentzAtom::ProjM(args[0].inner, args[1].inner),
        "ProjP" => LorentzAtom::ProjP(args[0].inner, args[1].inner),
        "Sigma" => LorentzAtom::Sigma(args[0].inner, args[1].inner, args[2].inner, args[3].inner),
        "C" => LorentzAtom::C(args[0].inner, args[1].inner),
        "Metric" => LorentzAtom::Metric(args[0].inner, args[1].inner),
        "P" => LorentzAtom::P(args[0].inner, args[1].inner),
        "Epsilon" => LorentzAtom::Epsilon(args[0].inner, args[1].inner, args[2].inner, args[3].inner),
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use expression::Expression;

    use super::parse_lorentz;
    use crate::components::LorentzAtom;

    #[test]
    fn parse_basic_lorentz_test() {
        let input = "P(-1,1)*Gamma(-1,2,-2)*ProjM(-2,1)";
        let res = parse_lorentz(input, "test").get().unwrap();
        let expected = Expression::Product(vec![
            Expression::Atom(LorentzAtom::P(-1, 1)),
            Expression::Atom(LorentzAtom::Gamma(-1, 2, -2)),
            Expression::Atom(LorentzAtom::ProjM(-2, 1)),
        ]);
        assert_eq!(res, expected);
    }

    #[test]
    fn parse_basic_lorentz_error_test() {
        let input = "P(-1,1)*Gamma(-1,k,-2) + ProM(-2,1)";
        let res = parse_lorentz(input, "test");
        assert!(!res.is_some());
        #[cfg(feature = "emit_test_reports")]
        res.emit().unwrap();
    }

    #[test]
    fn parse_complex_lorentz_test() {
        let input = "P(-1,1) * -Gamma(-1,2,-2) - -ProjM(-2,1) * - ProjP(-2, 1)";
        let res = parse_lorentz(input, "test").get().unwrap();
        let expected = -Expression::Sum(vec![
            Expression::Product(vec![
                Expression::Atom(LorentzAtom::P(-1, 1)),
                Expression::Atom(LorentzAtom::Gamma(-1, 2, -2)),
            ]),
            Expression::Product(vec![
                Expression::Atom(LorentzAtom::ProjM(-2, 1)),
                Expression::Atom(LorentzAtom::ProjP(-2, 1)),
            ]),
        ]);
        assert_eq!(res.normalize(), expected.normalize());
    }

    #[test]
    fn parse_complex_lorentz_2_test() {
        let input = "-(P(-1,3,-3,-3)*Gamma(-1,2,-3)*Gamma(3,-3,-2)*ProjM(-2,1)) + P(-1,3)*Gamma(-1,-3,-2)*#Gamma(3,2,-3)*ProjM(-2,1)";
        let res = parse_lorentz(input, "test");
        assert!(!res.is_some());
        #[cfg(feature = "emit_test_reports")]
        res.emit().unwrap();
    }
}
