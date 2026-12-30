use expression::Expression;
use util::parsing::{DiagnosticSink, Spanned, UnexpectedInput, diagnostic::DiagnosticContainer};

use super::lexer::{MathLex, Token};
use crate::{
    components::{ColorAtom, ColorExpression},
    parser::{
        diagnostic::{InvalidAtomArgumentNumber, UnknownColorAtom},
        expressions::{atom, consume_until_sep, expression, float, int},
    },
};

pub fn parse_color(input: &str, name: &str) -> DiagnosticContainer<ColorExpression> {
    let mut lex = MathLex::new(input);
    let mut sink = DiagnosticSink::new();
    let expr = expression(&mut lex, &mut sink, &color_atom);
    DiagnosticContainer::single(expr, sink, name, input)
}

pub(crate) fn color_atom<'s>(lex: &mut MathLex<'s>, sink: &mut DiagnosticSink) -> Option<Expression<ColorAtom>> {
    match lex.peek_report("color atom", sink)?.inner {
        Ok(Token::Int(_)) => int(lex, sink).map(|i| Expression::IConst(i.inner)),
        Ok(Token::Float(_)) => float(lex, sink).map(|f| Expression::FConst(f.inner)),
        Ok(Token::Ident(_)) => match atom(lex, sink) {
            None => None,
            Some((head, args)) => match expexted_args(head.inner) {
                None => {
                    sink.push(UnknownColorAtom::new(head.inner, head.span));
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
            sink.push(UnexpectedInput::expected_list(&["integer", "float", "color atom"], span));
            return None;
        }
    }
}

fn expexted_args(head: &str) -> Option<usize> {
    match head {
        "Identity" => Some(2),
        "T" => Some(3),
        "f" => Some(3),
        "d" => Some(3),
        "Epsilon" => Some(3),
        "EpsilonBar" => Some(3),
        "T6" => Some(3),
        "K6" => Some(3),
        "K6Bar" => Some(3),
        _ => None,
    }
}

fn to_atom(head: &str, args: &Vec<Spanned<i64>>) -> ColorAtom {
    match head {
        "Identity" => ColorAtom::Identity(args[0].inner, args[1].inner),
        "T" => ColorAtom::T(args[0].inner, args[1].inner, args[2].inner),
        "f" => ColorAtom::f(args[0].inner, args[1].inner, args[2].inner),
        "d" => ColorAtom::d(args[0].inner, args[1].inner, args[2].inner),
        "Epsilon" => ColorAtom::Epsilon(args[0].inner, args[1].inner, args[2].inner),
        "EpsilonBar" => ColorAtom::EpsilonBar(args[0].inner, args[1].inner, args[2].inner),
        "T6" => ColorAtom::T6(args[0].inner, args[1].inner, args[2].inner),
        "K6" => ColorAtom::K6(args[0].inner, args[1].inner, args[2].inner),
        "K6Bar" => ColorAtom::K6Bar(args[0].inner, args[1].inner, args[2].inner),
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use expression::Expression;

    use super::parse_color;
    use crate::components::ColorAtom;

    #[test]
    fn parse_basic_color_test() {
        let input = "d(-1,1,4)*f(-1,2,3) + d(-1,2,3)*f(-1,1,4)";
        let res = parse_color(input, "test").get().unwrap();
        let expected = Expression::Sum(vec![
            Expression::Product(vec![
                Expression::Atom(ColorAtom::d(-1, 1, 4)),
                Expression::Atom(ColorAtom::f(-1, 2, 3)),
            ]),
            Expression::Product(vec![
                Expression::Atom(ColorAtom::d(-1, 2, 3)),
                Expression::Atom(ColorAtom::f(-1, 1, 4)),
            ]),
        ]);

        assert_eq!(res.normalize(), expected.normalize());
    }
}
