use util::parsing::{DiagnosticSink, Spanned, UnexpectedInput};

use crate::parser::python::consume_line;

use super::consume_until_sep;
use super::expression::{Expr, expression};
use super::import::{Import, import};
use super::lexer::{Lexer, Token};
use super::literal::ident;

#[derive(Debug, PartialEq)]
pub(super) enum Statement {
    Imports(Vec<Import>),
    Assignment(String, Expr),
    Pass,
}

pub(super) fn statement<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Statement> {
    match lex.peek_report_skip("statement", sink)?.inner {
        Ok(Token::Ident(_)) => {
            let var = ident(lex, sink);
            match lex.peek_skip() {
                Some(Spanned { inner: Ok(Token::Eq), .. }) => {
                    let _ = lex.next();
                    let val = expression(lex, sink);
                    if let Some(var) = var
                        && let Some(val) = val
                    {
                        Some(Statement::Assignment(var.inner.to_owned(), val))
                    } else {
                        None
                    }
                }
                _ => {
                    let span = consume_until_sep(lex);
                    sink.push(UnexpectedInput::expected("=", span));
                    None
                }
            }
        }
        Ok(Token::Import | Token::From) => import(lex, sink).map(|i| Statement::Imports(i)),
        Ok(Token::Try | Token::Except | Token::Else) => {
            let _ = consume_line(lex);
            Some(Statement::Pass)
        }
        Ok(Token::Pass) => {
            let _ = lex.next();
            Some(Statement::Pass)
        }
        _ => {
            let span = consume_line(lex);
            sink.push(UnexpectedInput::expected("expression", span));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::expression::Expr;
    use super::statement;
    use crate::parser::python::{
        atom::Atom,
        expression::Call,
        lexer::{Lexer, Token},
        literal::Literal,
        statement::Statement::{self, Assignment},
    };
    use util::{
        HashMap,
        parsing::{DiagnosticSink, Spanned},
    };

    #[test]
    fn basic_statement_test() {
        let input = r#"var = f("val")"#;
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let ass = statement(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("basic_statement_test", input).unwrap();
        assert!(ass.is_some());
        let ass = ass.unwrap();
        let (var, val) = match ass {
            Statement::Assignment(var, val) => (var, val),
            _ => panic!(),
        };
        assert_eq!(&var, "var");
        match val {
            Expr::Call(c) => {
                assert_eq!(&c.ident, "f");
                assert_eq!(
                    c.args,
                    vec![Atom::Literal(Spanned {
                        inner: Literal::String("val".to_owned()),
                        span: 0..0
                    })]
                )
            }
            _ => panic!(),
        }
    }

    #[test]
    fn multi_statement_test() {
        let input = r#"import module as y, val
            var = f("val")
            var2 = g(var)"#;
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let mut statements = Vec::new();
        while lex.peek_skip().is_some() {
            statements.push(statement(&mut lex, &mut sink));
            if matches!(lex.peek_skip(), Some(Spanned { inner: Ok(Token::Newline), .. })) {
                let _ = lex.next();
            }
        }
        #[cfg(feature = "emit_test_reports")]
        sink.emit("basic_statement_test", input).unwrap();
        assert!(statements.iter().all(|s| s.is_some()));
        assert_eq!(
            statements[1].as_ref().unwrap(),
            &Assignment(
                "var".into(),
                Expr::Call(Call {
                    path: vec![],
                    span: 42..43,
                    ident: "f".into(),
                    args: vec![Atom::Literal(Spanned {
                        inner: Literal::String("val".into()),
                        span: 44..47
                    })],
                    kwargs: HashMap::default()
                })
            )
        );
        assert_eq!(
            statements[2].as_ref().unwrap(),
            &Assignment(
                "var2".into(),
                Expr::Call(Call {
                    path: vec![],
                    span: 70..71,
                    ident: "g".into(),
                    args: vec![Atom::Ident(Spanned {
                        inner: "var".into(),
                        span: 72..75
                    })],
                    kwargs: HashMap::default()
                })
            )
        );
    }
}
