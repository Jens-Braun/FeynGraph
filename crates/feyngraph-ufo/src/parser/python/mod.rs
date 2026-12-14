use std::ops::Range;

use util::{
    HashMap,
    parsing::{DiagnosticSink, Spanned, diagnostic::DiagnosticContainer},
};

pub(crate) mod atom;
pub(crate) mod expression;
pub(crate) mod import;
pub(crate) mod lexer;
pub(crate) mod literal;
pub(crate) mod statement;

use atom::Atom;
use expression::Expr;
use import::Import;
use lexer::{Lexer, Token};
use literal::ident;
use statement::{Statement, statement};

use crate::parser::{diagnostic::ShadowedImport, python::expression::Call};

pub(crate) fn read_module(name: &str, content: &str) -> DiagnosticContainer<PyModule> {
    let mut lexer = Lexer::new(content);
    let mut sink = DiagnosticSink::new();
    DiagnosticContainer::single(module(&mut lexer, &mut sink), sink, name, content)
}

#[derive(Debug)]
pub(crate) struct PyModule {
    pub(super) imports: HashMap<String, (Range<usize>, Vec<String>)>,
    pub(super) locals: HashMap<String, Expr>,
}

impl PyModule {
    fn new() -> Self {
        Self {
            imports: HashMap::default(),
            locals: HashMap::default(),
        }
    }

    fn import(&mut self, import: Import, sink: &mut DiagnosticSink) {
        for (sym, (span, target)) in import.symbols {
            let mut target_path = import.module.clone();
            target_path.push(target);
            match self.imports.insert(sym.clone(), (span.clone(), target_path)) {
                None => (),
                Some((old, _)) => {
                    sink.push(ShadowedImport::new(sym, old, span));
                }
            }
        }
    }

    fn assign(&mut self, ident: String, value: Expr) {
        let value = match value {
            Expr::Atom(ref a) => match a {
                Atom::Ident(ident) => {
                    if let Some(Expr::Atom(repl)) = self.locals.get(&ident.inner) {
                        Expr::Atom(repl.clone())
                    } else {
                        value
                    }
                }
                _ => value,
            },
            Expr::Call(mut c) => {
                for arg in c.args.iter_mut().chain(c.kwargs.values_mut()) {
                    match arg {
                        Atom::Ident(ident) => {
                            if let Some(Expr::Atom(repl)) = self.locals.get(&ident.inner) {
                                *arg = repl.clone();
                            }
                        }
                        _ => (),
                    }
                }
                Expr::Call(c)
            }
        };
        self.locals.insert(ident, value);
    }

    pub(crate) fn constructors(&self, class: &str) -> impl Iterator<Item = (&str, &Call)> {
        self.locals.iter().filter_map(move |(k, v)| match v {
            Expr::Call(c) => {
                if (c.path.as_slice() == ["object_library"]
                    || (self.imports.contains_key(&c.ident)
                        && self.imports.get(&c.ident).unwrap().1.as_slice() == [".", "object_library", class])
                    || self.imports.iter().any(|(alias, (_, imp))| {
                        if Some(alias) == c.path.first() {
                            imp.iter()
                                .chain(c.path.iter().skip(1))
                                .zip([".", "object_library"].iter())
                                .all(|(x, y)| x == y)
                        } else {
                            false
                        }
                    }))
                    && c.ident == class
                {
                    Some((k.as_str(), c))
                } else {
                    None
                }
            }
            _ => None,
        })
    }
}

fn module<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<PyModule> {
    let mut module = PyModule::new();
    let mut success = true;
    while lex.peek_skip().is_some() {
        match statement(lex, sink) {
            Some(Statement::Imports(imports)) => {
                for imp in imports {
                    module.import(imp, sink);
                }
            }
            Some(Statement::Assignment(ident, value)) => module.assign(ident, value),
            Some(Statement::Pass) => (),
            None => {
                success = false;
            }
        }
    }
    if success { Some(module) } else { None }
}

fn dot_path<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Vec<Spanned<String>>> {
    let mut path = Vec::new();
    let mut success = true;
    if matches!(lex.peek_report_list(&["ident", "."], sink)?.inner, Ok(Token::Dot)) {
        let span = lex.next().unwrap().span;
        path.push(Spanned { inner: ".".to_owned(), span });
    };
    if matches!(lex.peek(), Some(Spanned { inner: Ok(Token::Ident(_)), .. })) {
        if let Some(root) = ident(lex, sink) {
            path.push(root.map(|s| s.to_owned()));
            while matches!(lex.peek(), Some(Spanned { inner: Ok(Token::Dot), .. })) {
                let _ = lex.next();
                if let Some(entry) = ident(lex, sink) {
                    path.push(entry.map(|s| s.to_owned()));
                } else {
                    success = false;
                }
            }
        } else {
            success = false;
        }
    }
    if success { Some(path) } else { None }
}

fn consume_line<'s>(lex: &mut Lexer<'s>) -> Range<usize> {
    let mut span = lex.span();
    match lex.peek() {
        None => return span,
        Some(t) => span = t.span.clone(),
    }
    while lex.peek().is_some() && !matches!(lex.peek(), Some(Spanned { inner: Ok(Token::Newline), .. })) {
        let t = lex.next().unwrap();
        span.end = t.span.end;
    }
    if lex.peek().is_some() {
        let t = lex.next().unwrap();
        span.end = t.span.end;
    }
    return span;
}

fn consume_until_sep<'s>(lex: &mut Lexer<'s>) -> Range<usize> {
    let mut span = lex.span();
    match lex.peek_skip() {
        None => return span,
        Some(t) => span = t.span.clone(),
    }
    while lex.peek_skip().is_some() && !lex.peek_sep() {
        let t = lex.next().unwrap();
        span.end = t.span.end;
    }
    return span;
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use util::parsing::DiagnosticSink;

    use crate::parser::python::{dot_path, lexer::Lexer, module};

    #[test]
    fn py_module_test() {
        let content = std::fs::read_to_string(
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/models/Standard_Model_UFO/__init__.py"),
        )
        .unwrap();
        let mut lex = Lexer::new(&content);
        let mut sink = DiagnosticSink::new();
        let m = module(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("basic_statement_test", &content).unwrap();
        assert!(m.is_some());
    }

    #[test]
    fn dot_path_test() {
        let inputs = [
            "module.symbol",
            "module.submodule.symbol",
            ".module.symbol",
            ".symbol",
            ".",
        ];
        let expected = [
            vec!["module".to_owned(), "symbol".to_owned()],
            vec!["module".to_owned(), "submodule".to_owned(), "symbol".to_owned()],
            vec![".".to_owned(), "module".to_owned(), "symbol".to_owned()],
            vec![".".to_owned(), "symbol".to_owned()],
            vec![".".to_owned()],
        ];
        for (input, exp) in inputs.into_iter().zip(expected.into_iter()) {
            let mut lex = Lexer::new(&input);
            let mut sink = DiagnosticSink::new();
            let m = dot_path(&mut lex, &mut sink);
            #[cfg(feature = "emit_test_reports")]
            sink.emit("basic_statement_test", &input).unwrap();
            assert_eq!(m.unwrap().into_iter().map(|s| s.inner).collect::<Vec<_>>(), exp);
        }
    }
}
