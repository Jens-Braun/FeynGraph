use std::ops::Range;

use util::{
    HashMap,
    parsing::{DiagnosticSink, Sep, Spanned, UnexpectedInput},
};

use crate::parser::diagnostic::ShadowedImport;

use super::dot_path;
use super::lexer::{Lexer, Token};
use super::literal::ident;
use super::{consume_line, consume_until_sep};

#[derive(Debug, Clone, PartialEq)]
pub(super) struct Import {
    pub(super) module: Vec<String>,
    pub(super) symbols: HashMap<String, (Range<usize>, String)>,
}

pub(super) fn import<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Vec<Import>> {
    match lex.peek_report_list(&["import", "from"], sink)?.inner {
        Ok(Token::Import) => {
            let _ = lex.next();
            if let Some(imps) = import_as_list(lex, sink) {
                return Some(fold_imports(None, imps, sink));
            } else {
                return None;
            }
        }
        Ok(Token::From) => {
            let _ = lex.next();
            let module = dot_path(lex, sink);
            if matches!(lex.peek_report("import", sink)?.inner, Ok(Token::Import)) {
                let _ = lex.next();
                if let Some(imps) = import_as_list(lex, sink)
                    && let Some(module) = module
                {
                    return Some(fold_imports(Some(module.into_iter().map(|s| s.inner).collect()), imps, sink));
                } else {
                    return None;
                }
            } else {
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected("import", span));
                return None;
            }
        }
        _ => {
            let span = consume_line(lex);
            sink.push(UnexpectedInput::expected("import statement", span));
            return None;
        }
    }
}

fn fold_imports(
    module: Option<Vec<String>>,
    imports: Vec<(Vec<String>, Spanned<String>)>,
    sink: &mut DiagnosticSink,
) -> Vec<Import> {
    let mut res: Vec<Import> = Vec::new();
    for (mut path, alias) in imports {
        let sym = path.pop().unwrap();
        if let Some(imp) = res.iter_mut().find(|imp| imp.module == path) {
            match imp.symbols.insert(alias.inner.clone(), (alias.span.clone(), sym)) {
                None => (),
                Some((span, _)) => {
                    sink.push(ShadowedImport::new(&alias.inner, span, alias.span));
                }
            }
        } else {
            res.push(Import {
                module: path,
                symbols: HashMap::from_iter([(alias.inner, (alias.span, sym))].into_iter()),
            });
        }
    }
    if let Some(module) = module {
        res.iter_mut().for_each(|imp| {
            imp.module.splice(0..0, module.clone());
        });
    }
    res
}

fn import_as_list<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<Vec<(Vec<String>, Spanned<String>)>> {
    let mut success = true;
    let mut res = Vec::new();
    while lex.peek().is_some() {
        match import_as(lex, sink) {
            Some(v) => {
                res.push(v);
            }
            None => success = false,
        }
        match lex.peek() {
            Some(Spanned { inner: Ok(Token::Comma), .. }) => {
                let _ = lex.next();
            }
            Some(Spanned { inner: Ok(Token::Newline), .. }) => {
                let _ = lex.next();
                break;
            }
            Some(Spanned { inner: Ok(tok), .. }) if tok.is_sep() => break,
            None => break,
            _ => {
                success = false;
                let span = consume_until_sep(lex);
                sink.push(UnexpectedInput::expected_list(&[",", "line end"], span));
            }
        }
    }
    if success { Some(res) } else { None }
}

fn import_as<'s>(lex: &mut Lexer<'s>, sink: &mut DiagnosticSink) -> Option<(Vec<String>, Spanned<String>)> {
    let path = dot_path(lex, sink);
    if matches!(lex.peek(), Some(Spanned { inner: Ok(Token::As), .. })) {
        let _ = lex.next();
        let alias = ident(lex, sink);
        if let Some(path) = path
            && let Some(alias) = alias
        {
            Some((path.into_iter().map(|s| s.inner).collect(), alias.map(|s| s.to_owned())))
        } else {
            None
        }
    } else {
        if let Some(path) = path {
            let alias = path.last().unwrap().clone();
            Some((path.into_iter().map(|s| s.inner).collect(), alias))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use util::{HashMap, parsing::DiagnosticSink};

    use crate::parser::python::{
        import::{dot_path, import},
        lexer::Lexer,
    };

    #[test]
    fn basic_import_path_test() {
        let input = "module.submodule";
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let path = dot_path(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("basic_import_path_test", input).unwrap();
        assert!(path.is_some());
        let path = path.unwrap().into_iter().map(|s| s.inner).collect::<Vec<_>>();
        assert_eq!(path, vec!["module".to_owned(), "submodule".to_owned()]);
    }

    #[test]
    fn basic_import_test() {
        let input = "import module.submodule as submodule_alias, module2";
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let imports = import(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("basic_import_test", input).unwrap();
        assert!(imports.is_some());
        let imports = imports.unwrap();
        assert_eq!(imports.len(), 2);
        let imp1 = &imports[0];
        assert_eq!(imp1.module, vec!["module".to_owned()]);
        assert_eq!(
            imp1.symbols,
            HashMap::from_iter([("submodule_alias".to_owned(), (27..42, "submodule".to_owned()))])
        );
        let imp2 = &imports[1];
        assert!(imp2.module.is_empty());
        assert_eq!(
            imp2.symbols,
            HashMap::from_iter([("module2".to_owned(), (44..51, "module2".to_owned()))])
        );
    }

    #[test]
    fn from_import_test() {
        let input = "from module.submodule import sym1 as alias1, sym2 as alias2";
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let imports = import(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("from_import_test", input).unwrap();
        assert!(imports.is_some());
        let imports = imports.unwrap();
        assert_eq!(imports.len(), 1);
        let imp = &imports[0];
        assert_eq!(imp.module, vec!["module".to_owned(), "submodule".to_owned()]);
        assert_eq!(
            imp.symbols,
            HashMap::from_iter([
                ("alias1".to_owned(), (37..43, "sym1".to_owned())),
                ("alias2".to_owned(), (53..59, "sym2".to_owned())),
            ])
        );
    }

    #[test]
    fn folding_import_test() {
        let input = "import module.submodule as submodule_alias, module.submodule2 as submodule2_alias";
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let imports = import(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("folding_import_test", input).unwrap();
        assert!(imports.is_some());
        let imports = imports.unwrap();
        assert_eq!(imports.len(), 1);
        let imp = &imports[0];
        assert_eq!(imp.module, vec!["module".to_owned()]);
        assert_eq!(
            imp.symbols,
            HashMap::from_iter([
                ("submodule_alias".to_owned(), (27..42, "submodule".to_owned())),
                ("submodule2_alias".to_owned(), (65..81, "submodule2".to_owned()))
            ])
        );
    }

    #[test]
    fn basic_local_import_test() {
        let input = "from . import module";
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let imports = import(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("local_import_test", input).unwrap();
        assert!(imports.is_some());
        let imports = imports.unwrap();
        assert_eq!(imports.len(), 1);
        let imp = &imports[0];
        assert_eq!(imp.module, vec![".".to_owned()]);
        assert_eq!(
            imp.symbols,
            HashMap::from_iter([("module".to_owned(), (14..20, "module".to_owned()))])
        );
    }

    #[test]
    fn local_import_test() {
        let input = "import .module.submodule as alias";
        let mut lex = Lexer::new(input);
        let mut sink = DiagnosticSink::new();
        let imports = import(&mut lex, &mut sink);
        #[cfg(feature = "emit_test_reports")]
        sink.emit("local_import_test", input).unwrap();
        assert!(imports.is_some());
        let imports = imports.unwrap();
        assert_eq!(imports.len(), 1);
        let imp = &imports[0];
        assert_eq!(imp.module, vec![".".to_owned(), "module".to_owned()]);
        assert_eq!(
            imp.symbols,
            HashMap::from_iter([("alias".to_owned(), (28..33, "submodule".to_owned()))])
        );
    }
}
