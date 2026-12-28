use std::{
    borrow::Borrow,
    fmt::Debug,
    hash::Hash,
    ops::{Deref, DerefMut, Range},
    path::{Path, PathBuf},
};

use num_complex::Complex;
use util::{
    HashMap,
    parsing::{DiagnosticSink, Spanned, diagnostic::DiagnosticContext},
};

use super::python::{PyModule, atom::Atom, expression::Call, literal::Literal, read_module};
use crate::{
    ErrorKind, UFOError,
    components::{CTParameterType, CTVertexType},
    parser::{
        ParseDriver, UFOParser,
        diagnostic::{
            InvalidArgumentType, InvalidTupleLength, MissingArgument, NegativeInt, UnknownCTVertexType,
            UnknownParameterNature, UnknownParameterType, UnresolvedReference,
        },
        expressions::{RawCTParameterValue, RawCouplingValue, RawParameterValue},
        python::expression::Expr,
    },
};

const REQUIRED_MODULES: [&'static str; 7] = [
    "__init__",
    "particles",
    "couplings",
    "lorentz",
    "parameters",
    "vertices",
    "coupling_orders",
];

const IGNORE_MODULES: [&'static str; 1] = ["object_library"];

#[derive(Debug)]
pub(crate) struct NativeDriver {
    modules: HashMap<String, PyModule>,
    diagnostics: DiagnosticMap,
    known_symbols: SymbolMap,
}

#[derive(Debug)]
struct DiagnosticMap(HashMap<String, DiagnosticContext>);

impl Deref for DiagnosticMap {
    type Target = HashMap<String, DiagnosticContext>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl DerefMut for DiagnosticMap {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Debug)]
struct SymbolMap(HashMap<String, HashMap<String, (String, SymbolKind)>>);

#[derive(Debug, PartialEq, Clone, Copy)]
enum SymbolKind {
    Coupling,
    CouplingOrder,
    CTParameter,
    CTVertex,
    Lorentz,
    Parameter,
    Particle,
    Vertex,
}

impl From<&SymbolKind> for String {
    fn from(value: &SymbolKind) -> Self {
        match value {
            SymbolKind::Coupling => "Coupling".to_owned(),
            SymbolKind::CouplingOrder => "CouplingOrder".to_owned(),
            SymbolKind::CTParameter => "CTParameter".to_owned(),
            SymbolKind::CTVertex => "CTVertex".to_owned(),
            SymbolKind::Lorentz => "Lorentz".to_owned(),
            SymbolKind::Parameter => "Parameter".to_owned(),
            SymbolKind::Particle => "Particle".to_owned(),
            SymbolKind::Vertex => "Vertex".to_owned(),
        }
    }
}

impl SymbolMap {
    fn insert<'a, Q: Hash + Eq + ?Sized>(
        &mut self,
        module: &'a Q,
        ident: impl Into<String>,
        name: impl Into<String>,
        kind: SymbolKind,
    ) where
        String: Borrow<Q> + From<&'a Q>,
    {
        if self.0.contains_key(module) {
            self.0
                .get_mut(module)
                .unwrap()
                .insert(ident.into(), (name.into(), kind));
        } else {
            self.0
                .insert(module.into(), HashMap::from_iter([(ident.into(), (name.into(), kind))]));
        }
    }

    fn resolve(
        &self,
        module: &str,
        ident: &str,
        span: Range<usize>,
        expected: SymbolKind,
        sink: &mut DiagnosticSink,
    ) -> Option<&str> {
        if let Some(Some((name, kind))) = self.0.get(module).map(|m| m.get(ident)) {
            if *kind == expected {
                Some(name.as_str())
            } else {
                sink.push(InvalidArgumentType::new(ident, &expected, span));
                None
            }
        } else {
            sink.push(UnresolvedReference::new(ident, span));
            None
        }
    }
}

impl NativeDriver {
    fn new_impl(read_file: impl Fn(&str) -> Result<String, UFOError>) -> Result<Self, UFOError> {
        let (init, mut init_diagnostics) = read_module("__init__.py", &read_file("__init__.py")?).split();
        if let Some(init) = init {
            let local_imports = init
                .imports
                .values()
                .filter_map(|(_, path)| {
                    if path.first().map(|s| s.as_str()) == Some(".") && path.len() > 1 {
                        if path.len() == 2 && IGNORE_MODULES.contains(&path.last().unwrap().as_str()) {
                            return None;
                        } else {
                            Some(&path[1..])
                        }
                    } else {
                        None
                    }
                })
                .collect::<Vec<_>>();
            let mut result = Self {
                modules: HashMap::default(),
                diagnostics: DiagnosticMap(HashMap::default()),
                known_symbols: SymbolMap(HashMap::default()),
            };
            if !init_diagnostics.is_empty() {
                result
                    .diagnostics
                    .insert("__init__.py".to_owned(), init_diagnostics.pop().unwrap());
            }
            let mut err = None;
            for imp in local_imports {
                let name = imp.join(".");
                let mut module = PathBuf::from_iter(imp);
                module.set_extension("py");
                let content = read_file(&module.display().to_string());
                match content {
                    Err(e) if REQUIRED_MODULES.contains(&name.as_str()) => {
                        err = Some(e);
                        continue;
                    }
                    Ok(c) => {
                        let (module, mut diagnostics) = read_module(&format!("{name}.py"), &c).split();
                        if !diagnostics.is_empty() {
                            result.diagnostics.insert(name.clone(), diagnostics.pop().unwrap());
                        } else {
                            result.diagnostics.insert(
                                name.clone(),
                                DiagnosticContext {
                                    name: name.clone(),
                                    input: c,
                                    sink: DiagnosticSink::new(),
                                },
                            );
                        }
                        if let Some(module) = module {
                            result.modules.insert(name, module);
                        } else if REQUIRED_MODULES.contains(&name.as_str()) {
                            err = Some(UFOError {
                                kind: ErrorKind::ParseError(format!("Unable to parse `{name}`")),
                            });
                        }
                    }
                    _ => (),
                }
            }
            result.modules.insert("__init__.py".to_owned(), init);
            match err {
                None => Ok(result),
                Some(e) => Err(e),
            }
        } else {
            return Err(UFOError {
                kind: ErrorKind::ParseError("Unable to parse `__init__.py`".to_owned()),
            });
        }
    }

    pub(crate) fn files(files: &HashMap<String, String>, _base: &mut UFOParser) -> Result<Self, UFOError> {
        Self::new_impl(move |f| {
            files
                .get(f)
                .ok_or(UFOError {
                    kind: ErrorKind::MissingModule(f.to_owned()),
                })
                .map(|s| s.to_owned())
        })
    }
}

impl ParseDriver for NativeDriver {
    fn new(model: &Path, _base: &mut UFOParser) -> Result<Self, UFOError>
    where
        Self: Sized,
    {
        Self::new_impl(move |p| {
            let path = model.join(p);
            std::fs::read_to_string(&path).map_err(|e| UFOError {
                kind: ErrorKind::FileIOError(path.display().to_string(), e),
            })
        })
    }

    fn read_particles(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let module = self.modules.get("particles").ok_or_else(|| UFOError {
            kind: ErrorKind::MissingModule("particles".to_owned()),
        })?;
        let sink = &mut self.diagnostics.get_mut("particles").unwrap().sink;
        for (ident, call) in module.constructors("Particle") {
            let args = CallArgs::new(call, "Particle");
            let pdg_code = args.required(0, "pdg_code", sink, int);
            if let Some(code) = pdg_code
                && code < 0
            {
                continue;
            }
            let name = args.required(1, "name", sink, string);
            let anti_name = args.required(2, "antiname", sink, string);
            let spin = args.required(3, "spin", sink, int);
            let color = args.required(4, "color", sink, int);
            let mass = args.required(5, "mass", sink, |a, name, sink| {
                symbol(
                    a,
                    "particles",
                    name,
                    SymbolKind::Parameter,
                    &self.known_symbols,
                    &module.imports,
                    sink,
                )
            });
            let width = args.required(6, "width", sink, |a, name, sink| {
                symbol(
                    a,
                    "particles",
                    name,
                    SymbolKind::Parameter,
                    &self.known_symbols,
                    &module.imports,
                    sink,
                )
            });
            let texname = args.required(7, "texname", sink, string);
            let anti_texname = args.required(8, "antitexname", sink, string);
            let charge = args.required(9, "charge", sink, float);
            let propagating = args.keyword("propagating", sink, bool).unwrap_or(true);
            let goldstone = args.keyword("goldstoneboson", sink, bool).unwrap_or(false);
            if let Some(pdg_code) = pdg_code
                && let Some(name) = name
                && let Some(anti_name) = anti_name
                && let Some(spin) = spin
                && let Some(color) = color
                && let Some(mass) = mass
                && let Some(width) = width
                && let Some(texname) = texname
                && let Some(anti_texname) = anti_texname
                && let Some(charge) = charge
            {
                self.known_symbols
                    .insert("particles", ident, &name, SymbolKind::Particle);
                base.push_particle(
                    pdg_code,
                    name,
                    anti_name,
                    spin,
                    color,
                    mass,
                    width,
                    texname,
                    anti_texname,
                    charge,
                    propagating,
                    goldstone,
                    None::<String>,
                );
            } else {
                base.success = false;
            }
        }
        for (ident, expr) in module.locals.iter() {
            match expr {
                Expr::Call(c) if &c.ident == "anti" && c.path.len() == 1 => {
                    let name = self.known_symbols.resolve(
                        "particles",
                        c.path.last().unwrap(),
                        c.span.clone(),
                        SymbolKind::Particle,
                        sink,
                    );
                    if let Some(name) = name
                        && let Some(p) = base.model().particles.get(name)
                    {
                        self.known_symbols
                            .insert("particles", ident, &p.anti_name, SymbolKind::Particle);
                    }
                }
                _ => (),
            }
        }
        Ok(())
    }

    fn read_vertices(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let module = self.modules.get("vertices").ok_or_else(|| UFOError {
            kind: ErrorKind::MissingModule("vertices".to_owned()),
        })?;
        let sink = &mut self.diagnostics.get_mut("vertices").unwrap().sink;
        for (ident, call) in module.constructors("Vertex") {
            let args = CallArgs::new(call, "Vertex");
            let name = args.required(0, "name", sink, string);
            let particles = args.required(1, "particles", sink, |atom, name, sink| {
                list(
                    atom,
                    name,
                    |a, name, sink| {
                        symbol(
                            a,
                            "vertices",
                            name,
                            SymbolKind::Particle,
                            &self.known_symbols,
                            &module.imports,
                            sink,
                        )
                    },
                    sink,
                )
            });
            let color = args.required(2, "color", sink, |atom, name, sink| list(atom, name, string, sink));
            let lorentz = args.required(3, "lorentz", sink, |atom, name, sink| {
                list(
                    atom,
                    name,
                    |a, name, sink| {
                        symbol(
                            a,
                            "vertices",
                            name,
                            SymbolKind::Lorentz,
                            &self.known_symbols,
                            &module.imports,
                            sink,
                        )
                    },
                    sink,
                )
            });
            let couplings = args.required(4, "couplings", sink, |atom, name, sink| {
                dict(
                    atom,
                    name,
                    |k, n, s| tuple(k, n, uint, s).map(|[i, j]| (i, j)),
                    |c, n, s| symbol(c, "vertices", n, SymbolKind::Coupling, &self.known_symbols, &module.imports, s),
                    sink,
                )
            });
            if let Some(name) = name
                && let Some(particles) = particles
                && let Some(color) = color
                && let Some(lorentz) = lorentz
                && let Some(couplings) = couplings
            {
                self.known_symbols.insert("vertices", ident, &name, SymbolKind::Vertex);
                base.push_vertex(name, particles, lorentz, color, couplings);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn read_couplings(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let module = self.modules.get("couplings").ok_or_else(|| UFOError {
            kind: ErrorKind::MissingModule("couplings".to_owned()),
        })?;
        let sink = &mut self.diagnostics.get_mut("couplings").unwrap().sink;
        for (ident, call) in module.constructors("Coupling") {
            let args = CallArgs::new(call, "Coupling");
            let name = args.required(0, "name", sink, string);
            let value = args.required(1, "value", sink, |a, n, s| match a {
                Atom::Dict(_) => dict(a, n, int, string, s).map(RawCouplingValue::Expansion),
                _ => string(a, n, s).map(RawCouplingValue::Finite),
            });
            let order = args.required(2, "order", sink, |a, n, s| dict(a, n, string, uint, s));
            if let Some(name) = name
                && let Some(value) = value
                && let Some(order) = order
            {
                self.known_symbols
                    .insert("couplings", ident, &name, SymbolKind::Coupling);
                base.push_coupling(name, value, order);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn read_lorentz(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let module = self.modules.get("lorentz").ok_or_else(|| UFOError {
            kind: ErrorKind::MissingModule("lorentz".to_owned()),
        })?;
        let sink = &mut self.diagnostics.get_mut("particles").unwrap().sink;
        for (ident, call) in module.constructors("Lorentz") {
            let args = CallArgs::new(call, "Lorentz");
            let name = args.required(0, "name", sink, string);
            let spins = args.required(1, "spins", sink, |atom, name, sink| list(atom, name, int, sink));
            let structure = args.required(2, "structure", sink, string);
            if let Some(name) = name
                && let Some(spins) = spins
                && let Some(structure) = structure
            {
                self.known_symbols.insert("lorentz", ident, &name, SymbolKind::Lorentz);
                base.push_lorentz(name, spins, structure);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn read_parameters(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let module = self.modules.get("parameters").ok_or_else(|| UFOError {
            kind: ErrorKind::MissingModule("parameters".to_owned()),
        })?;
        let sink = &mut self.diagnostics.get_mut("parameters").unwrap().sink;
        for (ident, call) in module.constructors("Parameter") {
            let args = CallArgs::new(call, "Parameter");
            let name = args.required(0, "name", sink, string);
            let internal = args
                .required(1, "nature", sink, |a, n, s| {
                    string(a, n, s).map(|n| match n.to_lowercase().as_str() {
                        "internal" => Some(true),
                        "external" => Some(false),
                        x => {
                            s.push(UnknownParameterNature::new(x, a.span()));
                            None
                        }
                    })
                })
                .flatten();
            let real = args
                .required(2, "type", sink, |a, n, s| {
                    string(a, n, s).map(|t| match t.to_lowercase().as_str() {
                        "real" => Some(true),
                        "complex" => Some(false),
                        x => {
                            s.push(UnknownParameterType::new(x, a.span()));
                            None
                        }
                    })
                })
                .flatten();
            let value = match (internal, real) {
                (Some(true), Some(true)) => args
                    .required(3, "value", sink, string)
                    .map(RawParameterValue::InternalReal),
                (Some(true), Some(false)) => args
                    .required(3, "value", sink, string)
                    .map(RawParameterValue::InternalComplex),
                (Some(false), Some(true)) => args
                    .required(3, "value", sink, float)
                    .map(RawParameterValue::ExternalReal),
                (Some(false), Some(false)) => args
                    .required(3, "value", sink, complex)
                    .map(RawParameterValue::ExternalComplex),
                _ => None,
            };
            let texname = args.required(4, "texname", sink, string);
            let (lha_block, lha_code) = if internal == Some(false) {
                (
                    args.required(5, "lhablock", sink, string).map(Some),
                    args.required(6, "lhacode", sink, |atom, name, sink| list(atom, name, uint, sink))
                        .map(Some),
                )
            } else {
                (Some(None), Some(None))
            };
            if let Some(name) = name
                && let Some(value) = value
                && let Some(texname) = texname
                && let Some(lha_block) = lha_block
                && let Some(lha_code) = lha_code
            {
                self.known_symbols
                    .insert("parameters", ident, &name, SymbolKind::Parameter);
                base.push_parameter(name, value, texname, lha_block, lha_code);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn read_orders(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let module = self.modules.get("coupling_orders").ok_or_else(|| UFOError {
            kind: ErrorKind::MissingModule("coupling_orders".to_owned()),
        })?;
        let sink = &mut self.diagnostics.get_mut("coupling_orders").unwrap().sink;
        for (ident, call) in module.constructors("CouplingOrder") {
            let args = CallArgs::new(call, "CouplingOrder");
            let name = args.required(0, "name", sink, string);
            let expansion_order = args.required(1, "expansion_order", sink, int);
            let hierarchy = args.required(2, "hierarchy", sink, int);
            let perturbative_expansion = args.keyword("perturbative_expansion", sink, int).unwrap_or(0);
            if let Some(name) = name
                && let Some(expansion_order) = expansion_order
                && let Some(hierarchy) = hierarchy
            {
                self.known_symbols
                    .insert("coupling_orders", ident, &name, SymbolKind::CouplingOrder);
                base.push_coupling_order(name, expansion_order, hierarchy, perturbative_expansion);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn read_ct_parameters(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let Some(module) = self.modules.get("CT_parameters") else {
            return Ok(());
        };
        let sink = &mut self.diagnostics.get_mut("CTParameters").unwrap().sink;
        for (ident, call) in module.constructors("CTParameter") {
            let args = CallArgs::new(call, "CTParameter");
            let name = args.required(0, "name", sink, string);
            let r#type = args.required(1, "type", sink, string).map(|t| {
                if &t.to_lowercase() == "real" {
                    CTParameterType::Real
                } else {
                    CTParameterType::Complex
                }
            });
            let value = args.required(2, "value", sink, |a, n, s| match a {
                Atom::Dict(_) => dict(a, n, int, string, s).map(RawCTParameterValue::Expansion),
                _ => string(a, n, s).map(RawCTParameterValue::Finite),
            });
            let texname = args.required(3, "texname", sink, string);
            if let Some(name) = name
                && let Some(r#type) = r#type
                && let Some(value) = value
                && let Some(texname) = texname
            {
                self.known_symbols
                    .insert("CT_parameters", ident, &name, SymbolKind::CTParameter);
                base.push_ct_parameter(name, value, r#type, texname);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn read_ct_vertices(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        let Some(module) = self.modules.get("CT_vertices") else {
            return Ok(());
        };
        let sink = &mut self.diagnostics.get_mut("CTVertices").unwrap().sink;
        for (ident, call) in module.constructors("CTVertex") {
            let args = CallArgs::new(call, "CTVertex");
            let name = args.required(0, "name", sink, string);
            let particles = args.required(1, "particles", sink, |atom, name, sink| {
                list(
                    atom,
                    name,
                    |a, name, sink| {
                        symbol(
                            a,
                            "CT_vertices",
                            name,
                            SymbolKind::Particle,
                            &self.known_symbols,
                            &module.imports,
                            sink,
                        )
                    },
                    sink,
                )
            });
            let color = args.required(2, "color", sink, |a, n, s| list(a, n, string, s));
            let lorentz = args.required(3, "lorentz", sink, |atom, name, sink| {
                list(
                    atom,
                    name,
                    |a, name, sink| {
                        symbol(
                            a,
                            "CT_vertices",
                            name,
                            SymbolKind::Lorentz,
                            &self.known_symbols,
                            &module.imports,
                            sink,
                        )
                    },
                    sink,
                )
            });
            let couplings = args.required(4, "couplings", sink, |atom, name, sink| {
                dict(
                    atom,
                    name,
                    |k, n, s| tuple(k, n, uint, s).map(|[i, j, k]| (i, j, k)),
                    |c, n, s| {
                        symbol(
                            c,
                            "CT_vertices",
                            n,
                            SymbolKind::Coupling,
                            &self.known_symbols,
                            &module.imports,
                            s,
                        )
                    },
                    sink,
                )
            });
            let r#type = args.required(5, "type", sink, |a, n, s| match string(a, n, s)?.as_str() {
                "R2" => Some(CTVertexType::R2),
                "UV" | "UVloop" => Some(CTVertexType::UV),
                "UVmass" => Some(CTVertexType::UVmass),
                x => {
                    s.push(UnknownCTVertexType::new(x, a.span()));
                    None
                }
            });
            let loop_particles = args.required(6, "loop_particles", sink, |a, n, s| {
                list(
                    a,
                    n,
                    |l, n, s| {
                        list(
                            l,
                            n,
                            |l, n, s| {
                                list(
                                    l,
                                    n,
                                    |p, n, s| {
                                        symbol(
                                            p,
                                            "CT_vertices",
                                            n,
                                            SymbolKind::Particle,
                                            &self.known_symbols,
                                            &module.imports,
                                            s,
                                        )
                                    },
                                    s,
                                )
                            },
                            s,
                        )
                    },
                    s,
                )
            });
            if let Some(name) = name
                && let Some(particles) = particles
                && let Some(color) = color
                && let Some(lorentz) = lorentz
                && let Some(couplings) = couplings
                && let Some(r#type) = r#type
                && let Some(loop_particles) = loop_particles
            {
                self.known_symbols
                    .insert("CT_vertices", ident, &name, SymbolKind::CTVertex);
                base.push_ct_vertex(name, particles, lorentz, color, couplings, r#type, loop_particles);
            } else {
                base.success = false;
            }
        }
        Ok(())
    }

    fn finish(self, base: &mut UFOParser) {
        let diagnostics = self.diagnostics.0;
        for d in diagnostics.into_values() {
            if !d.sink.diagnostics.is_empty() {
                base.push_diagnostic(d);
            }
        }
    }
}

struct CallArgs<'a> {
    call: &'a Call,
    class: &'static str,
}

impl<'a> CallArgs<'a> {
    fn new(call: &'a Call, class: &'static str) -> Self {
        Self { call, class }
    }

    fn required<T>(
        &self,
        position: usize,
        name: &str,
        sink: &mut DiagnosticSink,
        convert: impl FnOnce(&'a Atom, &str, &mut DiagnosticSink) -> Option<T>,
    ) -> Option<T> {
        match self.call.args.get(position).or_else(|| self.call.kwargs.get(name)) {
            Some(atom) => convert(atom, name, sink),
            None => {
                sink.push(MissingArgument::new(self.class, name, self.call.span.clone()));
                None
            }
        }
    }

    fn keyword<T>(
        &self,
        name: &str,
        sink: &mut DiagnosticSink,
        convert: impl FnOnce(&'a Atom, &str, &mut DiagnosticSink) -> Option<T>,
    ) -> Option<T> {
        let atom = self.call.kwargs.get(name)?;
        convert(atom, name, sink)
    }
}

fn symbol(
    atom: &Atom,
    module: &str,
    name: &str,
    kind: SymbolKind,
    map: &SymbolMap,
    imports: &HashMap<String, (Range<usize>, Vec<String>)>,
    sink: &mut DiagnosticSink,
) -> Option<String> {
    match atom {
        Atom::Ident(Spanned { inner: ident, .. }) => map
            .resolve(module, ident, atom.span(), kind, sink)
            .map(|s| s.to_owned()),
        Atom::Path(path) if path.len() == 1 => {
            let ident = &path.last().unwrap().inner;
            map.resolve(module, ident, atom.span(), kind, sink)
                .map(|s| s.to_owned())
        }
        Atom::Path(path) if path.len() == 2 => {
            let module = &path.first().unwrap().inner;
            let module = if let Some((_, imp)) = imports.get(module) {
                match imp.len() {
                    1 => &imp[0],
                    2 if imp[0] == "." => &imp[1],
                    _ => {
                        sink.push(UnresolvedReference::new(name, atom.span()));
                        return None;
                    }
                }
            } else {
                module
            };
            let ident = &path.last().unwrap().inner;
            map.resolve(module, ident, atom.span(), kind, sink)
                .map(|s| s.to_owned())
        }
        Atom::Path(_) => {
            sink.push(UnresolvedReference::new(name, atom.span()));
            None
        }
        _ => {
            sink.push(InvalidArgumentType::new(name, &kind, atom.span()));
            None
        }
    }
}
fn string(atom: &Atom, name: &str, sink: &mut DiagnosticSink) -> Option<String> {
    match atom {
        Atom::Literal(Spanned { inner: Literal::String(s), .. }) => Some(s.clone()),
        _ => {
            sink.push(InvalidArgumentType::new(name, "String", atom.span()));
            None
        }
    }
}
fn int(atom: &Atom, name: &str, sink: &mut DiagnosticSink) -> Option<i64> {
    match atom {
        Atom::Literal(Spanned { inner: Literal::Int(i), .. }) => Some(*i),
        _ => {
            sink.push(InvalidArgumentType::new(name, "Int", atom.span()));
            None
        }
    }
}
fn uint(atom: &Atom, name: &str, sink: &mut DiagnosticSink) -> Option<usize> {
    if let Some(i) = int(atom, name, sink) {
        if i >= 0 {
            Some(i as usize)
        } else {
            sink.push(NegativeInt::new(atom.span()));
            None
        }
    } else {
        None
    }
}
fn float(atom: &Atom, name: &str, sink: &mut DiagnosticSink) -> Option<f64> {
    match atom {
        Atom::Literal(Spanned { inner: Literal::Float(f), .. }) => Some(*f),
        Atom::Literal(Spanned { inner: Literal::Int(i), .. }) => Some(*i as f64),
        _ => {
            sink.push(InvalidArgumentType::new(name, "Float", atom.span()));
            None
        }
    }
}
fn complex(atom: &Atom, name: &str, sink: &mut DiagnosticSink) -> Option<Complex<f64>> {
    match atom {
        Atom::Literal(Spanned {
            inner: Literal::Imaginary(z), ..
        }) => Some(Complex::new(0., *z)),
        Atom::Literal(Spanned { inner: Literal::Float(z), .. }) => Some(Complex::new(*z, 0.)),
        Atom::Literal(Spanned { inner: Literal::Int(i), .. }) => Some(Complex::new(*i as f64, 0.)),
        _ => {
            sink.push(InvalidArgumentType::new(name, "Complex", atom.span()));
            None
        }
    }
}
fn bool(atom: &Atom, name: &str, sink: &mut DiagnosticSink) -> Option<bool> {
    match atom {
        Atom::Literal(Spanned { inner: Literal::Bool(b), .. }) => Some(*b),
        _ => {
            sink.push(InvalidArgumentType::new(name, "Bool", atom.span()));
            None
        }
    }
}
fn list<T>(
    atom: &Atom,
    name: &str,
    convert: impl Fn(&Atom, &str, &mut DiagnosticSink) -> Option<T>,
    sink: &mut DiagnosticSink,
) -> Option<Vec<T>> {
    match atom {
        Atom::List(v) => {
            let res = v.iter().map(|a| convert(a, name, sink)).collect::<Vec<_>>();
            if res.iter().any(|x| x.is_none()) {
                None
            } else {
                Some(res.into_iter().map(|x| x.unwrap()).collect())
            }
        }
        _ => {
            sink.push(InvalidArgumentType::new(name, "List", atom.span()));
            None
        }
    }
}
fn tuple<const N: usize, T: Debug>(
    atom: &Atom,
    name: &str,
    convert: impl Fn(&Atom, &str, &mut DiagnosticSink) -> Option<T>,
    sink: &mut DiagnosticSink,
) -> Option<[T; N]> {
    match atom {
        Atom::Tuple(v) => {
            let res = v.iter().map(|a| convert(a, name, sink)).collect::<Vec<_>>();
            if res.iter().any(|x| x.is_none()) {
                None
            } else {
                let res = res.into_iter().map(|x| x.unwrap()).collect::<Vec<_>>();
                if res.len() == N {
                    Some(res.try_into().unwrap())
                } else {
                    sink.push(InvalidTupleLength::new(atom.span(), N));
                    None
                }
            }
        }
        _ => {
            sink.push(InvalidArgumentType::new(name, "Tuple", atom.span()));
            None
        }
    }
}
fn dict<K, V>(
    atom: &Atom,
    name: &str,
    key: impl Fn(&Atom, &str, &mut DiagnosticSink) -> Option<K>,
    value: impl Fn(&Atom, &str, &mut DiagnosticSink) -> Option<V>,
    sink: &mut DiagnosticSink,
) -> Option<HashMap<K, V>>
where
    K: Hash + Eq,
{
    match atom {
        Atom::Dict(v) => {
            let res = v
                .iter()
                .map(|(k, v)| (key(k, name, sink), value(v, name, sink)))
                .collect::<Vec<(_, _)>>();
            if res.iter().any(|(x, y)| x.is_none() || y.is_none()) {
                None
            } else {
                Some(res.into_iter().map(|(x, y)| (x.unwrap(), y.unwrap())).collect())
            }
        }
        _ => {
            sink.push(InvalidArgumentType::new(name, "Dict", atom.span()));
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use crate::parser::{UFOParser, native::NativeDriver};

    #[test]
    fn native_model_read_test() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/models/UFO_QL_all_operators");
        let parser = UFOParser::new();
        let res = parser.run::<NativeDriver>(&path).unwrap();
        #[cfg(feature = "emit_test_reports")]
        res.emit_err().unwrap();
        assert!(res.is_some());
    }
}
