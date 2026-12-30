use std::{fmt::Debug, path::Path};
use util::{
    HashMap,
    parsing::diagnostic::{DiagnosticContainer, DiagnosticContext},
};

use crate::{
    UFOModel,
    components::{
        CTParameterType, CTParameterValue, CTVertexType, CouplingValue, ParameterValue, lorentz::InvertMomenta,
    },
    error::UFOError,
    parser::{
        expressions::{
            RawCTParameterValue, RawCouplingValue, RawParameterValue, parse_color, parse_coupling, parse_lorentz,
            parse_parameter,
        },
        native::NativeDriver,
    },
};

#[cfg(feature = "cpython")]
pub(crate) mod cpython;
pub(crate) mod diagnostic;
pub(crate) mod expressions;
pub(crate) mod native;
pub(crate) mod python;

#[derive(Debug)]
pub(crate) struct UFOParser {
    res: UFOModel,
    pub(crate) diagnostics: Vec<DiagnosticContext>,
    pub(crate) success: bool,
}

impl UFOParser {
    pub(crate) fn new() -> Self {
        Self {
            res: UFOModel::empty(),
            diagnostics: Vec::new(),
            success: true,
        }
    }

    pub(crate) fn model(&self) -> &UFOModel {
        &self.res
    }

    pub(crate) fn push_diagnostic(&mut self, diagnostic: DiagnosticContext) {
        self.success = self.success
            && !diagnostic
                .sink
                .diagnostics
                .iter()
                .any(|d| d.kind() == util::parsing::diagnostic::Kind::Error);
        self.diagnostics.push(diagnostic);
    }

    pub(crate) fn run<D: ParseDriver>(mut self, path: &Path) -> Result<DiagnosticContainer<UFOModel>, UFOError> {
        let mut driver = D::new(path, &mut self)?;
        driver.read_orders(&mut self)?;
        driver.read_parameters(&mut self)?;
        driver.read_couplings(&mut self)?;
        driver.read_ct_parameters(&mut self)?;
        driver.read_lorentz(&mut self)?;
        driver.read_particles(&mut self)?;
        driver.read_vertices(&mut self)?;
        driver.read_ct_vertices(&mut self)?;
        driver.finish(&mut self);
        Ok(DiagnosticContainer::new(
            if self.success { Some(self.res) } else { None },
            self.diagnostics,
        ))
    }

    pub(crate) fn run_files(
        mut self,
        files: &HashMap<String, String>,
    ) -> Result<DiagnosticContainer<UFOModel>, UFOError> {
        let mut driver = NativeDriver::files(files, &mut self)?;
        driver.read_orders(&mut self)?;
        driver.read_parameters(&mut self)?;
        driver.read_couplings(&mut self)?;
        driver.read_ct_parameters(&mut self)?;
        driver.read_lorentz(&mut self)?;
        driver.read_particles(&mut self)?;
        driver.read_vertices(&mut self)?;
        driver.read_ct_vertices(&mut self)?;
        driver.finish(&mut self);
        Ok(DiagnosticContainer::new(
            if self.success { Some(self.res) } else { None },
            self.diagnostics,
        ))
    }

    pub(crate) fn push_particle(
        &mut self,
        pdg_code: i64,
        name: impl Into<String>,
        anti_name: impl Into<String>,
        spin: i64,
        color: i64,
        mass: impl Into<String>,
        width: impl Into<String>,
        texname: impl Into<String>,
        anti_texname: impl Into<String>,
        charge: f64,
        propagating: bool,
        goldstone: bool,
        propagator: Option<impl Into<String>>,
    ) {
        self.res.push_particle(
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
            propagator,
        );
    }

    pub(crate) fn push_vertex(
        &mut self,
        name: String,
        particles: Vec<String>,
        lorentz: Vec<String>,
        color: Vec<String>,
        couplings: HashMap<(usize, usize), String>,
    ) {
        let mut success = true;
        let mut diagnostics = Vec::new();
        let particles = particles
            .into_iter()
            .map(|p| {
                self.res
                    .particles
                    .get(&p)
                    .map_or(p.clone(), |part| if part.self_anti { p } else { part.anti_name.clone() })
            })
            .collect();
        let color = color
            .into_iter()
            .filter_map(|c| {
                let mut res = parse_color(&c, &name);
                if !res.is_some() {
                    success = false;
                }
                diagnostics.append(&mut std::mem::take(&mut res.diagnostics));
                res.get()
            })
            .collect();
        if success && let Some(mut d) = self.res.push_vertex(name, particles, color, lorentz, couplings) {
            self.diagnostics.append(&mut d);
        }
    }

    pub(crate) fn push_coupling(&mut self, name: String, value: RawCouplingValue, order: HashMap<String, usize>) {
        let value = match value {
            RawCouplingValue::Finite(s) => {
                let mut res = parse_coupling(&s, &name);
                if !res.is_some() {
                    self.success = false;
                }
                self.diagnostics.append(&mut std::mem::take(&mut res.diagnostics));
                res.get().map(|e| CouplingValue::Finite(e))
            }
            RawCouplingValue::Expansion(map) => {
                let mut success = true;
                let c = CouplingValue::Expansion(
                    map.into_iter()
                        .filter_map(|(i, s)| {
                            let mut res = parse_coupling(&s, &name);
                            if !res.is_some() {
                                self.success = false;
                                success = false;
                            }
                            self.diagnostics.append(&mut std::mem::take(&mut res.diagnostics));
                            res.get().map(|e| (i, e))
                        })
                        .collect(),
                );
                if success { Some(c) } else { None }
            }
        };
        if let Some(v) = value {
            self.res.push_coupling(name, v, order);
        }
    }

    pub(crate) fn push_lorentz(&mut self, name: String, spins: Vec<i64>, structure: String) {
        let mut expr = parse_lorentz(&structure, &name);
        self.diagnostics.append(&mut std::mem::take(&mut expr.diagnostics));
        if expr.is_some() {
            let mut expr = expr.get().unwrap();
            expr.invert_momenta();
            match self.res.push_lorentz(name, spins, expr) {
                Ok(()) => (),
                Err(mut errs) => {
                    self.success = false;
                    self.diagnostics.append(&mut errs);
                }
            }
        } else {
            self.success = false;
        }
    }

    pub(crate) fn push_parameter(
        &mut self,
        name: impl Into<String>,
        value: RawParameterValue,
        texname: impl Into<String>,
        lha_block: Option<String>,
        lha_code: Option<Vec<usize>>,
    ) {
        let name = name.into();
        match value {
            RawParameterValue::ExternalReal(f) => {
                self.res
                    .push_parameter(name, ParameterValue::ExternalReal(f), texname.into(), lha_block, lha_code);
            }
            RawParameterValue::ExternalComplex(c) => {
                self.res
                    .push_parameter(name, ParameterValue::ExternalComplex(c), texname.into(), lha_block, lha_code);
            }
            RawParameterValue::InternalReal(ref s) | RawParameterValue::InternalComplex(ref s) => {
                let mut expr = parse_parameter(&s, &name);
                self.diagnostics.append(&mut std::mem::take(&mut expr.diagnostics));
                if expr.is_some() {
                    self.res.push_parameter(
                        name,
                        match value {
                            RawParameterValue::InternalReal(_) => ParameterValue::InternalReal(expr.get().unwrap()),
                            RawParameterValue::InternalComplex(_) => {
                                ParameterValue::InternalComplex(expr.get().unwrap())
                            }
                            _ => unreachable!(),
                        },
                        texname.into(),
                        lha_block,
                        lha_code,
                    );
                } else {
                    self.success = false;
                }
            }
        }
    }

    pub(crate) fn push_coupling_order(
        &mut self,
        name: impl Into<String>,
        expansion_order: i64,
        hierarchy: i64,
        perturbative_expansion: i64,
    ) {
        self.res
            .push_coupling_order(name, expansion_order, hierarchy, perturbative_expansion);
    }

    pub(crate) fn push_ct_parameter(
        &mut self,
        name: impl Into<String>,
        value: RawCTParameterValue,
        r#type: CTParameterType,
        texname: impl Into<String>,
    ) {
        let name = name.into();
        match value {
            RawCTParameterValue::Finite(ref s) => {
                let mut expr = parse_parameter(&s, &name);
                self.diagnostics.append(&mut std::mem::take(&mut expr.diagnostics));
                if expr.is_some() {
                    self.res.push_ct_parameter(
                        name,
                        CTParameterValue::Finite(expr.get().unwrap()),
                        r#type,
                        texname.into(),
                    );
                } else {
                    self.success = false;
                }
            }
            RawCTParameterValue::Expansion(d) => {
                let mut success = true;
                let map = d
                    .into_iter()
                    .map(|(i, s)| {
                        let mut expr = parse_parameter(&s, &name);
                        self.diagnostics.append(&mut std::mem::take(&mut expr.diagnostics));
                        if expr.is_some() {
                            Some((i, expr.get().unwrap()))
                        } else {
                            success = false;
                            self.success = false;
                            None
                        }
                    })
                    .flatten()
                    .collect();
                if success {
                    self.res
                        .push_ct_parameter(name, CTParameterValue::Expansion(map), r#type, texname);
                }
            }
        }
    }

    pub(crate) fn push_ct_vertex(
        &mut self,
        name: String,
        particles: Vec<String>,
        lorentz: Vec<String>,
        color: Vec<String>,
        couplings: HashMap<(usize, usize, usize), String>,
        r#type: CTVertexType,
        loop_particles: Vec<Vec<Vec<String>>>,
    ) {
        let mut success = true;
        let particles = particles
            .into_iter()
            .map(|p| {
                self.res
                    .particles
                    .get(&p)
                    .map_or(p.clone(), |part| if part.self_anti { p } else { part.anti_name.clone() })
            })
            .collect();
        let mut diagnostics = Vec::new();
        let color = color
            .into_iter()
            .filter_map(|c| {
                let mut res = parse_color(&c, &name);
                if !res.is_some() {
                    success = false;
                }
                diagnostics.append(&mut std::mem::take(&mut res.diagnostics));
                res.get()
            })
            .collect();
        if success
            && let Some(mut d) =
                self.res
                    .push_ct_vertex(name, particles, color, lorentz, couplings, r#type, loop_particles)
        {
            self.diagnostics.append(&mut d);
        }
    }
}

#[derive(Default)]
pub enum ParseMethod {
    #[default]
    Native,
    #[cfg(feature = "cpython")]
    CPython,
}

pub(crate) trait ParseDriver: Debug {
    fn new(model: &Path, base: &mut UFOParser) -> Result<Self, UFOError>
    where
        Self: Sized;

    fn read_particles(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_vertices(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_couplings(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_lorentz(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_parameters(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_orders(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_ct_parameters(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;
    fn read_ct_vertices(&mut self, base: &mut UFOParser) -> Result<(), UFOError>;

    fn finish(self, base: &mut UFOParser);
}
