use itertools::Itertools;
use log::warn;
use std::{fmt::Write, path::Path};

mod analytic;
pub mod components;
pub(crate) mod error;
mod parser;

#[cfg(feature = "serde")]
mod serde_util;

use expression::Expression;
use model::{LineStyle, ModelBase, ModelError, ParticleBase};
use util::{
    HashMap, IndexMap,
    parsing::diagnostic::{DiagnosticContainer, DiagnosticContext},
    unicode::index_super,
};

use components::{
    CTParameter, CTVertex, ColorAtom, Coupling, CouplingOrder, Lorentz, Parameter, Particle, Rank, SpinMap, Vertex,
};

#[cfg(feature = "cpython")]
use crate::parser::cpython::CPythonDriver;
use crate::{
    components::{
        CTParameterType, CTParameterValue, CTVertexType, ColorExpression, CouplingValue, LorentzExpression,
        ParameterValue,
    },
    parser::{
        UFOParser,
        diagnostic::{
            AmbiguousCouplingOrder, AmbiguousLorentzRank, AmbiguousLorentzSpinMap, AmbiguousVertexRank,
            AmbiguousVertexSpinMap,
        },
        native::NativeDriver,
    },
};

pub use analytic::{UFOAtom, UFOLaTeXDictionary};
pub use error::{ErrorKind, UFOError};
pub use parser::ParseMethod;

#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(PartialEq, Debug, Clone)]
pub struct UFOModel {
    pub particles: IndexMap<String, Particle>,
    pub vertices: IndexMap<String, Vertex>,
    pub couplings: HashMap<String, Coupling>,
    pub lorentz: HashMap<String, Lorentz>,
    pub parameters: HashMap<String, Parameter>,
    pub orders: HashMap<String, CouplingOrder>,
    pub ct_parameters: HashMap<String, CTParameter>,
    pub ct_vertices: IndexMap<String, CTVertex>,

    pub splittings: HashMap<String, HashMap<String, Vec<usize>>>,
}

impl UFOModel {
    pub fn empty() -> Self {
        Self {
            particles: IndexMap::default(),
            vertices: IndexMap::default(),
            couplings: HashMap::default(),
            lorentz: HashMap::default(),
            parameters: HashMap::default(),
            orders: HashMap::default(),
            ct_parameters: HashMap::default(),
            ct_vertices: IndexMap::default(),
            splittings: HashMap::default(),
        }
    }

    pub fn read(path: &Path, method: ParseMethod) -> Result<DiagnosticContainer<Self>, UFOError> {
        match method {
            ParseMethod::Native => UFOParser::new().run::<NativeDriver>(path),
            #[cfg(feature = "cpython")]
            ParseMethod::CPython => UFOParser::new().run::<CPythonDriver>(path),
        }
    }

    pub fn push_particle(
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
        let name = name.into();
        let anti_name = anti_name.into();
        let self_anti = name == anti_name;
        let p = Particle {
            pdg_code,
            name: name.clone(),
            anti_name: anti_name.clone(),
            spin,
            color,
            mass: mass.into(),
            width: width.into(),
            texname: texname.into(),
            anti_texname: anti_texname.into(),
            charge,
            line: LineStyle::from_spin_color(spin - 1, color, self_anti),
            propagating,
            goldstone,
            propagator: propagator.map(|p| p.into()),
            self_anti: self_anti,
            fermi: spin % 2 == 0,
        };
        let mut orphaned = None;
        if p.self_anti {
            match self.particles.insert(name.clone().into(), p) {
                None => (),
                Some(p_old) => {
                    warn!("Particle `{}` already present in model, replacing.", &name);
                    if !p_old.self_anti {
                        let p_index = self.particles.get_index_of(&p_old.name).unwrap();
                        orphaned = Some(vec![self.particle_index_by_name(self.particle(p_index).anti_name()).unwrap()]);
                    }
                }
            }
        } else {
            match self.particles.insert(name.clone().into(), p.clone()) {
                None => match self.particles.insert(anti_name.clone().into(), p.into_anti()) {
                    None => (),
                    Some(anti_old) => {
                        warn!("Particle `{}` already present in model, replacing.", &anti_name);
                        let anti_index = self.particles.get_index_of(&anti_old.name).unwrap();
                        if !anti_old.self_anti {
                            orphaned = Some(vec![
                                self.particle_index_by_name(self.particle(anti_index).anti_name())
                                    .unwrap(),
                            ]);
                        }
                    }
                },
                Some(p_old) => {
                    warn!("Particle `{}` already present in model, replacing.", &name);
                    let p_index = self.particles.get_index_of(&p_old.name).unwrap();
                    match self.particles.insert(anti_name.clone().into(), p.into_anti()) {
                        None => {
                            if !p_old.self_anti {
                                orphaned = Some(vec![
                                    self.particle_index_by_name(self.particle(p_index).anti_name()).unwrap(),
                                ]);
                            }
                        }
                        Some(anti_old) => {
                            warn!("Particle `{}` already present in model, replacing.", &anti_name);
                            let anti_index = self.particles.get_index_of(&anti_old.name).unwrap();
                            let p_anti = self.particle_index_by_name(self.particle(p_index).anti_name()).unwrap();
                            if p_anti != anti_index {
                                orphaned = Some(vec![
                                    p_anti,
                                    self.particle_index_by_name(self.particle(anti_index).anti_name())
                                        .unwrap(),
                                ]);
                            }
                        }
                    }
                }
            }
        }
        if let Some(mut orphans) = orphaned {
            orphans.sort();
            for orphan in orphans.iter().rev() {
                warn!(
                    "Particle `{}` orphaned due to replacement, removing.",
                    self.particles[*orphan].name
                );
                self.particles.shift_remove_index(*orphan);
            }
        }
    }

    pub fn push_vertex(
        &mut self,
        name: impl Into<String>,
        particles: Vec<String>,
        color: Vec<ColorExpression>,
        lorentz: Vec<String>,
        couplings: HashMap<(usize, usize), String>,
    ) -> Option<Vec<DiagnosticContext>> {
        let mut warnings = Vec::new();
        let name = name.into();
        let mut vertices = Vec::new();
        let partitioning = split_vertex(
            &name,
            &lorentz,
            &self.lorentz,
            couplings.iter().map(|((c, l), gc)| ((*c, *l), gc)),
            |gc| &self.couplings.get(gc).unwrap().order,
            &mut warnings,
        );
        for indices in partitioning.iter() {
            // For each partition, reduce the global set of Color / Lorentz expressions to those needed by the
            // partition and recalculate the `(c, l)` indices for the gauge couplings based on the new sets
            let reduced_lorentz: Vec<String> = lorentz
                .iter()
                .enumerate()
                .filter_map(|(i, l)| if indices.contains(&i) { Some(l.to_owned()) } else { None })
                .collect();
            let reduced_color: Vec<Expression<ColorAtom>> = couplings
                .keys()
                .filter_map(|(c, l)| if indices.contains(l) { Some(color[*c].clone()) } else { None })
                .collect();
            let reduced_couplings: HashMap<(usize, usize), String> = couplings
                .iter()
                .filter_map(|((c, l), gc)| {
                    if indices.contains(l) {
                        Some((
                            (
                                reduced_color.iter().position(|rc| *rc == color[*c]).unwrap(),
                                reduced_lorentz.iter().position(|rl| *rl == lorentz[*l]).unwrap(),
                            ),
                            gc.clone(),
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            let spin_map = if let Some(l) = reduced_lorentz.first() {
                self.lorentz.get(l).unwrap().spin_map.clone()
            } else {
                Vec::new()
            };
            let coupling_orders = if let Some(c) = reduced_couplings.values().next() {
                self.couplings.get(c).unwrap().order.clone()
            } else {
                HashMap::default()
            };
            vertices.push(Vertex {
                name: "".into(),
                particles: particles.clone(),
                color: reduced_color,
                lorentz: reduced_lorentz,
                couplings: reduced_couplings,

                coupling_orders,
                fermi_map: spin_map,
            });
        }
        let n = vertices.len();
        let mut splitting = HashMap::default();
        for (i, (mut v, indices)) in vertices.into_iter().zip(partitioning.into_iter()).enumerate() {
            let uname = if n == 1 { name.clone() } else { format!("{}_{}", name.clone(), i) };
            if n > 1 {
                splitting.insert(uname.clone(), indices);
            }
            v.name = uname.clone();
            match self.vertices.insert(uname, v) {
                None => (),
                Some(v) => warn!(
                    "The vertex `{}` appears multiple times in the model, overwriting previous.",
                    v.name
                ),
            }
        }
        self.splittings.insert(name, splitting);
        if warnings.is_empty() { None } else { Some(warnings) }
    }

    pub fn push_coupling(&mut self, name: impl Into<String>, value: CouplingValue, order: HashMap<String, usize>) {
        let name = name.into();
        match self.couplings.insert(name.clone(), Coupling { name, value, order }) {
            None => (),
            Some(c) => warn!(
                "The coupling `{}` appears multiple times in the model, overwriting previous.",
                c.name
            ),
        }
    }

    pub fn push_lorentz(
        &mut self,
        name: impl Into<String>,
        spins: Vec<i64>,
        structure: LorentzExpression,
    ) -> Result<(), Vec<DiagnosticContext>> {
        let name = name.into();
        let expr = structure.normalize();
        let rank = expr.rank();
        let spin_map = expr.spin_map();
        let mut errs = Vec::new();
        if let Some(r) = rank
            && let Ok(Some(s)) = spin_map
        {
            match self.lorentz.insert(
                name.clone(),
                Lorentz {
                    name,
                    spins,
                    structure: expr,
                    rank: r,
                    spin_map: s,
                },
            ) {
                None => (),
                Some(l) => warn!(
                    "The Lorentz structure `{}` appears multiple times in the model, overwriting previous.",
                    l.name
                ),
            }
        } else {
            if rank.is_none() {
                let split = expr.clone().split_by(LorentzExpression::ranks);
                let mut s = String::new();
                let mut spans = Vec::new();
                let n = split.expressions().len();
                for (i, e) in split.expressions().iter().enumerate() {
                    let start = s.chars().count();
                    match e {
                        LorentzExpression::Sum(exprs) => write!(s, "{} + ...", &exprs[0]).unwrap(),
                        x => write!(s, "{}", x).unwrap(),
                    };
                    spans.push((start..s.chars().count()).into());
                    if i + 1 != n {
                        s.push_str(" + ");
                    }
                }
                errs.push(DiagnosticContext::single(
                    &name,
                    &s,
                    AmbiguousLorentzRank::new(split.unique_keys().to_owned(), spans),
                ));
            }
            if let Ok(None) = spin_map {
                let split = expr.split_by(|e| e.spin_maps().unwrap());
                let mut s = String::new();
                let mut spans = Vec::new();
                let n = split.expressions().len();
                for (i, e) in split.expressions().iter().enumerate() {
                    let start = s.chars().count();
                    match e {
                        LorentzExpression::Sum(exprs) => write!(s, "{} + ...", &exprs[0]).unwrap(),
                        x => write!(s, "{}", x).unwrap(),
                    };
                    spans.push((start..s.chars().count()).into());
                    if i + 1 != n {
                        s.push_str(" + ");
                    }
                }
                errs.push(DiagnosticContext::single(
                    &name,
                    &s,
                    AmbiguousLorentzSpinMap::new(split.unique_keys().to_owned(), spans),
                ));
            } else if let Err(e) = spin_map {
                errs.push(DiagnosticContext::single(&name, &expr.to_string(), e));
            }
        }
        if errs.is_empty() { Ok(()) } else { Err(errs) }
    }

    pub fn push_parameter(
        &mut self,
        name: impl Into<String>,
        value: ParameterValue,
        texname: impl Into<String>,
        lha_block: Option<String>,
        lha_code: Option<Vec<usize>>,
    ) {
        let name = name.into();
        match self.parameters.insert(
            name.clone(),
            Parameter {
                name,
                value,
                texname: texname.into(),
                lha_block,
                lha_code,
            },
        ) {
            None => (),
            Some(p) => warn!(
                "The parameter `{}` appears multiple times in the model, overwriting previous.",
                p.name
            ),
        }
    }

    pub fn push_coupling_order(
        &mut self,
        name: impl Into<String>,
        expansion_order: i64,
        hierarchy: i64,
        perturbative_expansion: i64,
    ) {
        let name = name.into();
        match self.orders.insert(
            name.clone(),
            CouplingOrder {
                name,
                expansion_order,
                hierarchy,
                perturbative_expansion,
            },
        ) {
            None => (),
            Some(p) => warn!(
                "The coupling order `{}` appears multiple times in the model, overwriting previous.",
                p.name
            ),
        }
    }

    pub fn push_ct_parameter(
        &mut self,
        name: impl Into<String>,
        value: CTParameterValue,
        r#type: CTParameterType,
        texname: impl Into<String>,
    ) {
        let name = name.into();
        match self.ct_parameters.insert(
            name.clone(),
            CTParameter {
                name,
                value,
                r#type,
                texname: texname.into(),
            },
        ) {
            None => (),
            Some(p) => warn!(
                "The CT parameter `{}` appears multiple times in the model, overwriting previous.",
                p.name
            ),
        }
    }

    pub fn push_ct_vertex(
        &mut self,
        name: impl Into<String>,
        particles: Vec<String>,
        color: Vec<ColorExpression>,
        lorentz: Vec<String>,
        couplings: HashMap<(usize, usize, usize), String>,
        r#type: CTVertexType,
        loop_particles: Vec<Vec<Vec<String>>>,
    ) -> Option<Vec<DiagnosticContext>> {
        let mut warnings = Vec::new();
        let name = name.into();
        let mut vertices = Vec::new();
        let partitioning = split_vertex(
            &name,
            &lorentz,
            &self.lorentz,
            couplings.iter().map(|((c, l, _), gc)| ((*c, *l), gc)),
            |gc| &self.couplings.get(gc).unwrap().order,
            &mut warnings,
        );
        for indices in partitioning.iter() {
            // For each partition, reduce the global set of Color / Lorentz expressions to those needed by the
            // partition and recalculate the `(c, l)` indices for the gauge couplings based on the new sets
            let reduced_lorentz: Vec<String> = lorentz
                .iter()
                .enumerate()
                .filter_map(|(i, l)| if indices.contains(&i) { Some(l.to_owned()) } else { None })
                .collect();
            let reduced_color: Vec<Expression<ColorAtom>> = couplings
                .keys()
                .filter_map(|(c, l, _)| if indices.contains(l) { Some(color[*c].clone()) } else { None })
                .collect();
            let reduced_lp: Vec<Vec<Vec<String>>> = couplings
                .keys()
                .filter_map(|(_, l, lp)| if indices.contains(l) { Some(loop_particles[*lp].clone()) } else { None })
                .collect();
            let reduced_couplings: HashMap<(usize, usize, usize), String> = couplings
                .iter()
                .filter_map(|((c, l, lp), gc)| {
                    if indices.contains(l) {
                        Some((
                            (
                                reduced_color.iter().position(|rc| *rc == color[*c]).unwrap(),
                                reduced_lorentz.iter().position(|rl| *rl == lorentz[*l]).unwrap(),
                                reduced_lp.iter().position(|rlp| *rlp == loop_particles[*lp]).unwrap(),
                            ),
                            gc.clone(),
                        ))
                    } else {
                        None
                    }
                })
                .collect();
            let spin_map = if let Some(l) = reduced_lorentz.first() {
                self.lorentz.get(l).unwrap().spin_map.clone()
            } else {
                Vec::new()
            };
            let coupling_orders = if let Some(c) = reduced_couplings.values().next() {
                self.couplings.get(c).unwrap().order.clone()
            } else {
                HashMap::default()
            };
            vertices.push(CTVertex {
                name: "".into(),
                particles: particles.clone(),
                color: reduced_color,
                lorentz: reduced_lorentz,
                couplings: reduced_couplings,
                r#type,
                loop_particles: reduced_lp,

                coupling_orders,
                spin_map,
            });
        }
        let n = vertices.len();
        let mut splitting = HashMap::default();
        for (i, (mut v, indices)) in vertices.into_iter().zip(partitioning.into_iter()).enumerate() {
            let uname = if n == 1 { name.clone() } else { format!("{}_{}", name.clone(), i) };
            if n > 1 {
                splitting.insert(uname.clone(), indices);
            }
            v.name = uname.clone();
            match self.ct_vertices.insert(uname, v) {
                None => (),
                Some(v) => warn!(
                    "The vertex `{}` appears multiple times in the model, overwriting previous.",
                    v.name
                ),
            }
        }
        self.splittings.insert(name, splitting);
        if warnings.is_empty() { None } else { Some(warnings) }
    }

    /// Deduplicate vertices in the model, i.e. merge all vertices with identical particles, rank, spin connection and
    /// coupling powers. Returns a hash map containing the new vertex and all vertices which were merged into it.
    pub fn merge_vertices(&mut self) -> IndexMap<String, Vec<String>> {
        let mut mergings = IndexMap::default();
        let mut merged_vertices = IndexMap::default();
        let mut i = 1;
        for (_, vertices) in self
            .vertices
            .values()
            .into_group_map_by(|v| {
                (
                    v.particles.clone(),
                    v.coupling_orders.clone().into_iter().collect_vec(),
                    v.fermi_map.clone(),
                    self.lorentz.get(&v.lorentz[0]).unwrap().rank,
                )
            })
            .into_iter()
            .sorted_by_key(|(x, _)| x.clone())
        {
            if vertices.len() > 1 {
                mergings.insert(format!("V_M_{}", i), vertices.iter().map(|v| v.name.clone()).collect());
                let new_color = vertices
                    .iter()
                    .map(|v| v.color.clone())
                    .flatten()
                    .dedup()
                    .collect::<Vec<_>>();
                let new_lorentz = vertices
                    .iter()
                    .map(|v| v.lorentz.clone())
                    .flatten()
                    .dedup()
                    .collect::<Vec<_>>();
                let new_couplings = vertices
                    .iter()
                    .map(|v| {
                        v.couplings.iter().map(|((c, l), gc)| {
                            (
                                (
                                    new_color.iter().position(|nc| *nc == v.color[*c]).unwrap(),
                                    new_lorentz.iter().position(|nl| *nl == v.lorentz[*l]).unwrap(),
                                ),
                                gc.clone(),
                            )
                        })
                    })
                    .flatten()
                    .collect();
                merged_vertices.insert(
                    format!("V_M_{}", i),
                    Vertex {
                        name: format!("V_M_{}", i),
                        particles: vertices[0].particles.clone(),
                        fermi_map: vertices[0].fermi_map.clone(),
                        coupling_orders: vertices[0].coupling_orders.clone(),
                        color: new_color,
                        lorentz: new_lorentz,
                        couplings: new_couplings,
                    },
                );
                i += 1;
            } else {
                merged_vertices.insert(vertices[0].name.clone(), vertices[0].clone());
            }
        }
        self.vertices = merged_vertices;
        return mergings;
    }
}

impl ModelBase for UFOModel {
    type Particle = Particle;
    type Vertex = Vertex;

    fn particle(&self, index: usize) -> &Self::Particle {
        &self.particles[index]
    }

    fn particle_by_name(&self, name: impl AsRef<str>) -> Result<&Self::Particle, model::ModelError> {
        return self
            .particles
            .get(name.as_ref())
            .ok_or_else(|| ModelError::particle_not_found(name.as_ref()));
    }

    fn particle_index_by_name(&self, name: impl AsRef<str>) -> Result<usize, model::ModelError> {
        return self
            .particles
            .get_index_of(name.as_ref())
            .ok_or_else(|| ModelError::particle_not_found(name.as_ref()));
    }

    fn vertex(&self, index: usize) -> &Self::Vertex {
        &self.vertices[index]
    }

    fn particles(&self) -> impl ExactSizeIterator<Item = &Self::Particle> {
        self.particles.values()
    }

    fn vertices(&self) -> impl ExactSizeIterator<Item = &Self::Vertex> {
        self.vertices.values()
    }

    fn couplings(&self) -> impl ExactSizeIterator<Item = impl AsRef<str>> {
        self.orders.values().map(|c| &c.name)
    }

    fn supports_sign(&self) -> bool {
        true
    }
}

fn split_vertex<'a>(
    name: &str,
    lorentz: &[String],
    lorentz_map: &HashMap<String, Lorentz>,
    couplings: impl Iterator<Item = ((usize, usize), &'a String)> + Clone,
    coupling_orders: impl Fn(&'a str) -> &'a HashMap<String, usize>,
    warnings: &mut Vec<DiagnosticContext>,
) -> Vec<Vec<usize>> {
    // Assign each lorentz expression an index based on its rank
    let mut rank_partition = vec![0; lorentz.len()];
    let ranks = lorentz
        .iter()
        .map(|l| lorentz_map.get(l).unwrap().rank.clone())
        .collect::<Vec<_>>();
    let mut unique_ranks = ranks.clone();
    unique_ranks.sort();
    unique_ranks.dedup();
    for (i, r) in ranks.into_iter().enumerate() {
        rank_partition[i] = unique_ranks.iter().position(|x| *x == r).unwrap();
    }
    let mut partitioning: HashMap<usize, Vec<usize>> = HashMap::default();
    for (i, r_index) in rank_partition.iter().enumerate() {
        if let Some(v) = partitioning.get_mut(r_index) {
            v.push(i);
        } else {
            partitioning.insert(*r_index, vec![i]);
        }
    }
    if partitioning.len() > 1 {
        let mut s = String::new();
        let mut spans = Vec::new();
        for (i, part) in partitioning.values().enumerate() {
            let ((c, l), gc) = couplings.clone().find(|((_, l), _)| part.contains(l)).unwrap();
            let start = s.chars().count();
            write!(s, "{} * C{} * L{}", gc, index_super(c as i64), index_super(l as i64)).unwrap();
            if part.len() > 1 {
                s.push_str(" + ...");
            }
            spans.push((start..s.chars().count()).into());
            if i + 1 != partitioning.len() {
                s.push_str(" + ");
            }
        }
        warnings.push(DiagnosticContext::single(
            name,
            s,
            AmbiguousVertexRank::new(unique_ranks, spans),
        ));
    }
    // Assign each lorentz expression an index based on its spin map
    let mut map_partition = vec![0; lorentz.len()];
    let maps = lorentz
        .iter()
        .map(|l| lorentz_map.get(l).unwrap().spin_map.clone())
        .collect::<Vec<_>>();
    let mut unique_maps = maps.clone();
    unique_maps.sort();
    unique_maps.dedup();
    for (i, r) in maps.into_iter().enumerate() {
        map_partition[i] = unique_maps.iter().position(|x| *x == r).unwrap();
    }
    let mut partitioning: HashMap<usize, Vec<usize>> = HashMap::default();
    for (i, m_index) in map_partition.iter().enumerate() {
        if let Some(v) = partitioning.get_mut(m_index) {
            v.push(i);
        } else {
            partitioning.insert(*m_index, vec![i]);
        }
    }
    if partitioning.len() > 1 {
        let mut s = String::new();
        let mut spans = Vec::new();
        for (i, part) in partitioning.values().enumerate() {
            let ((c, l), gc) = couplings.clone().find(|((_, l), _)| part.contains(l)).unwrap();
            let start = s.chars().count();
            write!(s, "{} * C{} * L{}", gc, index_super(c as i64), index_super(l as i64)).unwrap();
            if part.len() > 1 {
                s.push_str(" + ...");
            }
            spans.push((start..s.chars().count()).into());
            if i + 1 != partitioning.len() {
                s.push_str(" + ");
            }
        }
        warnings.push(DiagnosticContext::single(
            name,
            s,
            AmbiguousVertexSpinMap::new(unique_maps, spans),
        ));
    }

    // Partition the gauge couplings such that every coupling per partition has the same coupling map
    let mut coupling_partition: HashMap<Vec<(String, usize)>, Vec<usize>> = HashMap::default();
    for (i, (_, gc)) in couplings.clone().enumerate() {
        let key = coupling_orders(gc).clone().into_iter().collect::<Vec<_>>();
        match coupling_partition.get_mut(&key) {
            Some(v) => v.push(i),
            None => {
                coupling_partition.insert(key, vec![i]);
            }
        }
    }
    if coupling_partition.len() > 1 {
        let mut s = String::new();
        let mut spans = Vec::new();
        let mut unique_orders = Vec::new();
        for (i, (d, part)) in coupling_partition.iter().enumerate() {
            unique_orders.push(HashMap::<String, usize>::from_iter(d.into_iter().cloned()));
            let start = s.chars().count();
            let ((c, l), gc) = couplings.clone().nth(part[0]).unwrap();
            write!(s, "{} * C{} * L{}", gc, index_super(c as i64), index_super(l as i64)).unwrap();
            if part.len() > 1 {
                s.push_str(" + ...");
            }
            spans.push((start..s.chars().count()).into());
            if i + 1 != coupling_partition.len() {
                s.push_str(" + ");
            }
        }
        warnings.push(DiagnosticContext::single(
            name,
            s,
            AmbiguousCouplingOrder::new(unique_orders, spans),
        ));
    }
    // Combine rank and spin map indices to partition the Lorentz expressions such that the `(r, m)` entry
    // has the indices of all Lorentz expressions with rank `r` and spin map `m`
    let mut lorentz_partitioning: HashMap<(usize, usize), Vec<usize>> = HashMap::default();
    for (i, (r_index, m_index)) in rank_partition.iter().zip(map_partition.iter()).enumerate() {
        if let Some(v) = lorentz_partitioning.get_mut(&(*r_index, *m_index)) {
            v.push(i);
        } else {
            lorentz_partitioning.insert((*r_index, *m_index), vec![i]);
        }
    }

    // Combine all splitting criteria
    let mut partitioning = Vec::new();
    for indices in coupling_partition.into_values() {
        let mut tmp = vec![Vec::new(); lorentz_partitioning.len()];
        for i in indices {
            for (k, lor) in lorentz_partitioning.values().enumerate() {
                if lor.contains(&i) {
                    tmp[k].push(i);
                }
            }
        }
        for v in tmp {
            if !v.is_empty() {
                partitioning.push(v);
            }
        }
    }
    partitioning
}
