//! Public interface objects for the internal representation of diagrams.

use crate::{
    diagram::{Diagram, Leg, Propagator, Vertex},
    util::HashMap,
};
use either::Either;
use either::for_both;
use itertools::Itertools;
use model::{Model, ModelBase, ParticleBase, ParticleColor, VertexBase};
use std::borrow::Borrow;
use std::fmt::Write;
use std::hash::Hash;

/// Public interface object of a [`Diagram`].
pub struct DiagramView<'a, M> {
    pub(crate) model: &'a Model<M>,
    pub(crate) diagram: &'a Diagram<M>,
    pub(crate) momentum_labels: &'a Vec<String>,
}

#[cfg(feature = "_internal_api")]
impl<'a, M: ModelBase> DiagramView<'a, M> {
    pub fn new(model: &'a Model<M>, diagram: &'a Diagram<M>, momentum_labels: &'a Vec<String>) -> Self {
        return Self {
            model,
            diagram,
            momentum_labels,
        };
    }

    pub fn diagram(&self) -> &Diagram<M> {
        return self.diagram;
    }
}

impl<'a, M: ModelBase> DiagramView<'a, M> {
    #[cfg(not(feature = "_internal_api"))]
    pub(crate) fn new(model: &'a Model<M>, diagram: &'a Diagram<M>, momentum_labels: &'a Vec<String>) -> Self {
        return Self {
            model,
            diagram,
            momentum_labels,
        };
    }

    /// Get an iterator over the incoming legs.
    pub fn incoming<'s>(&'s self) -> impl Iterator<Item = LegView<'s, M>> + use<'s, M> {
        return self.diagram.incoming_legs.iter().enumerate().map(|(i, p)| LegView {
            model: self.model,
            diagram: self,
            leg: p,
            leg_index: i,
            invert_particle: false,
            invert_momentum: false,
        });
    }

    /// Get an iterator over the outgoing legs.
    pub fn outgoing<'s>(&'s self) -> impl Iterator<Item = LegView<'s, M>> + use<'s, M> {
        return self.diagram.outgoing_legs.iter().enumerate().map(|(i, p)| LegView {
            model: self.model,
            diagram: self,
            leg: p,
            leg_index: i + self.diagram.incoming_legs.len(),
            invert_particle: true,
            invert_momentum: false,
        });
    }

    /// Get an iterator over the incoming and outgoing legs.
    pub fn legs<'s>(&'s self) -> impl Iterator<Item = LegView<'s, M>> + use<'s, M> {
        return self.incoming().chain(self.outgoing());
    }

    /// Get an iterator over the internal propagators.
    pub fn propagators<'s>(&'s self) -> impl Iterator<Item = PropagatorView<'s, M>> + use<'s, M> {
        return self
            .diagram
            .propagators
            .iter()
            .enumerate()
            .map(|(i, p)| PropagatorView {
                model: self.model,
                diagram: self,
                propagator: p,
                index: i,
                invert: false,
            });
    }

    /// Get the `index`-th internal propagator.
    pub fn propagator<'s>(&'s self, index: usize) -> PropagatorView<'s, M> {
        return PropagatorView {
            model: self.model,
            diagram: self,
            propagator: &self.diagram.propagators[index],
            index,
            invert: false,
        };
    }

    /// Get the `index`-th internal vertex.
    pub fn vertex<'s>(&'s self, index: usize) -> VertexView<'s, M> {
        return VertexView {
            model: self.model,
            diagram: self,
            vertex: &self.diagram.vertices[index],
            index,
        };
    }

    /// Get an iterator over the internal vertices.
    pub fn vertices<'s>(&'s self) -> impl Iterator<Item = VertexView<'s, M>> + use<'s, M> {
        return self.diagram.vertices.iter().enumerate().map(|(i, v)| VertexView {
            model: self.model,
            diagram: self,
            vertex: v,
            index: i,
        });
    }

    /// Get an iterator over the vertices belonging to the `index`-th loop.
    pub fn loop_vertices<'s>(&'s self, index: usize) -> impl Iterator<Item = VertexView<'s, M>> + use<'s, M> {
        let loop_index = self.n_ext() + index;
        return self.diagram.vertices.iter().enumerate().filter_map(move |(i, v)| {
            if v.propagators
                .iter()
                .any(|j| *j >= 0 && self.diagram.propagators[*j as usize].momentum[loop_index] != 0)
            {
                Some(VertexView {
                    model: self.model,
                    diagram: self,
                    vertex: v,
                    index: i,
                })
            } else {
                None
            }
        });
    }

    /// Get an iterator over the propagators belonging to the `index`-th loop.
    pub fn chord<'s>(&'s self, index: usize) -> impl Iterator<Item = PropagatorView<'s, M>> + use<'s, M> {
        let loop_index = self.n_ext() + index;
        return self
            .diagram
            .propagators
            .iter()
            .enumerate()
            .filter_map(
                move |(i, prop)| {
                    if prop.momentum[loop_index] != 0 { Some(self.propagator(i)) } else { None }
                },
            );
    }

    /// Get the number of propagators which are part of loop `index`.
    pub fn loopsize(&self, index: usize) -> usize {
        let loop_index = self.n_ext() + index;
        return self
            .diagram
            .propagators
            .iter()
            .filter(|prop| prop.momentum[loop_index] != 0)
            .count();
    }

    /// Get an iterator over the bridge propagators of the diagram.
    pub fn bridges<'s>(&'s self) -> impl Iterator<Item = PropagatorView<'s, M>> + use<'s, M> {
        return self.diagram.bridges.iter().map(|i| self.propagator(*i));
    }

    /// Get the number of external legs.
    pub fn n_ext(&self) -> usize {
        return self.diagram.incoming_legs.len() + self.diagram.outgoing_legs.len();
    }

    /// Get the diagram's symmetry factor.
    pub fn symmetry_factor(&self) -> usize {
        return self.diagram.vertex_symmetry * self.diagram.propagator_symmetry;
    }

    /// Get the diagram's order in the given coupling.
    pub fn order<Q>(&self, coupling: &Q) -> usize
    where
        Q: Hash + Eq,
        String: Borrow<Q>,
    {
        return self.vertices().map(|v| v.interaction().order(coupling)).sum::<usize>();
    }

    /// Get a map of the diagram's orders in all present couplings.
    pub fn orders(&self) -> HashMap<String, usize> {
        let mut result = HashMap::default();
        for v in self.vertices() {
            for (coupling, power) in v.interaction().coupling_orders().iter() {
                if result.contains_key(coupling) {
                    *result.get_mut(coupling).unwrap() += power;
                } else {
                    result.insert(coupling.clone(), *power);
                }
            }
        }
        return result;
    }

    /// Count the number of propagators in the diagram for which the particle name is in `particles`.
    pub fn count_particles(&self, particles: &[impl PartialEq<str>]) -> usize {
        return self
            .propagators()
            .filter(|p| particles.iter().any(|ref_part| ref_part == p.particle().name()))
            .count();
    }

    /// Count the number of vertices in the diagram for which the interaction matches `particles`. '_' can be used as
    /// a wildcard, matching every particle.
    pub fn count_vertices<'q, S>(&'q self, particles: &'q [S]) -> usize
    where
        S: PartialEq<str> + Ord,
    {
        return self.vertices().filter(|v| v.match_particles(particles.iter())).count();
    }

    pub fn model(&self) -> &'a M {
        self.model
    }

    #[cfg(any(feature = "check_momenta", test, debug_assertions))]
    pub(crate) fn check_momenta(&self) {
        if self.diagram.vertices.is_empty() {
            return;
        }
        let n_momenta = for_both!(self.vertex(0).propagators().next().unwrap(), p => p.momentum().len());
        for v in self.vertices() {
            let p_tot = v
                .propagators()
                .map(|p| for_both!(p, p => p.momentum()))
                .fold(vec![0; n_momenta], |acc, p| {
                    acc.iter().zip(p.iter()).map(|(x, y)| *x + *y).collect()
                });
            assert!(
                p_tot.iter().all(|x| *x == 0)
                    || (p_tot.iter().take(self.diagram.incoming_legs.len()).all(|x| *x == 1)
                        && p_tot
                            .iter()
                            .skip(self.diagram.incoming_legs.len())
                            .take(self.diagram.outgoing_legs.len())
                            .all(|x| *x == -1))
            );
        }
    }

    /// Get the diagram's relative sign.
    pub fn sign(&self) -> i8 {
        return self.diagram.sign;
    }

    fn trace_fermi_line(
        &self,
        vertex: VertexView<M>,
        ray: usize,
        visited_props: &mut [bool],
        visited_legs: &mut [bool],
    ) -> usize {
        let initial_vertex = vertex.index;
        let mut to_visit: Vec<VertexView<M>> = vec![vertex];
        let mut in_ray = ray;
        while let Some(current) = to_visit.pop() {
            let out_ray = current.interaction().fermi_map(in_ray);
            let out_prop = current.propagators_ordered().nth(out_ray as usize).unwrap();
            match out_prop {
                Either::Left(leg) => {
                    if visited_legs[leg.leg_index] {
                        continue;
                    }
                    visited_legs[leg.leg_index] = true;
                    return leg.leg_index;
                }
                Either::Right(prop) => {
                    if visited_props[prop.index] {
                        continue;
                    }
                    visited_props[prop.index] = true;
                    if prop.propagator.vertices[0] == current.index {
                        in_ray = prop.ray_index_ordered(if prop.invert { 0 } else { 1 });
                        to_visit.push(self.vertex(prop.propagator.vertices[1]));
                    } else {
                        in_ray = prop.ray_index_ordered(if prop.invert { 1 } else { 0 });
                        to_visit.push(self.vertex(prop.propagator.vertices[0]));
                    }
                }
            }
        }
        return initial_vertex;
    }

    pub(crate) fn calculate_sign(&self) -> i8 {
        if self.diagram.vertices.is_empty() {
            return 1;
        }
        let mut visited_legs = vec![false; self.n_ext()];
        let mut visited_props = vec![false; self.diagram.propagators.len()];
        let mut external_fermions = Vec::new();
        for leg in self.incoming().chain(self.outgoing()) {
            let vertex = leg.vertex();
            let ray = leg.ray_index_ordered();
            if visited_legs[leg.leg_index] || !leg.particle().is_fermi() {
                continue;
            }
            visited_legs[leg.leg_index] = true;
            let final_leg = self.trace_fermi_line(vertex, ray, &mut visited_props, &mut visited_legs);
            if leg.leg_index < final_leg {
                external_fermions.push(leg.leg_index);
                external_fermions.push(final_leg);
            } else {
                external_fermions.push(final_leg);
                external_fermions.push(leg.leg_index);
            }
        }
        let mut n_ext_swap: usize = 0;
        for i in 0..external_fermions.len() {
            for j in i + 1..external_fermions.len() {
                if external_fermions[i] > external_fermions[j] {
                    n_ext_swap += 1;
                }
            }
        }
        let mut fermi_loops: usize = 0;
        for prop in self.propagators() {
            if visited_props[prop.index] || !prop.particle().is_fermi() {
                continue;
            }
            if prop.propagator.vertices[0] == prop.propagator.vertices[1] {
                fermi_loops += 1;
                visited_props[prop.index] = true;
                continue;
            }
            let vertex = prop.vertex(1);
            let ray = prop.ray_index_ordered(1);
            let _ = self.trace_fermi_line(vertex, ray, &mut visited_props, &mut visited_legs);
            fermi_loops += 1;
        }
        return if (n_ext_swap + fermi_loops) % 2 == 0 { 1 } else { -1 };
    }
}

impl<M: ModelBase> DiagramView<'_, M>
where
    M::Particle: ParticleColor,
{
    /// Check whether loop `index` is a color tadpole, i.e. only a single colored propagator is attached to this loop.
    pub fn color_tadpole(&self, index: usize) -> bool {
        let momentum_index = self.n_ext() + index;
        return self
            .loop_vertices(index)
            .map(|v| {
                v.propagators()
                    .filter(|p| {
                        for_both!(p, p => p.momentum()[momentum_index]) == 0 // Only propagators not part of loop `index`
                            && for_both!(p, p => p.particle().color()).abs() > 1 // Non-trivial color representation
                    })
                    .count()
            })
            .sum::<usize>()
            == 1;
    }
}

impl<M: ModelBase> std::fmt::Display for DiagramView<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        writeln!(f, "Diagram {{")?;
        write!(f, "    Process: ")?;
        for incoming in self.incoming() {
            write!(f, "{} ", incoming.particle().name())?;
        }
        write!(f, "-> ")?;
        for outgoing in self.outgoing() {
            write!(f, "{} ", outgoing.particle().name())?;
        }
        writeln!(f)?;
        write!(f, "    Vertices: [ ")?;
        for vertex in self.vertices() {
            write!(f, "{} ", vertex)?;
        }
        writeln!(f, "]")?;
        writeln!(f, "    Legs: [")?;
        for leg in self.incoming() {
            writeln!(f, "        {}", leg)?;
        }
        for leg in self.outgoing() {
            writeln!(f, "        {}", leg)?;
        }
        writeln!(f, "    ]")?;
        writeln!(f, "    Propagators: [")?;
        for propagator in self.propagators() {
            writeln!(f, "        {}", propagator)?;
        }
        writeln!(f, "    ]")?;
        writeln!(
            f,
            "    SymmetryFactor: 1/{}",
            self.diagram.vertex_symmetry * self.diagram.propagator_symmetry
        )?;
        writeln!(
            f,
            "    Sign: {}",
            match self.diagram.sign {
                1 => "+",
                -1 => "-",
                _ => "0",
            }
        )?;
        writeln!(f, "}}")?;
        Ok(())
    }
}

/// Public interface of an external [`Leg`].
pub struct LegView<'a, M> {
    pub(crate) model: &'a Model<M>,
    pub(crate) diagram: &'a DiagramView<'a, M>,
    pub(crate) leg: &'a Leg,
    pub(crate) leg_index: usize,
    pub(crate) invert_particle: bool,
    pub(crate) invert_momentum: bool,
}

impl<M> Copy for LegView<'_, M> {}

impl<M> Clone for LegView<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, M: ModelBase> LegView<'a, M> {
    #[cfg(feature = "_internal_api")]
    pub fn leg(&self) -> &Leg {
        return self.leg;
    }

    /// Get the ID of the leg, i.e. the index in the list of external legs.
    pub fn id(&self) -> usize {
        return self.leg_index;
    }

    /// Get the vertex the leg is attached to.
    pub fn vertex(&self) -> VertexView<'a, M> {
        return self.diagram.vertex(self.leg.vertex);
    }

    /// Get the particle assigned to the leg
    pub fn particle(&self) -> &'a M::Particle {
        return if self.invert_particle {
            self.model.anti_particle(self.leg.particle)
        } else {
            self.model.particle(self.leg.particle)
        };
    }

    /// Get the external leg's ray index, i.e. the index of the leg of the vertex to which the external leg is
    /// connected to (_from the vertex perspective_).
    pub fn ray_index(&self) -> usize {
        return self.diagram.diagram.vertices[self.leg.vertex]
            .propagators
            .iter()
            .position(|p| (*p + self.diagram.n_ext() as isize) as usize == self.leg_index)
            .unwrap();
    }

    /// Get the external leg's ray index, i.e. the index of the leg of the vertex to which the external leg is
    /// connected to (_from the vertex perspective_). The ray index is given with respect to the propagators ordered
    /// as in the interaction vertex.
    pub fn ray_index_ordered(&self) -> usize {
        return self
            .vertex()
            .propagators_ordered()
            .position(|p| p.left().map(|l| l.leg_index) == Some(self.leg_index))
            .unwrap();
    }

    /// Get the internal representation of the momentum flowing through the leg.
    pub fn momentum(&self) -> Vec<i8> {
        return if self.invert_momentum {
            self.leg.momentum.iter().map(|x| -*x).collect_vec()
        } else {
            self.leg.momentum.clone()
        };
    }

    /// Get the string-formatted momentum flowing through the leg.
    pub fn momentum_str(&self) -> String {
        let mut result = String::with_capacity(5 * self.diagram.momentum_labels.len());
        let mut first: bool = true;
        for (i, coefficient) in self.leg.momentum.iter().enumerate() {
            if *coefficient == 0 {
                continue;
            }
            match *coefficient * if self.invert_momentum { -1 } else { 1 } {
                1 => {
                    if !first {
                        write!(&mut result, "+").unwrap();
                    } else {
                        first = false;
                    }
                    write!(&mut result, "{}", self.diagram.momentum_labels[i]).unwrap();
                }
                -1 => {
                    write!(&mut result, "-{}", self.diagram.momentum_labels[i]).unwrap();
                }
                x if x < 0 => write!(&mut result, "-{}*{}", x.abs(), self.diagram.momentum_labels[i]).unwrap(),
                x => write!(&mut result, "{}*{}", x, self.diagram.momentum_labels[i]).unwrap(),
            }
        }
        if result.is_empty() {
            result.push('0');
        }
        result.shrink_to_fit();
        return result;
    }
}

impl<M: ModelBase> std::fmt::Display for LegView<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.leg_index >= self.diagram.diagram.incoming_legs.len() {
            write!(
                f,
                "{}: {}[{} -> ], p = {},",
                self.leg_index,
                self.particle().name(),
                self.leg.vertex,
                self.momentum_str()
            )?;
        } else {
            write!(
                f,
                "{}: {}[-> {}], p = {},",
                self.leg_index,
                self.particle().name(),
                self.leg.vertex,
                self.momentum_str()
            )?;
        }
        Ok(())
    }
}

/// Public interface of an internal [`Propagator`].
pub struct PropagatorView<'a, M> {
    pub(crate) model: &'a Model<M>,
    pub(crate) diagram: &'a DiagramView<'a, M>,
    pub(crate) propagator: &'a Propagator,
    pub(crate) index: usize,
    pub(crate) invert: bool,
}

impl<M> Copy for PropagatorView<'_, M> {}

impl<M> Clone for PropagatorView<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, M: ModelBase> PropagatorView<'a, M> {
    #[cfg(feature = "_internal_api")]
    pub fn propagator(&self) -> &Propagator {
        return self.propagator;
    }

    /// Normalize the propagator, i.e. get an inverted version of it if it carries an anti particle.
    pub fn normalize(&self) -> PropagatorView<'a, M> {
        return if self.particle().is_anti() {
            Self {
                model: self.model,
                diagram: self.diagram,
                propagator: self.propagator,
                index: self.index,
                invert: !self.invert,
            }
        } else {
            self.clone()
        };
    }

    /// Get an inverted version of the propagator.
    pub fn invert(&self) -> PropagatorView<'a, M> {
        Self {
            model: self.model,
            diagram: self.diagram,
            propagator: self.propagator,
            index: self.index,
            invert: !self.invert,
        }
    }

    /// Get an iterator over the vertices connected by the propagator.
    pub fn vertices(&self) -> impl Iterator<Item = VertexView<'a, M>> + use<'a, M> {
        return if self.invert {
            [
                self.diagram.vertex(self.propagator.vertices[1]),
                self.diagram.vertex(self.propagator.vertices[0]),
            ]
            .into_iter()
        } else {
            [
                self.diagram.vertex(self.propagator.vertices[0]),
                self.diagram.vertex(self.propagator.vertices[1]),
            ]
            .into_iter()
        };
    }

    /// Get the `index`-th vertex connected to the propagator.
    pub fn vertex(&self, index: usize) -> VertexView<'a, M> {
        let i = if self.invert { 1 - index } else { index };
        return self.diagram.vertex(self.propagator.vertices[i]);
    }

    /// Get the particle assigned to the propagator.
    pub fn particle(&self) -> &'a M::Particle {
        return if self.invert {
            self.model.anti_particle(self.propagator.particle)
        } else {
            self.model.particle(self.propagator.particle)
        };
    }

    /// Get the propagators ray index with respect to the `index`-th vertex it is connected to, i.e. the index of the
    /// leg of the `index`-th vertex to which the propagator is connected to.
    pub fn ray_index(&self, index: usize) -> usize {
        let i = if self.invert { 1 - index } else { index };
        let pos = self.diagram.diagram.vertices[self.propagator.vertices[i]]
            .propagators
            .iter()
            .position(|p| *p == self.index as isize)
            .unwrap();
        return if self.propagator.vertices[0] == self.propagator.vertices[1] {
            // If the propagator is a self-loop, the vertex' propagator list contains `self.index` twice - at `pos` and at `pos+1`.
            // Since the direction of a self-loop is always ambiguous, it is fixed such that it always runs from the leg at `pos`
            // to the leg at `pos+1`.
            pos + i
        } else {
            pos
        };
    }

    /// Get the propagators ray index with respect to the `index`-th vertex it is connected to, i.e. the index of the
    /// leg of the `index`-th vertex to which the propagator is connected to. The ray index is given with respect to the
    /// propagators ordered as in the interaction vertex.
    pub fn ray_index_ordered(&self, index: usize) -> usize {
        let mut seen = false;
        return self
            .vertex(index)
            .propagators_ordered()
            .position(|p| {
                if let either::Right(p) = p
                    && p.index == self.index
                {
                    if self.propagator.vertices[0] == self.propagator.vertices[1] {
                        if index == 1 {
                            if p.particle().is_self_anti() {
                                if !seen {
                                    seen = true;
                                    return false;
                                } else {
                                    return true;
                                }
                            } else {
                                return !p.particle().is_anti();
                            }
                        } else {
                            if p.particle().is_self_anti() {
                                return true;
                            } else {
                                return p.particle().is_anti();
                            }
                        }
                    } else {
                        return true;
                    }
                } else {
                    false
                }
            })
            .unwrap();
    }

    /// Get the internal representation of the momentum flowing through the propagator.
    pub fn momentum(&self) -> Vec<i8> {
        return if self.invert {
            self.propagator.momentum.iter().map(|x| -*x).collect_vec()
        } else {
            self.propagator.momentum.clone()
        };
    }

    /// Get the string-formatted momentum flowing through the propagator.
    pub fn momentum_str(&self) -> String {
        let momentum_labels = self.diagram.momentum_labels;
        let mut result = String::with_capacity(5 * momentum_labels.len());
        let mut first: bool = true;
        for (i, coefficient) in self.propagator.momentum.iter().enumerate() {
            if *coefficient == 0 {
                continue;
            }
            let sign;
            if first {
                sign = "";
                first = false;
            } else {
                sign = "+";
            }
            match *coefficient * if self.invert { -1 } else { 1 } {
                1 => write!(&mut result, "{}{}", sign, momentum_labels[i]).unwrap(),
                -1 => write!(&mut result, "-{}", momentum_labels[i]).unwrap(),
                x if x < 0 => write!(&mut result, "-{}*{}", x.abs(), momentum_labels[i]).unwrap(),
                x => write!(&mut result, "{}{}*{}", sign, x, momentum_labels[i]).unwrap(),
            }
        }
        if result.is_empty() {
            result.push('0');
        }
        result.shrink_to_fit();
        return result;
    }
}

impl<M: ModelBase> std::fmt::Display for PropagatorView<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        if self.invert {
            write!(
                f,
                "{}[{} -> {}], p = {},",
                self.particle().name(),
                self.propagator.vertices[1],
                self.propagator.vertices[0],
                self.momentum_str()
            )?;
        } else {
            write!(
                f,
                "{}[{} -> {}], p = {},",
                self.particle().name(),
                self.propagator.vertices[0],
                self.propagator.vertices[1],
                self.momentum_str()
            )?;
        }
        Ok(())
    }
}

/// Public interface of an internal [`Vertex`].
pub struct VertexView<'a, M> {
    pub(crate) model: &'a Model<M>,
    pub(crate) diagram: &'a DiagramView<'a, M>,
    pub(crate) vertex: &'a Vertex,
    pub(crate) index: usize,
}

impl<M> Copy for VertexView<'_, M> {}

impl<M> Clone for VertexView<'_, M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, M: ModelBase> VertexView<'a, M>
where
    Self: 'a,
{
    #[cfg(feature = "_internal_api")]
    pub fn vertex(&self) -> &Vertex {
        return self.vertex;
    }

    /// Get an iterator over the propagators connected to the vertex.
    pub fn propagators(&self) -> impl Iterator<Item = Either<LegView<'a, M>, PropagatorView<'a, M>>> + use<'a, M> {
        let m = self.model;
        let diag = self.diagram;
        let index = self.index;
        let v = self.vertex;
        return v.propagators.iter().enumerate().map(move |(i, prop)| {
            if *prop >= 0 {
                Either::Right(PropagatorView {
                    model: m,
                    diagram: diag,
                    propagator: &diag.diagram.propagators[*prop as usize],
                    index: *prop as usize,
                    invert: (diag.diagram.propagators[*prop as usize].vertices[0] == index
                        && diag.diagram.propagators[*prop as usize].vertices[1] != index)
                        || (i > 0 && v.propagators[i - 1] == v.propagators[i]),
                })
            } else {
                let index = (*prop + diag.n_ext() as isize) as usize;
                let leg = if index < diag.diagram.incoming_legs.len() {
                    &diag.diagram.incoming_legs[index]
                } else {
                    &diag.diagram.outgoing_legs[index - diag.diagram.incoming_legs.len()]
                };
                Either::Left(LegView {
                    model: m,
                    diagram: diag,
                    leg,
                    leg_index: index,
                    invert_particle: false,
                    invert_momentum: index >= diag.diagram.incoming_legs.len(),
                })
            }
        });
    }

    /// Get an iterator over the propagators connected to the vertex ordered like the particles in the interaction.
    pub fn propagators_ordered(
        &self,
    ) -> impl Iterator<Item = Either<LegView<'a, M>, PropagatorView<'a, M>>> + use<'a, M> {
        let views = self.propagators().collect_vec();
        let mut seen = vec![false; views.len()];
        return self.model.vertex(self.vertex.interaction).particles().iter().map(
            move |ref_particle| -> Either<LegView<'_, M>, PropagatorView<'_, M>> {
                for (i, part) in views
                    .iter()
                    .map(|view| either::for_both!(view, p => p.particle()))
                    .enumerate()
                {
                    if !seen[i] && part.name() == ref_particle.as_ref() {
                        seen[i] = true;
                        return views[i].clone();
                    } else {
                        continue;
                    }
                }
                unreachable!();
            },
        );
    }

    /// Get the interaction assigned to the vertex.
    pub fn interaction(&self) -> &'a M::Vertex {
        return self.model.vertex(self.vertex.interaction);
    }

    /// Check whether the given particle names match the interaction of the vertex. "_" can be used as a wildcard to
    /// match all particles.
    pub fn match_particles<'q, S>(&self, query: impl IntoIterator<Item = &'q S>) -> bool
    where
        S: 'q + PartialEq<str> + Ord,
    {
        return self.interaction().match_particles(query);
    }

    /// Same as `match_particles`, but each entry in the query is a list of particle names. Each combination of
    /// particle names is then tested with `match_particles`.
    pub fn match_particle_combinations<'q, S>(&self, query: &[impl Iterator<Item = &'q S> + Clone]) -> bool
    where
        S: 'q + PartialEq<str> + Ord,
    {
        if query.len() != self.interaction().particles().len() {
            return false;
        }
        return query
            .iter()
            .map(|it| it.clone().into_iter())
            .multi_cartesian_product()
            .any(|q| self.interaction().match_particles(q.iter().map(|s| *s)));
    }

    /// Get the vertex' internal ID
    pub fn id(&self) -> usize {
        return self.index;
    }
}

impl<M: ModelBase> std::fmt::Display for VertexView<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}[ {}: ", self.index, self.model.vertex(self.vertex.interaction).name())?;
        for p in self.model.vertex(self.vertex.interaction).particles().iter() {
            write!(f, "{} ", p.as_ref())?;
        }
        write!(f, "]")?;
        Ok(())
    }
}
