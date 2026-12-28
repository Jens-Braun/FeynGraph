use std::{collections::BTreeSet, iter::once};

use feyngraph_core::diagram::DiagramSelector;
use iced::{
    Center, Fill, Task, Widget,
    widget::{column, row, space},
};
use model::ModelBase;

use super::{
    SPACING,
    model::Model,
    picker::{FieldMessage, ParticleField},
};
use crate::{settings::field, ui};

const COUNTS_WIDTH: f32 = 56.;
const WILDCARD: &str = "_";

#[derive(Debug, Clone, Default)]
pub struct Selection {
    opi_components: Vec<usize>,
    self_loops: Vec<usize>,
    tadpoles: Vec<usize>,
    on_shell: bool,
    coupling_powers: Vec<(String, Vec<usize>)>,
    propagators: Vec<(String, Vec<usize>)>,
    vertices: Vec<(Vec<String>, Vec<usize>)>,
    vertex_degrees: Vec<(usize, Vec<usize>)>,
}

impl Selection {
    pub fn selector<M: ModelBase>(self) -> DiagramSelector<M> {
        let mut selector = DiagramSelector::new();
        for count in self.opi_components {
            selector.select_opi_components(count);
        }
        for count in self.self_loops {
            selector.select_self_loops(count);
        }
        for count in self.tadpoles {
            selector.select_tadpoles(count);
        }
        if self.on_shell {
            selector.select_on_shell();
        }
        for (coupling, power) in expand(self.coupling_powers) {
            selector.select_coupling_power(&coupling, power);
        }
        for (particle, count) in expand(self.propagators) {
            selector.select_propagator_count(&particle, count);
        }
        for (particles, count) in expand(self.vertices) {
            selector.select_vertex_count(particles, count);
        }
        for (degree, count) in expand(self.vertex_degrees) {
            selector.select_vertex_degree(degree, count);
        }
        selector
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Topology {
    OpiComponents,
    SelfLoops,
    Tadpoles,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum List {
    Couplings,
    Propagators,
    Vertices,
    Degrees,
}

#[derive(Debug, Clone)]
pub enum Message {
    Topology(Topology, String),
    OnShell(bool),
    Add(List),
    Remove(List, usize),
    Counts(List, usize, String),
    Coupling(usize, String),
    Propagator(usize, FieldMessage),
    Vertex(usize, FieldMessage),
    Degree(usize, usize),
}

struct Row<K> {
    key: K,
    counts: String,
}

impl<K> Row<K> {
    fn new(key: K) -> Self { Self { key, counts: String::new() } }

    fn select<T>(&self, key: impl FnOnce(&K) -> Option<T>) -> Option<(T, Vec<usize>)> {
        let counts = parse(&self.counts).filter(|counts| !counts.is_empty())?;
        Some((key(&self.key)?, counts))
    }
}

#[derive(Default)]
pub struct Selectors {
    opi_components: String,
    self_loops: String,
    tadpoles: String,
    on_shell: bool,
    couplings: Vec<Row<String>>,
    propagators: Vec<Row<ParticleField>>,
    vertices: Vec<Row<ParticleField>>,
    degrees: Vec<Row<usize>>,
}

pub struct Options {
    pub particles: Vec<String>,
    couplings: Vec<String>,
    degrees: Vec<usize>,
    vertex_particles: Vec<String>,
}

impl Options {
    pub fn new(model: &dyn Model) -> Self {
        let components = model.components();
        let particles = components.particles.iter().map(|particle| particle.name.clone());
        let degrees: BTreeSet<_> = components
            .vertices
            .iter()
            .map(|vertex| vertex.particles.len())
            .collect();
        Self {
            vertex_particles: once(WILDCARD.to_owned()).chain(particles.clone()).collect(),
            particles: particles.collect(),
            couplings: model.couplings().to_vec(),
            degrees: degrees.into_iter().collect(),
        }
    }
}

impl Selectors {
    pub fn retain(&mut self, options: &Options) {
        self.couplings.retain(|row| options.couplings.contains(&row.key));
        self.degrees.retain(|row| options.degrees.contains(&row.key));
    }

    pub fn len(&self) -> usize {
        let topology = [&self.opi_components, &self.self_loops, &self.tadpoles];
        topology.iter().filter(|counts| !counts.trim().is_empty()).count()
            + usize::from(self.on_shell)
            + self.couplings.len()
            + self.propagators.len()
            + self.vertices.len()
            + self.degrees.len()
    }

    pub fn selection(&self, options: &Options) -> Option<Selection> {
        let couplings = self.couplings.iter().map(|row| row.select(|key| Some(key.clone())));
        let propagators = self
            .propagators
            .iter()
            .map(|row| row.select(|field| single(field, &options.particles)));
        let vertices = self
            .vertices
            .iter()
            .map(|row| row.select(|field| several(field, &options.vertex_particles)));
        let degrees = self.degrees.iter().map(|row| row.select(|key| Some(*key)));
        Some(Selection {
            opi_components: parse(&self.opi_components)?,
            self_loops: parse(&self.self_loops)?,
            tadpoles: parse(&self.tadpoles)?,
            on_shell: self.on_shell,
            coupling_powers: couplings.collect::<Option<_>>()?,
            propagators: propagators.collect::<Option<_>>()?,
            vertices: vertices.collect::<Option<_>>()?,
            vertex_degrees: degrees.collect::<Option<_>>()?,
        })
    }

    pub fn update(&mut self, message: Message, options: &Options) -> Task<Message> {
        match message {
            Message::Topology(Topology::OpiComponents, counts) => self.opi_components = counts,
            Message::Topology(Topology::SelfLoops, counts) => self.self_loops = counts,
            Message::Topology(Topology::Tadpoles, counts) => self.tadpoles = counts,
            Message::OnShell(on_shell) => self.on_shell = on_shell,
            Message::Add(List::Couplings) => self.couplings.extend(options.couplings.first().cloned().map(Row::new)),
            Message::Add(List::Propagators) => self.propagators.push(Row::new(ParticleField::default())),
            Message::Add(List::Vertices) => self.vertices.push(Row::new(ParticleField::default())),
            Message::Add(List::Degrees) => self.degrees.extend(options.degrees.first().copied().map(Row::new)),
            Message::Remove(List::Couplings, row) => drop(self.couplings.remove(row)),
            Message::Remove(List::Propagators, row) => drop(self.propagators.remove(row)),
            Message::Remove(List::Vertices, row) => drop(self.vertices.remove(row)),
            Message::Remove(List::Degrees, row) => drop(self.degrees.remove(row)),
            Message::Counts(List::Couplings, row, counts) => self.couplings[row].counts = counts,
            Message::Counts(List::Propagators, row, counts) => self.propagators[row].counts = counts,
            Message::Counts(List::Vertices, row, counts) => self.vertices[row].counts = counts,
            Message::Counts(List::Degrees, row, counts) => self.degrees[row].counts = counts,
            Message::Coupling(row, coupling) => self.couplings[row].key = coupling,
            Message::Propagator(row, message) => {
                let task = self.propagators[row].key.update(message);
                return task.map(move |message| Message::Propagator(row, message));
            }
            Message::Vertex(row, message) => {
                let task = self.vertices[row].key.update(message);
                return task.map(move |message| Message::Vertex(row, message));
            }
            Message::Degree(row, degree) => self.degrees[row].key = degree,
        }
        Task::none()
    }

    pub fn view<'a>(&'a self, options: &'a Options) -> impl Widget<Message> + 'a {
        let topology = |name, topology, counts: &'a String| {
            let is_valid = parse(counts).is_some();
            field(
                name,
                ui::list_field("any", counts, is_valid).on_input(move |counts| Message::Topology(topology, counts)),
            )
        };
        let couplings = self.couplings.iter().enumerate().map(|(i, row)| {
            let picker = ui::pick_list(row.key.clone(), options.couplings.as_slice(), String::clone)
                .on_select(move |coupling| Message::Coupling(i, coupling));
            entry(List::Couplings, i, &row.counts, picker)
        });
        let propagators = self.propagators.iter().enumerate().map(|(i, row)| {
            let is_valid = single(&row.key, &options.particles).is_some();
            let field = row.key.view("Particle", &options.particles, is_valid);
            let field = field.map(move |message| Message::Propagator(i, message));
            entry(List::Propagators, i, &row.counts, field)
        });
        let vertices = self.vertices.iter().enumerate().map(|(i, row)| {
            let is_valid = several(&row.key, &options.vertex_particles).is_some();
            let field = row.key.view("Particles", &options.vertex_particles, is_valid);
            let field = field.map(move |message| Message::Vertex(i, message));
            entry(List::Vertices, i, &row.counts, field)
        });
        let degrees = self.degrees.iter().enumerate().map(|(i, row)| {
            let picker = ui::pick_list(row.key, options.degrees.as_slice(), usize::to_string)
                .on_select(move |degree| Message::Degree(i, degree));
            entry(List::Degrees, i, &row.counts, picker)
        });
        column![
            topology("1PI components", Topology::OpiComponents, &self.opi_components),
            topology("Self-loops", Topology::SelfLoops, &self.self_loops),
            topology("Tadpoles", Topology::Tadpoles, &self.tadpoles),
            ui::checkbox("On-shell", self.on_shell).on_toggle(Message::OnShell),
            section("Coupling powers", List::Couplings, couplings.collect()),
            section("Propagator counts", List::Propagators, propagators.collect()),
            section("Vertex counts", List::Vertices, vertices.collect()),
            section("Vertex degrees", List::Degrees, degrees.collect()),
        ]
        .spacing(SPACING)
    }
}

fn single(field: &ParticleField, particles: &[String]) -> Option<String> {
    let [name] = field.names(particles)?.try_into().ok()?;
    Some(name)
}

fn several(field: &ParticleField, particles: &[String]) -> Option<Vec<String>> {
    field.names(particles).filter(|names| !names.is_empty())
}

fn section<'a>(name: &'a str, list: List, rows: Vec<iced::Element<'a, Message>>) -> impl Widget<Message> + 'a {
    let header = row![
        ui::text(name),
        space().width(Fill),
        ui::button("+").on_press(Message::Add(list)),
    ];
    let rows = (!rows.is_empty()).then(|| column(rows).spacing(SPACING));
    column![header.align_y(Center), rows].spacing(SPACING)
}

fn entry<'a>(
    list: List,
    row_index: usize,
    counts: &'a str,
    picker: impl Widget<Message> + 'a,
) -> iced::Element<'a, Message> {
    let is_valid = parse(counts).is_some_and(|counts| !counts.is_empty());
    let counts = ui::list_field("0, 2", counts, is_valid)
        .width(COUNTS_WIDTH)
        .on_input(move |counts| Message::Counts(list, row_index, counts));
    let remove = ui::button("×").on_press(Message::Remove(list, row_index));
    row![picker, counts, remove].spacing(SPACING).align_y(Center).boxed()
}

fn parse(counts: &str) -> Option<Vec<usize>> {
    counts
        .split([',', ' '])
        .filter(|count| !count.is_empty())
        .map(|count| count.parse().ok())
        .collect()
}

fn expand<K: Clone>(criteria: Vec<(K, Vec<usize>)>) -> impl Iterator<Item = (K, usize)> {
    criteria
        .into_iter()
        .flat_map(|(key, counts)| counts.into_iter().map(move |count| (key.clone(), count)))
}
