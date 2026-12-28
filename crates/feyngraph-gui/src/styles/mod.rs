use drawing::{Decoration, PathStyle};
use iced::{
    Fill, Shrink, Widget,
    widget::{column, grid, row},
};
use model::Components;
use sample::{Item, Sample};

use crate::{
    settings::{
        decoration::{self, DecorationSettings, Place},
        style::{self, StyleSettings},
    },
    theme::Themes,
    ui,
};

pub mod model;
mod sample;

const SPACING: f32 = 8.;
const SETTINGS_SPACING: f32 = 20.;
const SETTINGS_WIDTH: f32 = 292.;
const TILE_WIDTH: f32 = 170.;
const PARTICLE_HEIGHT: f32 = 44.;
const VERTEX_HEIGHT: f32 = 100.;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Set {
    Particles,
    Vertices,
}

#[derive(Debug, Clone)]
pub enum Message {
    Search(String),
    Select(usize),
    Style(style::Message),
    Decoration(decoration::Message),
    CopyFrom(usize),
    Close,
}

pub enum Action {
    None,
    Restyle,
}

#[derive(Default)]
pub struct StyleEditor {
    set: Option<Set>,
    query: String,
    selected: usize,
    is_changed: bool,
    style: StyleSettings,
    decoration: DecorationSettings,
}

impl StyleEditor {
    pub fn open(&mut self, set: Set) {
        *self = Self {
            set: Some(set),
            ..Self::default()
        }
    }

    pub fn close(&mut self) -> Action { if std::mem::take(self).is_changed { Action::Restyle } else { Action::None } }

    pub fn is_open(&self) -> bool { self.set.is_some() }

    pub fn update(&mut self, message: Message, components: &Components, themes: &mut Themes) -> Action {
        match (message, self.set) {
            (Message::Close, _) => return self.close(),
            (Message::Search(query), _) => self.query = query,
            (Message::Select(index), set) => {
                *self = Self {
                    set,
                    query: std::mem::take(&mut self.query),
                    selected: index,
                    is_changed: self.is_changed,
                    ..Self::default()
                }
            }
            (Message::CopyFrom(index), Some(Set::Particles)) => {
                let style = particle_style(themes, &components.particles[index].name);
                self.set_particle_style(components, themes, style);
            }
            (Message::Style(message), Some(Set::Particles)) => {
                let mut style = particle_style(themes, &components.particles[self.selected].name);
                self.style.update(message, &mut style);
                self.set_particle_style(components, themes, style);
            }
            (Message::Decoration(message), Some(Set::Particles)) => {
                let mut style = particle_style(themes, &components.particles[self.selected].name);
                self.decoration.update(message, &mut style.decoration, &themes.light);
                self.set_particle_style(components, themes, style);
            }
            (Message::Decoration(message), Some(Set::Vertices)) => {
                let name = &components.vertices[self.selected].name;
                let mut decoration = vertex_decoration(themes, name);
                self.decoration.update(message, &mut decoration, &themes.light);
                self.is_changed |= decoration != vertex_decoration(themes, name);
                themes.edit(|theme| match decoration {
                    Some(decoration) => {
                        theme.vertices.insert(name.clone(), decoration);
                    }
                    None => {
                        theme.vertices.remove(name);
                    }
                });
            }
            _ => {}
        }
        Action::None
    }

    pub fn view<'a>(&'a self, components: &'a Components, themes: &'a Themes) -> Option<impl Widget<Message> + 'a> {
        let (title, tiles, settings) = match self.set? {
            Set::Particles => {
                let tiles: Vec<_> = components
                    .particles
                    .iter()
                    .enumerate()
                    .filter(|(_, particle)| self.matches(&[&particle.name]))
                    .map(|(i, particle)| {
                        let sample = Sample {
                            item: Item::Particle(particle),
                            components,
                            themes,
                        };
                        self.tile(i, sample, PARTICLE_HEIGHT, &particle.name, None)
                    })
                    .collect();
                ("Particle styles", tiles, self.particle_settings(components, themes))
            }
            Set::Vertices => {
                let tiles = components
                    .vertices
                    .iter()
                    .enumerate()
                    .filter(|(_, vertex)| {
                        let legs = vertex
                            .particles
                            .iter()
                            .map(|leg| components.particles[*leg].name.as_str());
                        self.matches(&legs.chain([vertex.name.as_str()]).collect::<Vec<_>>())
                    })
                    .map(|(i, vertex)| {
                        let sample = Sample {
                            item: Item::Vertex(vertex),
                            components,
                            themes,
                        };
                        let legs = particle_names(components, vertex);
                        self.tile(i, sample, VERTEX_HEIGHT, &vertex.name, Some(legs))
                    })
                    .collect();
                ("Vertex styles", tiles, self.vertex_settings(components, themes))
            }
        };
        let no_matches = tiles.is_empty().then(|| ui::text("No matches"));
        let gallery = grid(tiles).fluid(TILE_WIDTH).height(Shrink).spacing(SPACING);
        let search = ui::list_field("Search", &self.query, true).on_input(Message::Search);
        Some(ui::overlay_panel(
            column![
                ui::panel_header(title, "×", Message::Close),
                row![
                    column![search, no_matches, ui::scrollable(gallery).width(Fill).height(Fill)].spacing(SPACING),
                    ui::scrollable(settings).width(SETTINGS_WIDTH),
                ]
                .spacing(SETTINGS_SPACING),
            ]
            .spacing(SPACING),
        ))
    }

    fn matches(&self, names: &[&str]) -> bool {
        let query = self.query.to_lowercase();
        query
            .split_whitespace()
            .all(|term| names.iter().any(|name| name.to_lowercase().contains(term)))
    }

    fn tile<'a>(
        &self,
        index: usize,
        sample: Sample<'a>,
        height: f32,
        name: &'a str,
        details: Option<String>,
    ) -> iced::Element<'a, Message> {
        let details = details.map(ui::wrapped_text);
        let content = column![ui::canvas(sample).height(height), ui::text(name), details].spacing(SPACING);
        ui::tile(content, index == self.selected, Message::Select(index)).boxed()
    }

    fn particle_settings<'a>(&'a self, components: &'a Components, themes: &'a Themes) -> iced::Element<'a, Message> {
        let particle = &components.particles[self.selected];
        let style = particle_style(themes, &particle.name);
        let copy = particle.anti_particle.map(|index| {
            let name = &components.particles[index].name;
            ui::button_row(row![
                ui::text_button(format!("Copy from {name}")).on_press(Message::CopyFrom(index))
            ])
        });
        column![
            ui::text(&particle.name),
            self.style
                .view(&style, particle.line, false, &themes.light)
                .map(Message::Style),
            self.decoration
                .view(style.decoration, Place::Path)
                .map(Message::Decoration),
            copy,
        ]
        .spacing(SPACING)
        .boxed()
    }

    fn vertex_settings<'a>(&'a self, components: &'a Components, themes: &'a Themes) -> iced::Element<'a, Message> {
        let Some(vertex) = components.vertices.get(self.selected) else {
            return ui::text("The model has no vertices.").boxed();
        };
        column![
            ui::text(format!("{}: {}", vertex.name, particle_names(components, vertex))),
            self.decoration
                .view(vertex_decoration(themes, &vertex.name), Place::Node)
                .map(Message::Decoration),
        ]
        .spacing(SPACING)
        .boxed()
    }

    fn set_particle_style(&mut self, components: &Components, themes: &mut Themes, style: PathStyle) {
        let name = &components.particles[self.selected].name;
        self.is_changed |= style != particle_style(themes, name);
        themes.edit(|theme| {
            theme.set_particle(name.clone(), style);
        });
    }
}

fn particle_style(themes: &Themes, name: &str) -> PathStyle {
    themes.light.propagators.get(name).copied().unwrap_or_default()
}

fn vertex_decoration(themes: &Themes, name: &str) -> Option<Decoration> { themes.light.vertices.get(name).copied() }

fn particle_names(components: &Components, vertex: &model::Vertex) -> String {
    let names: Vec<_> = vertex
        .particles
        .iter()
        .map(|particle| components.particles[*particle].name.as_str())
        .collect();
    names.join(" ")
}
