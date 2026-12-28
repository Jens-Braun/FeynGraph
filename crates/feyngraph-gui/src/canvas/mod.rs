use backend::PAGE;
use drawing::{Segment, Transform, Vec2D};
use iced::{
    Size, Widget,
    widget::{bottom_right, row, stack},
};
use program::Program;
use zoom_control::ZoomControl;

use crate::{
    theme::{Caches, Themes},
    ui,
};

pub mod backend;
mod program;
mod zoom_control;

const MIN_ZOOM: f64 = 0.2;
const MAX_ZOOM: f64 = 5.;
const GRID_SPACING: f64 = 0.5;
const SNAP_DISTANCE: f64 = 0.2 * GRID_SPACING;
const OCCUPIED_DISTANCE: f64 = 0.05;
const CONTROL_SPACING: f32 = 10.;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    Node(usize),
    Label(usize),
    Path(usize),
    ControlPoint { path: usize, index: usize },
}

#[derive(Debug, Clone)]
pub enum Message {
    Select(Option<Element>),
    Move(Element, Vec2D),
    Attach,
    Detach,
    Pan(Vec2D),
    Zoom { zoom: f64, translation: Vec2D },
    Fit,
    ShowGrid(bool),
    SnapToGrid(bool),
    ZoomControl(zoom_control::Message),
}

pub struct Canvas {
    pub layout: Transform,
    zoom: f64,
    translation: Vec2D,
    selected: Option<Element>,
    attaching: bool,
    show_grid: bool,
    snap_to_grid: bool,
    zoom_control: ZoomControl,
    caches: Caches,
    revision: usize,
}

impl Default for Canvas {
    fn default() -> Self {
        Self {
            layout: Transform {
                scale: 1.,
                offset: Vec2D::default(),
                cell: PAGE.x,
            },
            zoom: 1.,
            translation: Vec2D::default(),
            selected: None,
            attaching: false,
            show_grid: true,
            snap_to_grid: false,
            zoom_control: ZoomControl::default(),
            caches: Caches::default(),
            revision: 0,
        }
    }
}

impl Canvas {
    pub fn update(&mut self, message: Message, diagram: &mut drawing::Canvas, theme: &drawing::Theme) {
        match message {
            Message::Select(element) if self.attaching => self.attach(element, diagram),
            Message::Select(Some(Element::ControlPoint { .. })) => {}
            Message::Select(selected) => self.selected = selected,
            Message::Move(element, pos) => {
                if !self.is_attached_to_selected(element, diagram) {
                    self.selected = Some(element);
                }
                self.move_element(element, pos, diagram);
            }
            Message::Attach => self.attaching = !self.attaching,
            Message::Detach => {
                if let Some(Element::Label(label)) = self.selected {
                    diagram.detach_label(label, &self.layout);
                }
            }
            Message::Pan(translation) => self.translation = translation,
            Message::Zoom { zoom, translation } => {
                self.zoom = zoom;
                self.translation = translation;
                self.zoom_control.reset();
            }
            Message::Fit => {
                self.layout = diagram.fit(PAGE, theme);
                self.zoom = 1.;
                self.translation = Vec2D::default();
                self.zoom_control.reset();
            }
            Message::ShowGrid(show_grid) => self.show_grid = show_grid,
            Message::SnapToGrid(snap_to_grid) => self.snap_to_grid = snap_to_grid,
            Message::ZoomControl(message) => {
                if let Some(zoom) = self.zoom_control.update(message) {
                    self.zoom = zoom;
                }
            }
        }
        self.redraw();
    }

    pub fn redraw(&mut self) { self.caches.clear(); }

    pub fn reset_interaction(&mut self) { self.revision += 1; }

    pub fn selected(&self) -> Option<Element> { self.selected }

    pub fn is_attaching(&self) -> bool { self.attaching }

    pub fn view<'a>(&'a self, diagram: &'a drawing::Canvas, themes: &'a Themes) -> impl Widget<Message> + 'a {
        stack![
            ui::canvas(Program { canvas: self, diagram, themes }),
            bottom_right(self.controls()).padding(CONTROL_SPACING),
        ]
    }

    fn controls(&self) -> impl Widget<Message> + use<> {
        let snap_to_grid = self.show_grid.then_some(Message::SnapToGrid);
        row![
            ui::panel(ui::checkbox("Grid", self.show_grid).on_toggle(Message::ShowGrid)),
            ui::panel(ui::checkbox("Snap", self.snap_to_grid).on_toggle_maybe(snap_to_grid)),
            ui::panel(self.zoom_control.view(self.zoom).map(Message::ZoomControl)),
        ]
        .spacing(CONTROL_SPACING)
    }

    fn is_attached_to_selected(&self, element: Element, diagram: &drawing::Canvas) -> bool {
        match (self.selected, element) {
            (Some(Element::Path(path)), Element::Node(node)) => diagram.paths[path].nodes.contains(&node),
            (Some(Element::Path(selected)), Element::ControlPoint { path, .. }) => selected == path,
            _ => false,
        }
    }

    fn attach(&mut self, element: Option<Element>, diagram: &mut drawing::Canvas) {
        self.attaching = false;
        match (self.selected, element) {
            (Some(Element::Label(label)), Some(Element::Node(node))) => {
                diagram.attach_label_to_node(label, node, &self.layout);
            }
            (Some(Element::Label(label)), Some(Element::Path(path))) => {
                diagram.attach_label_to_path(label, path, &self.layout);
            }
            _ => {}
        }
    }

    fn move_element(&self, element: Element, pos: Vec2D, diagram: &mut drawing::Canvas) {
        match element {
            Element::Node(node) => {
                let pos = self.layout.invert(pos);
                let pos = self.snap(node, pos, diagram).unwrap_or(pos);
                diagram.move_node(node, pos);
            }
            Element::Label(label) => diagram.move_label(label, pos, &self.layout),
            Element::Path(_) => {}
            Element::ControlPoint { path, index } => {
                move_control_point(&mut diagram.paths[path], index, self.layout.invert(pos));
            }
        }
    }

    fn snap(&self, node: usize, pos: Vec2D, diagram: &drawing::Canvas) -> Option<Vec2D> {
        if !self.show_grid || !self.snap_to_grid {
            return None;
        }
        let point = Vec2D {
            x: GRID_SPACING * (pos.x / GRID_SPACING).round(),
            y: GRID_SPACING * (pos.y / GRID_SPACING).round(),
        };
        if (pos - point).norm() > SNAP_DISTANCE {
            return None;
        }
        let is_occupied = diagram
            .nodes
            .iter()
            .enumerate()
            .any(|(i, other)| i != node && (*other - point).norm() < OCCUPIED_DISTANCE);
        (!is_occupied).then_some(point)
    }

    pub fn screen(&self, size: Size, theme: &drawing::Theme) -> Transform {
        let size = Vec2D {
            x: size.width.into(),
            y: size.height.into(),
        };
        let page = (1. + 2. * theme.border_size) * PAGE;
        let scale = self.zoom * (size.x / page.x).min(size.y / page.y);
        Transform {
            scale,
            offset: 0.5 * size + scale * (self.translation - 0.5 * PAGE),
            cell: scale * PAGE.x,
        }
    }
}

fn move_control_point(path: &mut drawing::Path, index: usize, pos: Vec2D) {
    let old = path.segment;
    match (&mut path.segment, index) {
        (Segment::QuadraticBezier(c, _), _)
        | (Segment::CubicBezier(c, _, _), 0)
        | (Segment::CubicBezier(_, c, _), _) => {
            *c = pos;
        }
        (Segment::Line(_), _) => {}
    }
    if [0., 0.5, 1.].iter().any(|t| !path.unit_tangent(*t).norm().is_finite()) {
        path.segment = old;
    }
}
