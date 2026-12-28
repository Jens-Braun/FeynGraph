use drawing::{Backend, Segment, Transform, Vec2D};
use iced::{
    Color, Point, Radians, Rectangle, Renderer, Size, Theme, Vector,
    mouse::{self, Button, Cursor, ScrollDelta},
    touch::{self, Finger},
    widget::canvas::{self, Action, Event, Frame, Geometry, LineCap, LineDash, LineJoin, Path, Stroke},
};
use model::LineStyle;

use super::{
    Canvas, Element, GRID_SPACING, MAX_ZOOM, MIN_ZOOM, Message,
    backend::{ShapeBackend, draw_diagram, into_color, into_point, label_bounds},
};
use crate::{theme::Themes, ui};

const MOUSE_REACH: f64 = 10.;
const TOUCH_REACH: f64 = 22.;
const MOUSE_CLICK_DISTANCE: f64 = 4.;
const TOUCH_CLICK_DISTANCE: f64 = 10.;
const PATH_SAMPLES: usize = 100;
const PATH_HIGHLIGHT_WIDTH: f32 = 8.;
const WAVY_EXTENT: f64 = 0.29;
const CURLY_EXTENT: f64 = 0.5;

pub struct Program<'a> {
    pub canvas: &'a Canvas,
    pub diagram: &'a drawing::Canvas,
    pub themes: &'a Themes,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Pointer {
    Mouse(Button),
    Finger(Finger),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Contact {
    finger: Finger,
    start: Vec2D,
    pos: Vec2D,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Interaction {
    Hovering(Option<Element>),
    Pressing {
        pointer: Pointer,
        element: Option<Element>,
        start: Vec2D,
    },
    Dragging {
        pointer: Pointer,
        element: Element,
        grab: Vec2D,
        pos: Vec2D,
    },
    Panning {
        pointer: Pointer,
        translation: Vec2D,
        start: Vec2D,
        pos: Vec2D,
    },
    Pinching {
        contacts: [Contact; 2],
        zoom: f64,
        translation: Vec2D,
    },
}

impl Default for Interaction {
    fn default() -> Self { Self::Hovering(None) }
}

impl Interaction {
    fn element(&self) -> Option<Element> {
        match *self {
            Self::Hovering(element) | Self::Pressing { element, .. } => element,
            Self::Dragging { element, .. } => Some(element),
            Self::Panning { .. } | Self::Pinching { .. } => None,
        }
    }

    fn pointer(&self) -> Option<Pointer> {
        match *self {
            Self::Pressing { pointer, .. } | Self::Dragging { pointer, .. } | Self::Panning { pointer, .. } => {
                Some(pointer)
            }
            Self::Hovering(_) | Self::Pinching { .. } => None,
        }
    }
}

#[derive(Debug, Default)]
pub struct State {
    interaction: Interaction,
    revision: usize,
}

impl Program<'_> {
    fn screen(&self, bounds: Rectangle) -> Transform { self.canvas.screen(bounds.size(), &self.themes.light) }

    fn node_position(&self, node: usize) -> Vec2D { self.canvas.layout.apply(self.diagram.nodes[node]) }

    fn label_position(&self, label: usize) -> Vec2D {
        self.diagram
            .label_position(&self.diagram.labels[label], &self.canvas.layout)
    }

    fn drag_position(&self, element: Element) -> Option<Vec2D> {
        if self.canvas.attaching {
            return None;
        }
        match element {
            Element::Node(node) => Some(self.node_position(node)),
            Element::Label(label) => Some(self.label_position(label)),
            Element::Path(_) => None,
            Element::ControlPoint { path, index } => self.control_point(path, index),
        }
    }

    fn path_points(&self, path: usize) -> impl Iterator<Item = Vec2D> {
        let path = &self.diagram.paths[path];
        (0..=PATH_SAMPLES).map(|i| self.canvas.layout.apply(path.eval(i as f64 / PATH_SAMPLES as f64)))
    }

    fn path_distance(&self, path: usize, pos: Vec2D) -> f64 {
        self.path_points(path)
            .zip(self.path_points(path).skip(1))
            .map(|(start, end)| segment_distance(start, end, pos))
            .fold(f64::INFINITY, f64::min)
    }

    fn path_extent(&self, path: usize) -> f64 {
        let theme = &self.themes.light;
        let path = &self.diagram.paths[path];
        let extent = match path.linetype {
            LineStyle::Wavy | LineStyle::Swavy => WAVY_EXTENT * path.style.amplitude.unwrap_or(theme.wavy_amplitude),
            LineStyle::Curly | LineStyle::Scurly => {
                CURLY_EXTENT * path.style.amplitude.unwrap_or(theme.curly_amplitude)
            }
            _ => 0.,
        };
        let reduction = if path.nodes[0] == path.nodes[1] { theme.self_loop_reduction } else { 1. };
        reduction * extent * ShapeBackend::BASE_SIZE
    }

    fn path_width(&self, path: usize) -> f64 {
        let path = &self.diagram.paths[path];
        let factor = if path.linetype == LineStyle::Double { 2.5 } else { 1. };
        factor * path.style.width * ShapeBackend::BASE_SIZE
    }

    fn control_lines(&self, path: usize) -> Vec<[Vec2D; 2]> {
        let path = &self.diagram.paths[path];
        let lines = match path.segment {
            Segment::Line(_) => vec![],
            Segment::QuadraticBezier(c, end) => vec![[path.start, c], [end, c]],
            Segment::CubicBezier(c1, c2, end) => vec![[path.start, c1], [end, c2]],
        };
        lines
            .into_iter()
            .map(|line| line.map(|v| self.canvas.layout.apply(v)))
            .collect()
    }

    fn control_point(&self, path: usize, index: usize) -> Option<Vec2D> {
        self.control_lines(path).get(index).map(|[_, control]| *control)
    }

    fn label_box(&self, label: usize, padding: f64) -> (Vec2D, Vec2D) {
        let pos = self.label_position(label);
        let bounds = label_bounds(&self.diagram.labels[label], &self.themes.light);
        let corner = |x: f32, y: f32| pos + Vec2D { x: x.into(), y: y.into() };
        let padding = Vec2D { x: padding, y: padding };
        (
            corner(bounds.x, bounds.y) - padding,
            corner(bounds.x + bounds.width, bounds.y + bounds.height) + padding,
        )
    }

    fn element_at(&self, pos: Vec2D, reach: f64) -> Option<Element> {
        let selected_path = match self.canvas.selected {
            Some(Element::Path(path)) => Some(path),
            _ => None,
        };
        let point = selected_path
            .into_iter()
            .flat_map(|path| {
                self.control_lines(path)
                    .into_iter()
                    .enumerate()
                    .map(move |(index, [_, control])| (Element::ControlPoint { path, index }, control))
            })
            .chain((0..self.diagram.nodes.len()).map(|node| (Element::Node(node), self.node_position(node))))
            .map(|(element, position)| (element, (position - pos).norm()))
            .filter(|(_, distance)| *distance <= reach)
            .min_by(|(_, d1), (_, d2)| d1.total_cmp(d2))
            .map(|(element, _)| element);
        let label = || {
            (0..self.diagram.labels.len())
                .rev()
                .filter(|_| !self.canvas.attaching)
                .find(|label| {
                    let (min, max) = self.label_box(*label, reach / 3.);
                    let anchor = self.label_position(*label);
                    let pos = anchor + (pos - anchor).rotate(-self.diagram.labels[*label].rotate);
                    (min.x..=max.x).contains(&pos.x) && (min.y..=max.y).contains(&pos.y)
                })
                .map(Element::Label)
        };
        let path = || {
            (0..self.diagram.paths.len())
                .map(|path| (path, self.path_distance(path, pos)))
                .filter(|(path, distance)| *distance <= reach.max(self.path_extent(*path)))
                .min_by(|(_, d1), (_, d2)| d1.total_cmp(d2))
                .map(|(path, _)| Element::Path(path))
        };
        point.or_else(label).or_else(path)
    }

    fn hover(&self, bounds: Rectangle, cursor: Cursor) -> Interaction {
        let screen = self.screen(bounds);
        Interaction::Hovering(
            cursor
                .position_in(bounds)
                .and_then(|pos| self.element_at(screen.invert(into_vec(pos)), MOUSE_REACH / screen.scale)),
        )
    }

    fn press(&self, pointer: Pointer, pos: Vec2D, bounds: Rectangle) -> Interaction {
        let screen = self.screen(bounds);
        let reach = match pointer {
            Pointer::Mouse(Button::Left) => MOUSE_REACH,
            Pointer::Mouse(_) => {
                return Interaction::Panning {
                    pointer,
                    translation: self.canvas.translation,
                    start: pos,
                    pos,
                };
            }
            Pointer::Finger(_) => TOUCH_REACH,
        };
        Interaction::Pressing {
            pointer,
            element: self.element_at(screen.invert(pos), reach / screen.scale),
            start: pos,
        }
    }

    fn drag(&self, state: &mut Interaction, moved: Pointer, to: Vec2D, bounds: Rectangle) -> Option<Action<Message>> {
        if let Interaction::Pressing { pointer, element, start } = *state
            && pointer == moved
        {
            let click_distance = match pointer {
                Pointer::Mouse(_) => MOUSE_CLICK_DISTANCE,
                Pointer::Finger(_) => TOUCH_CLICK_DISTANCE,
            };
            if (to - start).norm() <= click_distance {
                return Some(Action::capture());
            }
            *state = match element.and_then(|element| Some((element, self.drag_position(element)?))) {
                Some((element, position)) => Interaction::Dragging {
                    pointer,
                    element,
                    grab: position - self.screen(bounds).invert(start),
                    pos: to,
                },
                None => Interaction::Panning {
                    pointer,
                    translation: self.canvas.translation,
                    start,
                    pos: to,
                },
            };
        }
        let message = match state {
            Interaction::Dragging { pointer, element, grab, pos } if *pointer == moved => {
                *pos = to;
                Message::Move(*element, self.screen(bounds).invert(to) + *grab)
            }
            Interaction::Panning {
                pointer,
                translation,
                start,
                pos,
            } if *pointer == moved => {
                *pos = to;
                Message::Pan(*translation + (to - *start) / self.screen(bounds).scale)
            }
            Interaction::Pinching { contacts, zoom, translation } => {
                let contact = contacts
                    .iter_mut()
                    .find(|contact| Pointer::Finger(contact.finger) == moved)?;
                contact.pos = to;
                let (zoom, translation) = self.pinch(contacts, *zoom, *translation, bounds);
                Message::Zoom { zoom, translation }
            }
            _ => return None,
        };
        Some(Action::publish(message).and_capture())
    }

    fn pinch(&self, contacts: &[Contact; 2], zoom: f64, translation: Vec2D, bounds: Rectangle) -> (f64, Vec2D) {
        let [a, b] = contacts;
        let factor = (b.pos - a.pos).norm() / (b.start - a.start).norm().max(1.);
        self.zoom(
            zoom,
            translation,
            factor,
            [0.5 * (a.start + b.start), 0.5 * (a.pos + b.pos)],
            bounds,
        )
    }

    fn zoom(
        &self,
        zoom: f64,
        translation: Vec2D,
        factor: f64,
        [from, to]: [Vec2D; 2],
        bounds: Rectangle,
    ) -> (f64, Vec2D) {
        let scale = self.screen(bounds).scale / self.canvas.zoom;
        let center = into_vec(bounds.center() - (bounds.position() - Point::ORIGIN));
        let new_zoom = (zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let translation = translation + (to - center) / (scale * new_zoom) - (from - center) / (scale * zoom);
        (new_zoom, translation)
    }

    fn update_mouse(
        &self,
        state: &mut Interaction,
        event: &mouse::Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<Action<Message>> {
        match event {
            mouse::Event::ButtonPressed(button @ (Button::Left | Button::Right))
                if matches!(state, Interaction::Hovering(_)) =>
            {
                let pos = into_vec(cursor.position_in(bounds)?);
                *state = self.press(Pointer::Mouse(*button), pos, bounds);
                Some(Action::request_redraw().and_capture())
            }
            mouse::Event::ButtonReleased(button) if state.pointer() == Some(Pointer::Mouse(*button)) => {
                let action = match *state {
                    Interaction::Pressing { element, .. } => Action::publish(Message::Select(element)),
                    _ => Action::request_redraw(),
                };
                *state = self.hover(bounds, cursor);
                Some(action.and_capture())
            }
            mouse::Event::CursorMoved { .. } | mouse::Event::CursorLeft => {
                if matches!(state, Interaction::Hovering(_)) {
                    let hover = self.hover(bounds, cursor);
                    return (*state != hover).then(|| {
                        *state = hover;
                        Action::request_redraw()
                    });
                }
                let pointer = state.pointer().filter(|pointer| matches!(pointer, Pointer::Mouse(_)))?;
                let pos = into_vec(cursor.observe().position_from(bounds.position())?);
                self.drag(state, pointer, pos, bounds)
            }
            mouse::Event::WheelScrolled { delta } => {
                let pos = into_vec(cursor.position_in(bounds)?);
                if !matches!(state, Interaction::Hovering(_)) {
                    return Some(Action::capture());
                }
                let factor = match *delta {
                    ScrollDelta::Lines { y, .. } => 1.1_f64.powf(y.into()),
                    ScrollDelta::Pixels { y, .. } => (f64::from(y) / 200.).exp(),
                };
                let (zoom, translation) =
                    self.zoom(self.canvas.zoom, self.canvas.translation, factor, [pos, pos], bounds);
                Some(Action::publish(Message::Zoom { zoom, translation }).and_capture())
            }
            _ => None,
        }
    }

    fn update_touch(
        &self,
        state: &mut Interaction,
        event: touch::Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<Action<Message>> {
        let relative = |position: Point| into_vec(position - (bounds.position() - Point::ORIGIN));
        match event {
            touch::Event::FingerPressed { id, position } => {
                // Workaround: only `cursor` knows about panels above the canvas, and only `position` belongs to
                // this finger.
                if !cursor.is_over(bounds) || !bounds.contains(position) {
                    return None;
                }
                let new_pos = relative(position);
                *state = match *state {
                    Interaction::Hovering(_) => self.press(Pointer::Finger(id), new_pos, bounds),
                    Interaction::Pressing {
                        pointer: Pointer::Finger(finger),
                        start: pos,
                        ..
                    }
                    | Interaction::Dragging {
                        pointer: Pointer::Finger(finger),
                        pos,
                        ..
                    }
                    | Interaction::Panning {
                        pointer: Pointer::Finger(finger),
                        pos,
                        ..
                    } => Interaction::Pinching {
                        contacts: [(finger, pos), (id, new_pos)].map(|(finger, pos)| Contact {
                            finger,
                            start: pos,
                            pos,
                        }),
                        zoom: self.canvas.zoom,
                        translation: self.canvas.translation,
                    },
                    _ => return Some(Action::capture()),
                };
                Some(Action::request_redraw().and_capture())
            }
            touch::Event::FingerMoved { id, position } => {
                self.drag(state, Pointer::Finger(id), relative(position), bounds)
            }
            touch::Event::FingerLifted { id, .. } | touch::Event::FingerLost { id, .. } => {
                let action = match *state {
                    Interaction::Pressing { element, .. } if matches!(event, touch::Event::FingerLifted { .. }) => {
                        Action::publish(Message::Select(element))
                    }
                    _ => Action::request_redraw(),
                };
                *state = match *state {
                    _ if state.pointer() == Some(Pointer::Finger(id)) => Interaction::default(),
                    Interaction::Pinching { contacts, zoom, translation }
                        if contacts.iter().any(|contact| contact.finger == id) =>
                    {
                        let (_, translation) = self.pinch(&contacts, zoom, translation, bounds);
                        let remaining = contacts[usize::from(contacts[0].finger == id)];
                        Interaction::Panning {
                            pointer: Pointer::Finger(remaining.finger),
                            translation,
                            start: remaining.pos,
                            pos: remaining.pos,
                        }
                    }
                    _ => return None,
                };
                Some(action.and_capture())
            }
        }
    }

    fn draw_grid(&self, frame: &mut Frame, screen: &Transform, theme: &Theme) {
        let layout = &self.canvas.layout;
        let (width, height) = (frame.width(), frame.height());
        let min = layout.invert(screen.invert(Vec2D::default())) / GRID_SPACING;
        let max = layout.invert(screen.invert(into_vec(Point::new(width, height)))) / GRID_SPACING;
        let position = |x: i64, y: i64| {
            let point = GRID_SPACING * Vec2D { x: x as f64, y: y as f64 };
            into_point(screen.apply(layout.apply(point)))
        };
        let lines = Path::new(|builder| {
            for x in min.x.ceil() as i64..=max.x.floor() as i64 {
                let x = position(x, 0).x;
                builder.move_to(Point::new(x, 0.));
                builder.line_to(Point::new(x, height));
            }
            for y in min.y.ceil() as i64..=max.y.floor() as i64 {
                let y = position(0, y).y;
                builder.move_to(Point::new(0., y));
                builder.line_to(Point::new(width, y));
            }
        });
        frame.stroke(&lines, Stroke::default().with_color(ui::canvas::grid(theme)));
    }

    fn draw_highlight(&self, element: Element, frame: &mut Frame, screen: &Transform, color: Color) {
        match element {
            Element::Node(node) => draw_point_highlight(self.node_position(node), frame, screen, color),
            Element::ControlPoint { path, index } => {
                if let Some(control) = self.control_point(path, index) {
                    draw_point_highlight(control, frame, screen, color);
                }
            }
            Element::Label(label) => {
                let (min, max) = self.label_box(label, MOUSE_REACH / 3. / screen.scale);
                let anchor = self.label_position(label);
                let top_left = into_point(screen.scale * (min - anchor));
                let size = into_point(screen.scale * (max - min));
                let path = Path::rounded_rectangle(top_left, Size::new(size.x, size.y), 3.into());
                frame.with_save(|frame| {
                    frame.translate(into_point(screen.apply(anchor)) - Point::ORIGIN);
                    frame.rotate(Radians(self.diagram.labels[label].rotate as f32));
                    frame.fill(&path, color);
                });
            }
            Element::Path(path) => {
                let width = PATH_HIGHLIGHT_WIDTH + (self.path_width(path) * screen.scale) as f32;
                let line = Path::new(|builder| {
                    builder.move_to(into_point(screen.apply(self.path_points(path).next().unwrap())));
                    for point in self.path_points(path).skip(1) {
                        builder.line_to(into_point(screen.apply(point)));
                    }
                });
                frame.stroke(
                    &line,
                    Stroke {
                        line_cap: LineCap::Round,
                        line_join: LineJoin::Round,
                        ..Stroke::default().with_color(color).with_width(width)
                    },
                );
            }
        }
    }

    fn draw_control_lines(&self, path: usize, frame: &mut Frame, screen: &Transform, theme: &Theme) {
        for [node, control] in self.control_lines(path) {
            let line = Path::line(into_point(screen.apply(node)), into_point(screen.apply(control)));
            frame.stroke(
                &line,
                Stroke {
                    line_dash: LineDash { segments: &[5., 4.], offset: 0 },
                    ..Stroke::default().with_color(ui::canvas::control_line(theme))
                },
            );
        }
    }
}

impl canvas::Program<Message> for Program<'_> {
    type State = State;

    fn update(&self, state: &mut State, event: &Event, bounds: Rectangle, cursor: Cursor) -> Option<Action<Message>> {
        if state.revision != self.canvas.revision {
            *state = State {
                interaction: self.hover(bounds, cursor),
                revision: self.canvas.revision,
            };
        }
        match event {
            Event::Mouse(event) => self.update_mouse(&mut state.interaction, event, bounds, cursor),
            Event::Touch(event) => self.update_touch(&mut state.interaction, *event, bounds, cursor),
            _ => None,
        }
    }

    fn draw(
        &self,
        state: &State,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let drawing_theme = self.themes.active(theme);
        let screen = self.screen(bounds);
        let mut background = Frame::new(renderer, bounds.size());
        background.fill_rectangle(Point::ORIGIN, bounds.size(), into_color(drawing_theme.background));
        let selected = self.canvas.selected;
        let highlight = ui::canvas::highlight(theme, into_color(drawing_theme.background));
        for element in state.interaction.element().into_iter().chain(selected) {
            self.draw_highlight(element, &mut background, &screen, highlight);
        }
        if let Some(Element::Path(path)) = selected {
            for node in self.diagram.paths[path].nodes {
                self.draw_highlight(Element::Node(node), &mut background, &screen, highlight);
            }
            for [_, control] in self.control_lines(path) {
                draw_point_highlight(control, &mut background, &screen, highlight);
            }
        }
        if self.canvas.show_grid {
            self.draw_grid(&mut background, &screen, theme);
        }
        if let Some(Element::Path(path)) = selected {
            self.draw_control_lines(path, &mut background, &screen, theme);
        }
        let diagram = self.canvas.caches.active(theme).draw(renderer, bounds.size(), |frame| {
            let scale = screen.scale as f32;
            frame.translate(Vector::new(screen.offset.x as f32, screen.offset.y as f32));
            frame.scale(scale);
            draw_diagram(self.diagram, &self.canvas.layout, drawing_theme, frame, scale);
        });
        vec![background.into_geometry(), diagram]
    }

    fn mouse_interaction(&self, state: &State, _bounds: Rectangle, _cursor: Cursor) -> mouse::Interaction {
        match state.interaction {
            Interaction::Hovering(Some(Element::Path(_)))
            | Interaction::Pressing {
                element: Some(Element::Path(_)),
                ..
            } => mouse::Interaction::Pointer,
            Interaction::Hovering(Some(_)) if self.canvas.attaching => mouse::Interaction::Pointer,
            Interaction::Hovering(Some(_)) => mouse::Interaction::Grab,
            Interaction::Hovering(None) if self.canvas.attaching => mouse::Interaction::Crosshair,
            Interaction::Hovering(None) => mouse::Interaction::default(),
            _ => mouse::Interaction::Grabbing,
        }
    }
}

fn draw_point_highlight(pos: Vec2D, frame: &mut Frame, screen: &Transform, color: Color) {
    let circle = Path::circle(into_point(screen.apply(pos)), MOUSE_REACH as f32);
    frame.fill(&circle, color);
}

fn segment_distance(start: Vec2D, end: Vec2D, pos: Vec2D) -> f64 {
    let v = end - start;
    let t = ((pos - start) * v / v.sq_norm().max(f64::MIN_POSITIVE)).clamp(0., 1.);
    (start + t * v - pos).norm()
}

fn into_vec(p: Point) -> Vec2D { Vec2D { x: p.x.into(), y: p.y.into() } }
