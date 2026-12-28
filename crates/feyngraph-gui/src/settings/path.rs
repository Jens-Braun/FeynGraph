use drawing::{DecorationPos, Path, Segment, Theme};
use iced::{Widget, widget::column};
use model::LineStyle;

use super::{
    SPACING,
    decoration::{self, DecorationSettings, Place, decoration_at},
    field,
    style::{self, StyleSettings},
};
use crate::ui;

const LINE_TYPES: [LineStyle; 9] = [
    LineStyle::None,
    LineStyle::Straight,
    LineStyle::Dashed,
    LineStyle::Dotted,
    LineStyle::Double,
    LineStyle::Wavy,
    LineStyle::Curly,
    LineStyle::Swavy,
    LineStyle::Scurly,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Line,
    QuadraticBezier,
    CubicBezier,
}

impl Shape {
    const ALL: [Self; 3] = [Self::Line, Self::QuadraticBezier, Self::CubicBezier];

    fn name(&self) -> String {
        match self {
            Self::Line => "Line",
            Self::QuadraticBezier => "Quadratic Bezier",
            Self::CubicBezier => "Cubic Bezier",
        }
        .to_owned()
    }
}

impl From<Segment> for Shape {
    fn from(segment: Segment) -> Self {
        match segment {
            Segment::Line(_) => Self::Line,
            Segment::QuadraticBezier(..) => Self::QuadraticBezier,
            Segment::CubicBezier(..) => Self::CubicBezier,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Message {
    Line(LineStyle),
    Shape(Shape),
    Style(style::Message),
    Decoration(decoration::Message),
}

#[derive(Default)]
pub struct PathSettings {
    style: StyleSettings,
    decoration: DecorationSettings,
}

impl PathSettings {
    pub fn reset(&mut self) {
        self.style.reset();
        self.decoration.reset();
    }

    pub fn update(&mut self, message: Message, index: usize, diagram: &mut drawing::Canvas, theme: &Theme) {
        let path = &mut diagram.paths[index];
        match message {
            Message::Line(line) => path.linetype = line,
            Message::Shape(shape) => path.segment = reshape(path, shape),
            Message::Style(message) => self.style.update(message, &mut path.style),
            Message::Decoration(message) => {
                self.decoration
                    .update_at(message, DecorationPos::Path(index), diagram, theme);
            }
        }
    }

    pub fn view<'a>(
        &'a self,
        index: usize,
        diagram: &'a drawing::Canvas,
        theme: &'a Theme,
    ) -> impl Widget<Message> + 'a {
        let path = &diagram.paths[index];
        let is_loop = path.nodes[0] == path.nodes[1];
        let shape = (!is_loop).then(|| {
            let shape = Shape::from(path.segment);
            field("Shape", ui::pick_list(shape, Shape::ALL, Shape::name).on_select(Message::Shape))
        });
        column![
            field(
                "Line",
                ui::pick_list(path.linetype, LINE_TYPES, |line| format!("{line:?}")).on_select(Message::Line)
            ),
            shape,
            self.style
                .view(&path.style, path.linetype, is_loop, theme)
                .map(Message::Style),
            self.decoration
                .view(decoration_at(diagram, DecorationPos::Path(index)), Place::Path)
                .map(Message::Decoration),
        ]
        .spacing(SPACING)
    }
}

fn reshape(path: &Path, shape: Shape) -> Segment {
    let (start, end) = (path.start, path.segment.end());
    match (path.segment, shape) {
        (_, Shape::Line) => Segment::Line(end),
        (Segment::Line(_), Shape::QuadraticBezier) => Segment::QuadraticBezier(0.5 * (start + end), end),
        (Segment::CubicBezier(c1, c2, _), Shape::QuadraticBezier) => {
            Segment::QuadraticBezier(0.25 * (3. * (c1 + c2) - start - end), end)
        }
        (Segment::Line(_), Shape::CubicBezier) => {
            Segment::CubicBezier((2. * start + end) / 3., (start + 2. * end) / 3., end)
        }
        (Segment::QuadraticBezier(c, _), Shape::CubicBezier) => {
            Segment::CubicBezier((start + 2. * c) / 3., (end + 2. * c) / 3., end)
        }
        (segment, _) => segment,
    }
}
