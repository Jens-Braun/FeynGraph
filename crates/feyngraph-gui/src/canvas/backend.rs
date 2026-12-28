use drawing::{
    Anchor, Backend, Decoration, DecorationKind, Label, LabelText, PathStyle, Segment, Stroke, Theme, Transform, Vec2D,
    tex::{Formula, LINE_WIDTH, Piece},
};
use iced::{
    Color, Point, Radians, Rectangle, Renderer, Size, Vector,
    advanced::{self, text::Paragraph},
    alignment::Vertical,
    widget::{
        canvas::{self, Frame, Path, Text, path::Builder},
        text::{Alignment, LineHeight},
    },
};

const LINE_HEIGHT: LineHeight = LineHeight::Relative(1.);
const DASH_LENGTH: f64 = 5.;
const DASH_GAP: f64 = 3.;
const DOT_DISTANCE: f64 = 3.;
const CURVE_POINTS: usize = 64;
pub const PAGE: Vec2D = Vec2D {
    x: ShapeBackend::BASE_SIZE_X,
    y: ShapeBackend::BASE_SIZE_Y,
};

pub enum Shape {
    Stroke {
        path: Path,
        color: Color,
        width: f32,
    },
    Fill {
        path: Path,
        color: Color,
    },
    Formula {
        pieces: Vec<Piece>,
        color: Color,
        pos: Point,
        origin: Vector,
        size: f32,
        rotate: f32,
    },
    Text {
        text: Text,
        pos: Point,
        rotate: f32,
    },
}

impl Shape {
    // Workaround: `iced` does not scale stroke widths with the frame, so they are multiplied by `scale`.
    fn draw(self, frame: &mut Frame, scale: f32) {
        match self {
            Self::Stroke { path, color, width } => {
                let stroke = canvas::Stroke::default().with_color(color).with_width(width * scale);
                frame.stroke(&path, stroke);
            }
            Self::Fill { path, color } => frame.fill(&path, color),
            Self::Formula {
                pieces,
                color,
                pos,
                origin,
                size,
                rotate,
            } => frame.with_save(|frame| {
                frame.translate(Vector::new(pos.x, pos.y));
                if rotate != 0. {
                    frame.rotate(Radians(rotate));
                }
                frame.translate(origin);
                frame.scale(size);
                for piece in pieces {
                    let color = piece.color.map_or(color, into_color);
                    let path = piece_path(&piece);
                    if piece.fill {
                        frame.fill(&path, color);
                    } else {
                        let width = LINE_WIDTH as f32 * size * scale;
                        frame.stroke(&path, canvas::Stroke::default().with_color(color).with_width(width));
                    }
                }
            }),
            Self::Text { text, pos, rotate } => frame.with_save(|frame| {
                frame.translate(Vector::new(pos.x, pos.y));
                if rotate != 0. {
                    frame.rotate(Radians(rotate));
                }
                frame.fill_text(text);
            }),
        }
    }
}

pub struct ShapeBackend {
    shapes: Vec<Shape>,
    foreground: Color,
    font_size: f32,
}

impl Backend for ShapeBackend {
    const BASE_SIZE: f64 = 300.;
    const BASE_SIZE_X: f64 = 300.;
    const BASE_SIZE_Y: f64 = 300.;

    type Output = Vec<Shape>;

    fn label_text(text: &LabelText) -> &str { &text.display_name }

    fn init(_size_x: f64, _size_y: f64, theme: &Theme) -> Self {
        Self {
            shapes: Vec::new(),
            foreground: into_color(theme.foreground),
            font_size: font_size(theme),
        }
    }

    fn finish(self) -> Self::Output { self.shapes }

    fn draw_label(&mut self, pos: Vec2D, label: &Label) {
        let shape = match formula(label) {
            Some(formula) => Shape::Formula {
                origin: Vector::new(
                    left(label.anchor, formula.width as f32 * self.font_size),
                    0.5 * (formula.height - formula.depth) as f32 * self.font_size,
                ),
                pieces: formula.pieces,
                color: self.foreground,
                pos: into_point(pos),
                size: self.font_size,
                rotate: label.rotate as f32,
            },
            None => Shape::Text {
                text: Text {
                    content: Self::label_text(&label.text).to_owned(),
                    color: self.foreground,
                    size: self.font_size.into(),
                    line_height: LINE_HEIGHT,
                    align_x: match label.anchor {
                        Anchor::Left => Alignment::Left,
                        Anchor::Center => Alignment::Center,
                        Anchor::Right => Alignment::Right,
                    },
                    align_y: Vertical::Center,
                    ..Text::default()
                },
                pos: into_point(pos),
                rotate: label.rotate as f32,
            },
        };
        self.shapes.push(shape);
    }

    fn draw_segment(&mut self, start: Vec2D, segment: &Segment, style: PathStyle) {
        self.draw_path(start, std::iter::once(*segment), style);
    }

    fn draw_path(&mut self, start: Vec2D, segments: impl Iterator<Item = Segment>, style: PathStyle) {
        let segments: Vec<_> = segments.chain(style.close.then_some(Segment::Line(start))).collect();
        let color = into_color(style.color);
        let width = (style.width * Self::BASE_SIZE) as f32;
        let path = Path::new(|builder| {
            builder.move_to(into_point(start));
            for segment in &segments {
                push_segment(builder, *segment);
            }
            if style.close {
                builder.close();
            }
        });
        if style.fill {
            self.shapes.push(Shape::Fill { path: path.clone(), color });
        }
        self.shapes.push(match style.stroke {
            Stroke::Solid => Shape::Stroke { path, color, width },
            Stroke::Dashed => Shape::Stroke {
                path: Polyline::new(start, &segments).dashes(),
                color,
                width,
            },
            Stroke::Dotted => Shape::Fill {
                path: Polyline::new(start, &segments).dots(0.5 * width),
                color,
            },
        });
    }

    fn draw_decoration(&mut self, pos: Vec2D, decoration: Decoration) {
        let color = into_color(decoration.color);
        let radius = 0.5 * decoration.size * Self::BASE_SIZE;
        let corner = |x: f64, y: f64| into_point(pos + radius * Vec2D { x, y }.rotate(decoration.rotate));
        let shape = match decoration.kind {
            DecorationKind::Circle => Shape::Fill {
                path: Path::circle(into_point(pos), radius as f32),
                color,
            },
            DecorationKind::Triangle => Shape::Fill {
                path: polygon([corner(1., 0.), corner(-1., 1.), corner(-1., -1.)]),
                color,
            },
            DecorationKind::Box => Shape::Fill {
                path: polygon([corner(-1., -1.), corner(1., -1.), corner(1., 1.), corner(-1., 1.)]),
                color,
            },
            DecorationKind::Cross => Shape::Stroke {
                path: Path::new(|builder| {
                    let x = std::f64::consts::SQRT_2;
                    builder.move_to(corner(x, x));
                    builder.line_to(corner(-x, -x));
                    builder.move_to(corner(-x, x));
                    builder.line_to(corner(x, -x));
                }),
                color,
                width: 1.,
            },
        };
        self.shapes.push(shape);
    }
}

// Workaround: the renderers of `iced` disagree on dashed lines, `wgpu` dashes before and `vello_cpu` after the
// frame is transformed. Dashes and dots are therefore built as separate paths.
struct Polyline {
    points: Vec<Vec2D>,
    lengths: Vec<f64>,
}

impl Polyline {
    fn new(start: Vec2D, segments: &[Segment]) -> Self {
        let mut points = vec![start];
        let mut lengths = vec![0.];
        let mut length = 0.;
        let mut previous = start;
        for segment in segments {
            let start = previous;
            let count = if matches!(segment, Segment::Line(_)) { 1 } else { CURVE_POINTS };
            for i in 1..=count {
                let point = segment.eval(&start, i as f64 / count as f64);
                length += (point - previous).norm();
                points.push(point);
                lengths.push(length);
                previous = point;
            }
        }
        Self { points, lengths }
    }

    fn length(&self) -> f64 { self.lengths[self.lengths.len() - 1] }

    fn eval(&self, length: f64) -> Vec2D {
        let i = self
            .lengths
            .partition_point(|l| *l < length)
            .clamp(1, self.lengths.len() - 1);
        let (start, end) = (self.lengths[i - 1], self.lengths[i]);
        let t = (length - start) / (end - start).max(f64::MIN_POSITIVE);
        self.points[i - 1] + t * (self.points[i] - self.points[i - 1])
    }

    fn pattern(&self, period: f64) -> impl Iterator<Item = f64> {
        let length = self.length();
        (0..)
            .map(move |i| f64::from(i) * period)
            .take_while(move |l| *l < length)
    }

    fn dashes(&self) -> Path {
        Path::new(|builder| {
            for start in self.pattern(DASH_LENGTH + DASH_GAP) {
                let end = (start + DASH_LENGTH).min(self.length());
                builder.move_to(into_point(self.eval(start)));
                for (point, length) in self.points.iter().zip(&self.lengths) {
                    if start < *length && *length < end {
                        builder.line_to(into_point(*point));
                    }
                }
                builder.line_to(into_point(self.eval(end)));
            }
        })
    }

    fn dots(&self, radius: f32) -> Path {
        Path::new(|builder| {
            for length in self.pattern(DOT_DISTANCE) {
                builder.circle(into_point(self.eval(length)), radius);
            }
        })
    }
}

pub fn draw_diagram(diagram: &drawing::Canvas, layout: &Transform, theme: &Theme, frame: &mut Frame, scale: f32) {
    let mut backend = ShapeBackend::init(ShapeBackend::BASE_SIZE_X, ShapeBackend::BASE_SIZE_Y, theme);
    diagram.draw(&mut backend, layout, theme);
    for shape in backend.finish() {
        shape.draw(frame, scale);
    }
}

pub fn label_bounds(label: &Label, theme: &Theme) -> Rectangle {
    let size = font_size(theme);
    let (width, height) = match formula(label) {
        Some(formula) => (formula.width as f32 * size, (formula.height + formula.depth) as f32 * size),
        None => (text_width(&label.text.display_name, size), size),
    };
    Rectangle {
        x: left(label.anchor, width),
        y: -0.5 * height,
        width,
        height,
    }
}

fn formula(label: &Label) -> Option<Formula> { Formula::new(ShapeBackend::label_text(&label.text), label.math) }

fn piece_path(piece: &Piece) -> Path {
    Path::new(|builder| {
        for outline in &piece.outlines {
            builder.move_to(into_point(outline.start));
            for segment in &outline.segments {
                push_segment(builder, *segment);
            }
            if outline.close {
                builder.close();
            }
        }
    })
}

fn left(anchor: Anchor, width: f32) -> f32 {
    match anchor {
        Anchor::Left => 0.,
        Anchor::Center => -0.5 * width,
        Anchor::Right => -width,
    }
}

fn text_width(content: &str, size: f32) -> f32 {
    let text = Text::default();
    <Renderer as advanced::text::Renderer>::Paragraph::with_text(advanced::Text {
        content,
        bounds: Size::INFINITE,
        size: size.into(),
        line_height: LINE_HEIGHT,
        font: text.font,
        align_x: text.align_x,
        align_y: text.align_y,
        shaping: text.shaping,
        wrapping: text.wrapping,
        ellipsis: text.ellipsis,
        hint_factor: None,
    })
    .min_bounds()
    .width
}

fn font_size(theme: &Theme) -> f32 { (theme.font_size * ShapeBackend::BASE_SIZE) as f32 }

fn push_segment(builder: &mut Builder, segment: Segment) {
    match segment {
        Segment::Line(end) => builder.line_to(into_point(end)),
        Segment::QuadraticBezier(c, end) => builder.quadratic_curve_to(into_point(c), into_point(end)),
        Segment::CubicBezier(c1, c2, end) => builder.bezier_curve_to(into_point(c1), into_point(c2), into_point(end)),
    }
}

fn polygon<const N: usize>(corners: [Point; N]) -> Path {
    Path::new(|builder| {
        builder.move_to(corners[0]);
        for corner in &corners[1..] {
            builder.line_to(*corner);
        }
        builder.close();
    })
}

pub fn into_point(v: Vec2D) -> Point { Point::new(v.x as f32, v.y as f32) }

pub fn into_color(color: drawing::Color) -> Color { Color::from_rgb8(color.r, color.g, color.b) }
