use itertools::Itertools;
use model::{LineStyle, ParticleBase, ParticleDraw};

use super::{
    backend::Backend,
    consts::*,
    math::Vec2D,
    style::{Anchor, Decoration, DecorationKind, PathStyle, Stroke},
};
use crate::{canvas::Transform, style::Theme};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LabelText {
    pub name: String,
    pub display_name: String,
}

impl From<&str> for LabelText {
    fn from(text: &str) -> Self {
        Self {
            name: text.to_owned(),
            display_name: text.to_owned(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LabelPos {
    Node { node: usize, offset: Vec2D },
    Path { path: usize, offset: Vec2D },
    Absolute(Vec2D),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Label {
    pub pos: LabelPos,
    pub text: LabelText,
    pub rotate: f64,
    pub anchor: Anchor,
    pub math: bool,
}

impl Label {
    pub(crate) fn external(text: LabelText, node: usize, anchor: Anchor, theme: &Theme) -> Self {
        let x = match anchor {
            Anchor::Left => theme.external_label_distance,
            Anchor::Center => 0.,
            Anchor::Right => -theme.external_label_distance,
        };
        Self {
            pos: LabelPos::Node {
                node,
                offset: Vec2D { x, y: 0. },
            },
            text,
            rotate: 0.,
            anchor,
            math: true,
        }
    }

    pub(crate) fn propagator(particle: &(impl ParticleBase + ParticleDraw), path: usize, theme: &Theme) -> Self {
        Self {
            pos: LabelPos::Path {
                path,
                offset: Vec2D {
                    x: 0.,
                    y: theme.propagator_label_distance,
                },
            },
            text: LabelText {
                name: particle.name().to_owned(),
                display_name: particle.display_name().to_owned(),
            },
            rotate: 0.,
            anchor: Anchor::Center,
            math: true,
        }
    }

    pub(crate) fn bounding_box(&self, pos: Vec2D, base_size: f64, theme: &Theme) -> (Vec2D, Vec2D) {
        let width = base_size * self.text.name.chars().count() as f64 * theme.character_width;
        let height = base_size * theme.font_size;
        let left = match self.anchor {
            Anchor::Left => pos.x,
            Anchor::Center => pos.x - 0.5 * width,
            Anchor::Right => pos.x - width,
        };
        (
            Vec2D {
                x: left,
                y: pos.y - 0.5 * height,
            },
            Vec2D {
                x: left + width,
                y: pos.y + 0.5 * height,
            },
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecorationPos {
    Node(usize),
    Path(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    pub nodes: [usize; 2],
    pub start: Vec2D,
    pub segment: Segment,
    pub style: PathStyle,
    pub linetype: LineStyle,
}

impl Path {
    pub fn eval(&self, t: f64) -> Vec2D { self.segment.eval(&self.start, t) }

    pub fn unit_tangent(&self, t: f64) -> Vec2D { self.segment.unit_tangent(&self.start, t) }

    pub(crate) fn arclen(&self) -> f64 {
        (0..ARCLEN_RESOLUTION)
            .into_iter()
            .map(|i| self.eval(i as f64 / (ARCLEN_RESOLUTION - 1) as f64))
            .tuple_windows()
            .map(|(x1, x2)| (x2 - x1).norm())
            .sum::<f64>()
    }

    pub(crate) fn arclen_parameterization(&self, l: f64) -> f64 {
        let mut current_len = 0.;
        let mut current_vec = self.start;
        for i in 1..ARCLEN_RESOLUTION {
            let next = self.eval(i as f64 / (ARCLEN_RESOLUTION - 1) as f64);
            let dl = (next - current_vec).norm();
            if current_len + dl >= l {
                return f64::clamp(
                    (i as f64 + (l - current_len - dl) / dl) / (ARCLEN_RESOLUTION - 1) as f64,
                    0.,
                    1.,
                );
            } else {
                current_vec = next;
                current_len += dl;
            }
        }
        1.
    }

    pub(crate) fn raw_supports(&self, pattern_count: usize) -> Vec<Vec2D> {
        let segment_len = self.arclen() / (pattern_count - 1) as f64;
        (0..pattern_count)
            .map(|i| Vec2D::from([segment_len * i as f64, 0.]))
            .collect()
    }

    pub(crate) fn transform_along(&self, x: Vec2D) -> Vec2D {
        let t = self.arclen_parameterization(x[0]);
        let v = self.eval(t);
        let normal = self.unit_tangent(t).perp();
        return v + x[1] * normal;
    }

    pub(crate) fn bounding_box(&self) -> (Vec2D, Vec2D) { self.segment.bounding_box(&self.start) }

    pub(crate) fn transformed(&self, transform: &Transform) -> Self {
        let mut path = self.clone();
        path.start = transform.apply(path.start);
        path.segment.map(|v| transform.apply(v));
        path
    }

    pub(crate) fn shift(&mut self, v: Vec2D) {
        self.start = self.start + v;
        self.segment.map(|x| x + v);
    }

    pub(crate) fn draw<B: Backend>(&self, b: &mut B, theme: &Theme) {
        let (loop_multiplier, loop_reduction) = if self.nodes[0] == self.nodes[1] {
            (theme.self_loop_multiplier, theme.self_loop_reduction)
        } else {
            (1, 1.)
        };
        let pattern_count = (self.style.pattern_count.unwrap_or(theme.pattern_count) * loop_multiplier).max(2);
        let wavy_amplitude = loop_reduction * self.style.amplitude.unwrap_or(theme.wavy_amplitude) * B::BASE_SIZE;
        let curly_amplitude = loop_reduction * self.style.amplitude.unwrap_or(theme.curly_amplitude) * B::BASE_SIZE;
        match self.linetype {
            LineStyle::None => {
                b.draw_segment(self.start, &self.segment, self.style);
            }
            LineStyle::Dashed => {
                b.draw_segment(self.start, &self.segment, self.style.stroke(Stroke::Dashed));
            }
            LineStyle::Dotted => {
                b.draw_segment(self.start, &self.segment, self.style.stroke(Stroke::Dotted));
            }
            LineStyle::Straight => {
                b.draw_segment(self.start, &self.segment, self.style);
                self.draw_decoration(
                    b,
                    Decoration {
                        color: self.style.color,
                        kind: DecorationKind::Triangle,
                        pos: 0.5,
                        rotate: 0.,
                        size: theme.decoration_size,
                    },
                );
            }
            LineStyle::Wavy => {
                self.draw_wavy(b, pattern_count, wavy_amplitude);
            }
            LineStyle::Curly => {
                self.draw_curly(b, pattern_count, curly_amplitude);
            }
            LineStyle::Swavy => {
                self.draw_wavy(b, pattern_count, wavy_amplitude);
                b.draw_segment(self.start, &self.segment, self.style);
            }
            LineStyle::Scurly => {
                self.draw_curly(b, pattern_count, curly_amplitude);
                b.draw_segment(self.start, &self.segment, self.style);
            }
            LineStyle::Double => {
                b.draw_segment(self.start, &self.segment, self.style.width(self.style.width * 2.5));
                b.draw_segment(
                    self.start,
                    &self.segment,
                    self.style.width(self.style.width * 0.75).color(theme.background),
                );
            }
        }
    }

    fn draw_wavy<B: Backend>(&self, b: &mut B, pattern_count: usize, amplitude: f64) {
        b.draw_path(
            self.start,
            self.raw_supports(pattern_count)
                .into_iter()
                .tuple_windows()
                .map(|(s1, s2)| {
                    let v = s2 - s1;
                    let v_p = amplitude * v.normalize().perp();
                    Segment::CubicBezier(
                        self.transform_along(s1 + 0.5 * v + v_p),
                        self.transform_along(s1 + 0.5 * v - v_p),
                        self.transform_along(s2),
                    )
                }),
            self.style,
        );
    }

    fn draw_curly<B: Backend>(&self, b: &mut B, pattern_count: usize, amplitude: f64) {
        b.draw_path(
            self.start,
            self.raw_supports(pattern_count)
                .into_iter()
                .tuple_windows()
                .enumerate()
                .flat_map(|(i, (xi, xf))| {
                    let v = xf - xi;
                    let d = v.norm();
                    let s1 = xi + d * CURL_SUPPORT[0];
                    let c11 = xi + amplitude * CURL_CONTROL[0];
                    let c12 = s1 + amplitude * CURL_CONTROL[1];
                    if i + 2 == pattern_count {
                        vec![Segment::CubicBezier(
                            self.transform_along(c11),
                            self.transform_along(c12),
                            self.transform_along(xf),
                        )]
                    } else {
                        let s2 = xi + d * CURL_SUPPORT[1];
                        let c21 = s1 + amplitude * CURL_CONTROL[2];
                        let c22 = s2 + amplitude * CURL_CONTROL[3];
                        vec![
                            Segment::CubicBezier(
                                self.transform_along(c11),
                                self.transform_along(c12),
                                self.transform_along(s1),
                            ),
                            Segment::CubicBezier(
                                self.transform_along(c21),
                                self.transform_along(c22),
                                self.transform_along(s2),
                            ),
                        ]
                    }
                }),
            self.style,
        );
    }

    pub(crate) fn draw_decoration<B: Backend>(&self, b: &mut B, mut decoration: Decoration) {
        decoration.rotate += self.unit_tangent(decoration.pos).arg();
        b.draw_decoration(self.eval(decoration.pos), decoration);
    }

    pub fn closest(&self, pos: Vec2D) -> (f64, f64) {
        (0..ARCLEN_RESOLUTION)
            .map(|i| i as f64 / (ARCLEN_RESOLUTION - 1) as f64)
            .map(|t| (t, (self.eval(t) - pos).norm()))
            .min_by(|(_, d1), (_, d2)| d1.total_cmp(d2))
            .unwrap()
    }

    pub(crate) fn set_endpoints(&mut self, start: Vec2D, end: Vec2D) {
        let old_start = self.start;
        let old = self.segment.end() - old_start;
        let new = end - start;
        self.start = start;
        if old.sq_norm() == 0. {
            self.segment = Segment::Line(end);
            return;
        }
        let along = (new * old) / old.sq_norm();
        let across = (new * old.perp()) / old.sq_norm();
        self.segment.map(|v| {
            let v = v - old_start;
            start + along * v + across * v.perp()
        });
        *self.segment.end_mut() = end;
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Segment {
    Line(Vec2D),
    QuadraticBezier(Vec2D, Vec2D),
    CubicBezier(Vec2D, Vec2D, Vec2D),
}

impl Segment {
    pub fn eval(&self, x1: &Vec2D, t: f64) -> Vec2D {
        if t < 0. || t > 1. {
            return Vec2D::from([f64::NAN, f64::NAN]);
        }
        match self {
            Self::Line(x2) => {
                return (1. - t) * *x1 + t * *x2;
            }
            Self::QuadraticBezier(c, x2) => {
                let tp = 1. - t;
                return tp * (tp * *x1 + t * *c) + t * (tp * *c + t * *x2);
            }
            Self::CubicBezier(c1, c2, x2) => {
                let tp = 1. - t;
                return tp.powi(3) * *x1 + 3. * tp * tp * t * *c1 + 3. * tp * t * t * *c2 + t.powi(3) * *x2;
            }
        }
    }

    fn bounding_box(&self, x1: &Vec2D) -> (Vec2D, Vec2D) {
        match self {
            Self::Line(x2) => {
                let (xmin, xmax) = if x1[0] < x2[0] { (x1[0], x2[0]) } else { (x2[0], x1[0]) };
                let (ymin, ymax) = if x1[1] < x2[1] { (x1[1], x2[1]) } else { (x2[1], x1[1]) };
                (Vec2D::from([xmin, ymin]), Vec2D::from([xmax, ymax]))
            }
            Self::QuadraticBezier(c, x2) => {
                let tx = (c[0] - x1[0]) / (2. * c[0] - x1[0] - x2[0]);
                let ty = (c[1] - x1[1]) / (2. * c[1] - x1[1] - x2[1]);
                let x = self.eval(x1, tx)[0];
                let y = self.eval(x1, ty)[1];
                let xmin = [x, x1[0], x2[0]].into_iter().reduce(f64::min).unwrap();
                let xmax = [x, x1[0], x2[0]].into_iter().reduce(f64::max).unwrap();
                let ymin = [y, x1[1], x2[1]].into_iter().reduce(f64::min).unwrap();
                let ymax = [y, x1[1], x2[1]].into_iter().reduce(f64::max).unwrap();
                (Vec2D::from([xmin, ymin]), Vec2D::from([xmax, ymax]))
            }
            Self::CubicBezier(c1, c2, x2) => {
                fn t_ext(x1: f64, c1: f64, c2: f64, x2: f64) -> (f64, f64) {
                    let denom = (3. * (c1 - c2) - x1 + x2).recip();
                    let sqrt = f64::sqrt((c1 - c2) * (c1 - c2) + c1 * c2 - c2 * x1 - c1 * x2 + x1 * x2);
                    let num1 = 2. * c1 - c2 - x1;
                    ((num1 + sqrt) * denom, (num1 - sqrt) * denom)
                }
                let (tx1, tx2) = t_ext(x1[0], c1[0], c2[0], x2[0]);
                let (xe1, xe2) = (self.eval(x1, tx1)[0], self.eval(x1, tx2)[0]);
                let (ty1, ty2) = t_ext(x1[1], c1[1], c2[1], x2[1]);
                let (ye1, ye2) = (self.eval(x1, ty1)[1], self.eval(x1, ty2)[1]);
                let xmin = [xe1, xe2, x1[0], x2[0]].into_iter().reduce(f64::min).unwrap();
                let xmax = [xe1, xe2, x1[0], x2[0]].into_iter().reduce(f64::max).unwrap();
                let ymin = [ye1, ye2, x1[1], x2[1]].into_iter().reduce(f64::min).unwrap();
                let ymax = [ye1, ye2, x1[1], x2[1]].into_iter().reduce(f64::max).unwrap();
                (Vec2D::from([xmin, ymin]), Vec2D::from([xmax, ymax]))
            }
        }
    }

    fn map(&mut self, f: impl Fn(Vec2D) -> Vec2D) {
        match self {
            Self::Line(end) => *end = f(*end),
            Self::QuadraticBezier(c, end) => {
                *c = f(*c);
                *end = f(*end);
            }
            Self::CubicBezier(c1, c2, end) => {
                *c1 = f(*c1);
                *c2 = f(*c2);
                *end = f(*end);
            }
        }
    }

    fn unit_tangent(&self, x1: &Vec2D, t: f64) -> Vec2D {
        if t < 0. || t > 1. {
            return Vec2D::from([f64::NAN, f64::NAN]);
        }
        match self {
            Self::Line(x2) => {
                return (*x2 - *x1).normalize();
            }
            Self::QuadraticBezier(c, x2) => {
                let tp = 1. - t;
                return (*c - 2. * t * *c - tp * *x1 + t * *x2).normalize();
            }
            Self::CubicBezier(c1, c2, x2) => {
                let tp = 1. - t;
                return (*c2 * (2. - 3. * t) * t + *c1 * tp * (1. - 3. * t) - tp * tp * *x1 + t * t * *x2).normalize();
            }
        }
    }

    pub(crate) fn invert(&mut self, start: Vec2D) -> Vec2D {
        match self {
            Self::Line(end) => std::mem::replace(end, start),
            Self::QuadraticBezier(_, end) => std::mem::replace(end, start),
            Self::CubicBezier(c1, c2, end) => {
                std::mem::swap(c1, c2);
                std::mem::replace(end, start)
            }
        }
    }

    pub fn end(&self) -> Vec2D {
        match self {
            Self::Line(end) | Self::QuadraticBezier(_, end) | Self::CubicBezier(.., end) => *end,
        }
    }

    fn end_mut(&mut self) -> &mut Vec2D {
        match self {
            Self::Line(end) | Self::QuadraticBezier(_, end) | Self::CubicBezier(.., end) => end,
        }
    }
}
