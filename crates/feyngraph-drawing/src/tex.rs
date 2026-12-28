use std::{collections::HashMap, sync::LazyLock};

use ratex_layout::{LayoutOptions, layout, to_display_list};
use ratex_types::{Color as TexColor, DisplayItem, PathCommand};
use ttf_parser::{Face, OutlineBuilder};

use crate::{components::Segment, math::Vec2D, style::Color};

pub const LINE_WIDTH: f64 = 0.04;
const FOREGROUND: TexColor = TexColor { r: -1., g: -1., b: -1., a: 1. };
const FONTS: [&str; 19] = [
    "AMS-Regular",
    "Caligraphic-Regular",
    "Fraktur-Bold",
    "Fraktur-Regular",
    "Main-Bold",
    "Main-BoldItalic",
    "Main-Italic",
    "Main-Regular",
    "Math-BoldItalic",
    "Math-Italic",
    "SansSerif-Bold",
    "SansSerif-Italic",
    "SansSerif-Regular",
    "Script-Regular",
    "Size1-Regular",
    "Size2-Regular",
    "Size3-Regular",
    "Size4-Regular",
    "Typewriter-Regular",
];

static FACES: LazyLock<HashMap<&str, Face<'static>>> = LazyLock::new(|| {
    FONTS
        .into_iter()
        .filter_map(|name| {
            let bytes = ratex_katex_fonts::ttf_bytes(&format!("KaTeX_{name}.ttf"))?;
            let face = Face::parse(Box::leak(bytes.into_owned().into_boxed_slice()), 0).ok()?;
            Some((name, face))
        })
        .collect()
});

#[derive(Debug, Clone)]
pub struct Formula {
    pub width: f64,
    pub height: f64,
    pub depth: f64,
    pub pieces: Vec<Piece>,
}

#[derive(Debug, Clone)]
pub struct Piece {
    pub outlines: Vec<Outline>,
    pub color: Option<Color>,
    pub fill: bool,
}

#[derive(Debug, Clone)]
pub struct Outline {
    pub start: Vec2D,
    pub segments: Vec<Segment>,
    pub close: bool,
}

impl Formula {
    pub fn new(tex: &str, math: bool) -> Option<Self> {
        let nodes = if math {
            ratex_parser::parse(tex)
        } else {
            ratex_parser::parse(&format!("\\text{{{tex}}}"))
        };
        let options = LayoutOptions {
            color: FOREGROUND,
            ..LayoutOptions::default()
        };
        let list = to_display_list(&layout(&nodes.ok()?, &options));
        Some(Self {
            width: list.width,
            height: list.height,
            depth: list.depth,
            pieces: list
                .items
                .iter()
                .map(|item| piece(item, list.height))
                .collect::<Option<_>>()?,
        })
    }
}

struct Pen {
    outlines: Vec<Outline>,
    origin: Vec2D,
    scale: Vec2D,
}

impl Pen {
    fn new(origin: Vec2D, scale: Vec2D) -> Self {
        Self {
            outlines: Vec::new(),
            origin,
            scale,
        }
    }

    fn point(&self, x: f64, y: f64) -> Vec2D {
        Vec2D {
            x: self.origin.x + self.scale.x * x,
            y: self.origin.y + self.scale.y * y,
        }
    }

    fn start(&mut self, start: Vec2D) {
        self.outlines.push(Outline {
            start,
            segments: Vec::new(),
            close: false,
        });
    }

    fn push(&mut self, segment: Segment) {
        if let Some(outline) = self.outlines.last_mut() {
            outline.segments.push(segment);
        }
    }

    fn finish(&mut self) {
        if let Some(outline) = self.outlines.last_mut() {
            outline.close = true;
        }
    }
}

impl OutlineBuilder for Pen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.start(self.point(x.into(), y.into()));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.push(Segment::Line(self.point(x.into(), y.into())));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.push(Segment::QuadraticBezier(
            self.point(x1.into(), y1.into()),
            self.point(x.into(), y.into()),
        ));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.push(Segment::CubicBezier(
            self.point(x1.into(), y1.into()),
            self.point(x2.into(), y2.into()),
            self.point(x.into(), y.into()),
        ));
    }

    fn close(&mut self) {
        self.finish();
    }
}

fn piece(item: &DisplayItem, baseline: f64) -> Option<Piece> {
    let pen = |x: f64, y: f64| Pen::new(Vec2D { x, y: y - baseline }, Vec2D { x: 1., y: 1. });
    let (pen, color, fill) = match item {
        DisplayItem::GlyphPath {
            x,
            y,
            scale,
            font,
            char_code,
            color,
        } => {
            let face = FACES.get(font.as_str())?;
            let glyph = face.glyph_index(char::from_u32(*char_code)?)?;
            let scale = scale / f64::from(face.units_per_em());
            let mut pen = Pen::new(Vec2D { x: *x, y: y - baseline }, Vec2D { x: scale, y: -scale });
            face.outline_glyph(glyph, &mut pen);
            (pen, color, true)
        }
        DisplayItem::Line {
            x, y, width, thickness, color, ..
        } => (rectangle(pen(*x, y - 0.5 * thickness), *width, *thickness), color, true),
        DisplayItem::Rect { x, y, width, height, color } => (rectangle(pen(*x, *y), *width, *height), color, true),
        DisplayItem::Path { x, y, commands, fill, color } => {
            let mut pen = pen(*x, *y);
            for command in commands {
                match *command {
                    PathCommand::MoveTo { x, y } => pen.start(pen.point(x, y)),
                    PathCommand::LineTo { x, y } => pen.push(Segment::Line(pen.point(x, y))),
                    PathCommand::QuadTo { x1, y1, x, y } => {
                        pen.push(Segment::QuadraticBezier(pen.point(x1, y1), pen.point(x, y)));
                    }
                    PathCommand::CubicTo { x1, y1, x2, y2, x, y } => {
                        pen.push(Segment::CubicBezier(pen.point(x1, y1), pen.point(x2, y2), pen.point(x, y)));
                    }
                    PathCommand::Close => pen.finish(),
                }
            }
            (pen, color, *fill)
        }
    };
    let channel = |value: f32| (255. * value).round() as u8;
    Some(Piece {
        outlines: pen.outlines,
        color: (*color != FOREGROUND).then(|| Color {
            r: channel(color.r),
            g: channel(color.g),
            b: channel(color.b),
        }),
        fill,
    })
}

fn rectangle(mut pen: Pen, width: f64, height: f64) -> Pen {
    pen.start(pen.point(0., 0.));
    for (x, y) in [(width, 0.), (width, height), (0., height)] {
        pen.push(Segment::Line(pen.point(x, y)));
    }
    pen.finish();
    pen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tex_text() {
        let sources = [
            r"é ü \char65 \verb|a| % c",
            r"\bar{\nu}_\mu(3)",
            r"\frac{a^{2}}{\sqrt[3]{b}}",
            r"\left( \int_0^\infty \slashed{p} \right]",
            r"\color{red}{x} \text{a b $c$} \begin{pmatrix}1&2\\3&4\end{pmatrix}",
            r"\underbrace{x}_{y} \widetilde{abc} \xrightarrow{f}",
            r"\rule{1em}{2em}\hspace{-3em}\phantom{x}",
            r"\bar{\nu}_\mu(3)",
            r"\frac{a^{2}}{\sqrt[3]{b}}",
            "u",
        ];
        for tex in sources {
            let formula = Formula::new(tex, true).expect(tex);
            assert!(formula.width > 0. && !formula.pieces.is_empty(), "{tex}");
        }
        assert!(Formula::new(r"\bar{x", true).is_none());
    }
}
