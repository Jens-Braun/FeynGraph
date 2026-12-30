use std::fmt::Write;

use feyngraph_drawing::{
    Anchor, Backend, Color, Decoration, DecorationKind, Label, PathStyle, Segment, Stroke, Theme, Vec2D,
};

pub struct WolframBackend {
    buf: String,
    scale_x: f64,
    current_stroke: Stroke,
}

impl WolframBackend {
    fn fmt_color(color: &Color) -> String {
        format!("RGBColor[{:.4},{:.4},{:.4}]", color.r, color.g, color.b)
    }

    fn style(&mut self, style: &PathStyle) {
        write!(self.buf, "Thickness[{:.4}],", 0.7 * style.width / self.scale_x).unwrap();
        write!(self.buf, "{},", Self::fmt_color(&style.color)).unwrap();
        match style.stroke {
            Stroke::Solid => {
                if !matches!(self.current_stroke, Stroke::Solid) {
                    self.buf.push_str("Dashing[None],");
                }
                self.current_stroke = Stroke::Solid;
            }
            Stroke::Dashed => {
                self.buf.push_str("Dashed,");
                self.current_stroke = Stroke::Dashed;
            }
            Stroke::Dotted => {
                self.buf.push_str("Dotted,");
                self.current_stroke = Stroke::Dotted;
            }
        }
    }
}

impl Backend for WolframBackend {
    const BASE_SIZE: f64 = 10.;
    const BASE_SIZE_X: f64 = 10.;
    const BASE_SIZE_Y: f64 = 10.;
    type Output = String;

    fn label_text(text: &feyngraph_drawing::LabelText) -> &str {
        &text.name
    }

    fn init(size_x: f64, _size_y: f64, _theme: &Theme) -> Self {
        Self {
            buf: "Graphics[{".to_owned(),
            scale_x: size_x / Self::BASE_SIZE_X,
            current_stroke: Stroke::default(),
        }
    }

    fn finish(mut self) -> Self::Output {
        if self.buf.ends_with(",") {
            let _ = self.buf.pop();
        }
        self.buf.push_str("}]");
        self.buf
    }

    fn draw_label(&mut self, pos: Vec2D, label: &Label) {
        write!(
            self.buf,
            r#"Text["{}",{{{:.4},{:.4}}},{},{{{:.4},{:.4}}}{}],"#,
            Self::label_text(&label.text),
            pos.x,
            -pos.y,
            match label.anchor {
                Anchor::Left => "Left",
                Anchor::Center => "Center",
                Anchor::Right => "Right",
            },
            label.rotate.cos(),
            label.rotate.sin(),
            match label.math {
                true => ",FormatType->TraditionalForm",
                false => "",
            }
        )
        .unwrap();
    }

    fn draw_segment(&mut self, start: Vec2D, segment: &Segment, style: PathStyle) {
        self.style(&style);
        if style.fill {
            self.buf.push_str("FilledCurve[{");
        }
        let end = match segment {
            Segment::Line(end) => {
                write!(
                    self.buf,
                    "Line[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]",
                    start.x, -start.y, end.x, -end.y
                )
                .unwrap();
                end
            }
            Segment::QuadraticBezier(c, end) => {
                write!(
                    self.buf,
                    "BezierCurve[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]",
                    start.x, -start.y, c.x, -c.y, end.x, -end.y
                )
                .unwrap();
                end
            }
            Segment::CubicBezier(c1, c2, end) => {
                write!(
                    self.buf,
                    "BezierCurve[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}},{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]",
                    start.x, -start.y, c1.x, -c1.y, c2.x, -c2.y, end.x, -end.y
                )
                .unwrap();
                end
            }
        };
        if style.close {
            write!(
                self.buf,
                "Line[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]",
                end.x, -end.y, start.x, -start.y
            )
            .unwrap();
        }
        if style.fill {
            self.buf.push_str("}]");
        }
        self.buf.push(',');
        if let Some(decoration) = style.decoration {
            self.draw_decoration(segment.eval(&start, decoration.pos), decoration);
        }
    }

    fn draw_path(
        &mut self,
        start: Vec2D,
        segments: impl Iterator<Item = Segment>,
        style: feyngraph_drawing::PathStyle,
    ) {
        self.style(&style);
        if style.fill {
            self.buf.push_str("FilledCurve[{");
        } else {
            self.buf.push_str("JoinedCurve[{");
        }
        let mut current = start;
        let start_fmt = format!("{{{:.4},{:.4}}},", start.x, -start.y);
        for (i, segment) in segments.enumerate() {
            let origin = if i == 0 { start_fmt.as_str() } else { "" };
            current = match segment {
                Segment::Line(end) => {
                    write!(self.buf, "Line[{{{}{{{:.4},{:.4}}}}}],", origin, end.x, -end.y).unwrap();
                    end
                }
                Segment::QuadraticBezier(c, end) => {
                    write!(
                        self.buf,
                        "BezierCurve[{{{}{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}],",
                        origin, c.x, -c.y, end.x, -end.y
                    )
                    .unwrap();
                    end
                }
                Segment::CubicBezier(c1, c2, end) => {
                    write!(
                        self.buf,
                        "BezierCurve[{{{}{{{:.4},{:.4}}},{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}],",
                        origin, c1.x, -c1.y, c2.x, -c2.y, end.x, -end.y
                    )
                    .unwrap();
                    end
                }
            };
        }
        // Remove trailing comma
        let _ = self.buf.pop();
        self.buf.push_str("}],");
        if style.close {
            write!(
                self.buf,
                "Line[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]",
                current.x, -current.y, start.x, -start.y
            )
            .unwrap();
        }
    }

    fn draw_decoration(&mut self, pos: Vec2D, decoration: Decoration) {
        self.buf.push_str(&Self::fmt_color(&decoration.color));
        self.buf.push(',');
        match decoration.kind {
            DecorationKind::Circle => write!(
                self.buf,
                "Disk[{{{:.4},{:.4}}},{:.4}]",
                pos.x,
                -pos.y,
                decoration.size * Self::BASE_SIZE
            )
            .unwrap(),
            DecorationKind::Triangle => {
                let v = Vec2D::from([0.35 * decoration.size * Self::BASE_SIZE, 0.]).rotate(decoration.rotate);
                let v_perp = v.perp();
                write!(
                    self.buf,
                    "FilledCurve[Line[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}},{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]]",
                    pos[0] + v[0],
                    -pos[1] - v[1],
                    pos[0] - v[0] + v_perp[0],
                    -pos[1] + v[1] - v_perp[1],
                    pos[0] - v[0] - v_perp[0],
                    -pos[1] + v[1] + v_perp[1],
                    pos[0] + v[0],
                    -pos[1] - v[1],
                )
                .unwrap();
            }
            DecorationKind::Cross => {
                let v = std::f64::consts::FRAC_1_SQRT_2
                    * decoration.size
                    * Self::BASE_SIZE
                    * Vec2D::from([1., 1.]).rotate(decoration.rotate);
                write!(
                    self.buf,
                    "Line[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}],Line[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}]",
                    pos[0] + v[0],
                    -pos[1] - v[1],
                    pos[0] - v[0],
                    -pos[1] + v[1],
                    pos[0] - v[0],
                    -pos[1] - v[1],
                    pos[0] + v[0],
                    -pos[1] + v[1],
                )
                .unwrap();
            }
            DecorationKind::Box => {
                let v = std::f64::consts::FRAC_1_SQRT_2
                    * decoration.size
                    * Self::BASE_SIZE
                    * Vec2D::from([-0.5, -0.5]).rotate(decoration.rotate);
                write!(
                    self.buf,
                    "Rectangle[{{{{{:.4},{:.4}}},{{{:.4},{:.4}}}}}],",
                    pos[0] + v[0],
                    -pos[1] - v[1],
                    pos[0] - v[0],
                    -pos[1] + v[1]
                )
                .unwrap();
            }
        }
        self.buf.push(',');
    }
}
