use std::f64::consts::{PI, TAU};

use drawing::{DecorationPos, Segment, Theme, Transform, Vec2D};
use iced::{
    Point, Rectangle, Renderer,
    mouse::Cursor,
    widget::canvas::{Frame, Geometry, Path, Program},
};

use super::model::{Components, Particle, Vertex};
use crate::{
    canvas::backend::{draw_diagram, into_color},
    theme::Themes,
};

const LINE_LENGTH: f64 = 110.;
const LEG_LENGTH: f64 = 38.;
const CORNER_RADIUS: f32 = 6.;

#[derive(Clone, Copy)]
pub enum Item<'a> {
    Particle(&'a Particle),
    Vertex(&'a Vertex),
}

pub struct Sample<'a> {
    pub item: Item<'a>,
    pub components: &'a Components,
    pub themes: &'a Themes,
}

impl Sample<'_> {
    fn diagram(&self, theme: &Theme) -> drawing::Canvas {
        let mut diagram = drawing::Canvas::default();
        match self.item {
            Item::Particle(particle) => {
                let end = Vec2D { x: 0.5 * LINE_LENGTH, y: 0. };
                diagram.nodes = vec![-1. * end, end];
                self.push_line(&mut diagram, particle, [0, 1], LINE_LENGTH, theme);
            }
            Item::Vertex(vertex) => {
                let degree = vertex.particles.len();
                diagram.nodes.push(Vec2D::default());
                for (i, particle) in vertex.particles.iter().enumerate() {
                    let angle = PI + TAU * i as f64 / degree as f64;
                    diagram.nodes.push(Vec2D::from_polar(LEG_LENGTH, angle));
                    self.push_line(
                        &mut diagram,
                        &self.components.particles[*particle],
                        [i + 1, 0],
                        LEG_LENGTH,
                        theme,
                    );
                }
                if let Some(decoration) = theme.vertices.get(&vertex.name) {
                    diagram.decorations.push((DecorationPos::Node(0), *decoration));
                }
            }
        }
        diagram
    }

    fn push_line(
        &self,
        diagram: &mut drawing::Canvas,
        particle: &Particle,
        mut nodes: [usize; 2],
        length: f64,
        theme: &Theme,
    ) {
        if particle.is_anti {
            nodes.reverse();
        }
        let mut style = theme.propagators.get(&particle.name).copied().unwrap_or_default();
        let count = style.pattern_count.unwrap_or(theme.pattern_count);
        style.pattern_count = Some(((count as f64 * length / LINE_LENGTH).round() as usize).max(3));
        diagram.push_path(nodes, Segment::Line(diagram.nodes[nodes[1]]), style, particle.line);
    }
}

impl<Message> Program<Message> for Sample<'_> {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let theme = self.themes.active(theme);
        let mut background = Frame::new(renderer, bounds.size());
        background.fill(
            &Path::rounded_rectangle(Point::ORIGIN, bounds.size(), CORNER_RADIUS.into()),
            into_color(theme.background),
        );
        let mut frame = Frame::new(renderer, bounds.size());
        let layout = Transform {
            scale: 1.,
            offset: Vec2D {
                x: 0.5 * f64::from(bounds.width),
                y: 0.5 * f64::from(bounds.height),
            },
            cell: 1.,
        };
        draw_diagram(&self.diagram(theme), &layout, theme, &mut frame, 1.);
        vec![background.into_geometry(), frame.into_geometry()]
    }
}
