use std::ops::RangeBounds;

use either::Either;
use feyngraph_core::{
    diagram::{DiagramContainer, view::DiagramView},
    topology::{Topology, TopologyContainer},
};
use itertools::Itertools;
use layout::{DiagramLayout, Layout, TopologyLayout};
use model::{LineStyle, ModelBase, ParticleBase, ParticleDraw, VertexBase};

mod backend;
mod canvas;
mod components;
mod consts;
mod layout;
mod math;
mod style;
#[cfg(feature = "svg-tex")]
pub mod tex;
mod util;

pub use backend::{Backend, svg::SVGBackend, tikz::TikzBackend, typst::TypstBackend};
pub use canvas::{Canvas, CanvasGrid, Transform};
pub use components::{DecorationPos, Label, LabelPos, LabelText, Path, Segment};
pub use math::Vec2D;
pub use style::{Anchor, Color, Decoration, DecorationKind, PathStyle, Stroke, Theme};

pub trait Draw {
    fn draw(&self, canvas: &mut Canvas, theme: &Theme);

    fn draw_with<B: Backend>(&self, theme: &Theme) -> B::Output {
        let mut canvas = Canvas::default();
        self.draw(&mut canvas, theme);
        canvas.render::<B>(theme)
    }

    /// Draw the object in the SVG format and write the result to the file `path`.
    fn draw_svg(&self, path: impl AsRef<std::path::Path>) -> Result<(), std::io::Error> {
        std::fs::write(path, self.draw_svg_string())
    }

    /// Draw the object in the SVG format and return the result as string.
    fn draw_svg_string(&self) -> String { self.draw_with::<SVGBackend>(&Theme::get_global()) }

    /// Draw the object in the TikZ format and write the result to the file `path`.
    fn draw_tikz(&self, path: impl AsRef<std::path::Path>) -> Result<(), std::io::Error> {
        std::fs::write(path, self.draw_tikz_string())
    }

    /// Draw the object in the TikZ format and return the result as string.
    fn draw_tikz_string(&self) -> String { self.draw_with::<TikzBackend>(&Theme::get_global()) }

    /// Draw the object in the Typst format and write the result to the file `path`.
    fn draw_typst(&self, path: impl AsRef<std::path::Path>) -> Result<(), std::io::Error> {
        std::fs::write(path, self.draw_typst_string())
    }

    /// Draw the object in the Typst format and return the result as string.
    fn draw_typst_string(&self) -> String { self.draw_with::<TypstBackend>(&Theme::get_global()) }
}

pub trait DrawGrid {
    fn draw<B: Backend>(&self, indices: &[usize], n_cols: Option<usize>) -> B::Output;
    fn draw_range<B: Backend>(&self, range: impl RangeBounds<usize>, n_cols: Option<usize>) -> B::Output;

    /// Draw the objects with indices `indices` in the SVG format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` topologies per row, otherwise four.
    /// The result is returned as a single string.
    fn draw_svg_string(&self, indices: &[usize], n_cols: Option<usize>) -> String {
        self.draw::<SVGBackend>(indices, n_cols)
    }

    /// Draw the objects with indices `indices` in the SVG format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` topologies per row, otherwise four.
    /// The result is written to the file `path`.
    fn draw_svg(&self, path: impl AsRef<std::path::Path>) -> Result<(), std::io::Error> {
        std::fs::write(path, self.draw_svg_range_string(.., None))?;
        Ok(())
    }

    /// Draw the objects with indices `indices` in the Typst format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    /// The result is returned as a single string.
    fn draw_typst_string(&self, indices: &[usize], n_cols: Option<usize>) -> String {
        self.draw::<TypstBackend>(indices, n_cols)
    }

    /// Draw the objects with indices `indices` in the Typst format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    /// The result is written to the file `path`.
    fn draw_typst(&self, path: impl AsRef<std::path::Path>) -> Result<(), std::io::Error> {
        std::fs::write(path, self.draw_typst_range_string(.., None))?;
        Ok(())
    }

    /// Draw the objects with indices `indices` in the TikZ format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    /// The result is returned as a single string.
    fn draw_tikz_string(&self, indices: &[usize], n_cols: Option<usize>) -> String {
        self.draw::<TikzBackend>(indices, n_cols)
    }

    /// Draw the objects with indices `indices` in the TikZ format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    /// The result is written to the file `path`.
    fn draw_tikz(&self, path: impl AsRef<std::path::Path>) -> Result<(), std::io::Error> {
        std::fs::write(path, self.draw_tikz_range_string(.., None))?;
        Ok(())
    }

    /// Draw the objects with indices in `range` in the given format on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    fn draw_svg_range_string(&self, range: impl RangeBounds<usize>, n_cols: Option<usize>) -> String {
        self.draw_range::<SVGBackend>(range, n_cols)
    }

    /// Draw the objects with indices in `range` in the given format on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    fn draw_typst_range_string(&self, range: impl RangeBounds<usize>, n_cols: Option<usize>) -> String {
        self.draw_range::<TypstBackend>(range, n_cols)
    }

    /// Draw the objects with indices in `range` in the given format on a single canvas. If specified, the
    /// grid will have `n_cols` objects per row, otherwise four.
    fn draw_tikz_range_string(&self, range: impl RangeBounds<usize>, n_cols: Option<usize>) -> String {
        self.draw_range::<TikzBackend>(range, n_cols)
    }
}

impl Draw for Topology {
    fn draw(&self, canvas: &mut Canvas, theme: &Theme) {
        let layout = TopologyLayout::from(self).layout();
        let first = canvas.nodes.len();
        canvas.nodes.extend_from_slice(&layout);
        for i in 0..self.n_external() {
            let anchor = if i < self.n_external() / 2 { Anchor::Right } else { Anchor::Left };
            canvas
                .labels
                .push(Label::external(i.to_string().as_str().into(), first + i, anchor, theme));
        }
        let (v_min, v_max) = layout.bounding_box();
        let loop_size = theme.self_loop_size * (v_max - v_min).norm();
        for (nodes, chunk) in &self.edges_iter().chunk_by(|e| e.connected_nodes) {
            let segments = if nodes[0] == nodes[1] {
                let neighbors = self
                    .get_node(nodes[0])
                    .adjacent_nodes
                    .iter()
                    .filter(|n| **n != nodes[0])
                    .map(|n| layout[*n])
                    .collect_vec();
                util::self_paths(layout[nodes[0]], &neighbors, loop_size, chunk.count())
            } else {
                util::multi_path(layout[nodes[0]], layout[nodes[1]], chunk.count())
            };
            for segment in segments {
                canvas.push_path(nodes.map(|n| first + n), segment, PathStyle::default(), LineStyle::None);
            }
        }
    }
}

impl DrawGrid for TopologyContainer {
    /// Draw the topologies with indices `topologies` in SVG format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` topologies per row, otherwise four.
    fn draw<B: Backend>(&self, topologies: &[usize], n_cols: Option<usize>) -> B::Output {
        let theme = Theme::get_global();
        let n_cols = n_cols.unwrap_or(if (1..4).contains(&topologies.len()) { topologies.len() } else { 4 });
        let mut grid = CanvasGrid::<B>::new(n_cols, topologies.len().div_ceil(n_cols), &theme);
        for (i, index) in topologies.iter().enumerate() {
            let (col, row) = (i % n_cols, i / n_cols);
            let mut canvas = Canvas::default();
            self[*index].draw(&mut canvas, &theme);
            grid.draw_title(col, row, &format!("T{index}"));
            grid.draw(col, row, &canvas);
        }
        grid.finish()
    }

    /// Draw the topologies with indices in `range` in SVG format on a single canvas. If specified, the
    /// grid will have `n_cols` topologies per row, otherwise four.
    fn draw_range<B: Backend>(&self, range: impl RangeBounds<usize>, n_cols: Option<usize>) -> B::Output {
        self.draw::<B>(&util::range_indices(range, self.len()), n_cols)
    }
}

impl<M: ModelBase> Draw for DiagramView<'_, M>
where
    M::Particle: ParticleDraw,
{
    fn draw(&self, canvas: &mut Canvas, theme: &Theme) {
        let layout = DiagramLayout::from(self).layout();
        let first = canvas.nodes.len();
        canvas.nodes.extend_from_slice(&layout);
        let n_ext = self.n_ext();
        let leg_label = |particle: &M::Particle, id: usize, anchor: Anchor| {
            let text = LabelText {
                name: format!("{}({id})", particle.name()),
                display_name: format!("{}({id})", particle.display_name()),
            };
            Label::external(text, first + id, anchor, theme)
        };
        let push_line = |canvas: &mut Canvas, particle: &M::Particle, mut nodes: [usize; 2], invert: bool| {
            if invert {
                nodes.reverse();
            }
            canvas.push_path(
                nodes.map(|n| first + n),
                Segment::Line(layout[nodes[1]]),
                theme.get_particle_or_default(particle.name()),
                particle.linestyle(),
            );
        };
        if self.diagram().vertices.is_empty() {
            let leg = self.incoming().next().unwrap();
            let particle = leg.particle();
            canvas.labels.push(leg_label(particle, 0, Anchor::Right));
            canvas.labels.push(leg_label(particle, 1, Anchor::Left));
            push_line(canvas, particle, [0, 1], particle.is_anti());
        } else {
            for leg in self.incoming() {
                let particle = leg.particle();
                canvas.labels.push(leg_label(particle, leg.id(), Anchor::Right));
                push_line(canvas, particle, [leg.id(), leg.leg().vertex + n_ext], particle.is_anti());
            }
            for leg in self.outgoing() {
                let particle = leg.particle();
                canvas.labels.push(leg_label(particle, leg.id(), Anchor::Left));
                push_line(canvas, particle, [leg.id(), leg.leg().vertex + n_ext], !particle.is_anti());
            }
        }
        let (v_min, v_max) = layout.bounding_box();
        let loop_size = theme.self_loop_size * (v_max - v_min).norm();
        for (vertices, chunk) in &self.propagators().chunk_by(|p| p.propagator().vertices) {
            let particles = chunk.collect_vec();
            let nodes = vertices.map(|v| v + n_ext);
            let start = layout[nodes[0]];
            let segments = if vertices[0] == vertices[1] {
                let neighbors = self
                    .vertex(vertices[0])
                    .propagators()
                    .filter_map(|p| match p {
                        Either::Left(l) => Some(layout[l.id()]),
                        Either::Right(p) => match p.propagator().vertices {
                            [a, b] if a == b => None,
                            [a, b] if a == vertices[0] => Some(layout[b + n_ext]),
                            [a, _] => Some(layout[a + n_ext]),
                        },
                    })
                    .collect_vec();
                util::self_paths(start, &neighbors, loop_size, particles.len())
            } else {
                util::multi_path(start, layout[nodes[1]], particles.len())
            };
            for (mut segment, propagator) in segments.into_iter().zip(particles) {
                let particle = propagator.particle();
                let mut nodes = nodes.map(|n| first + n);
                if particle.is_anti() {
                    segment.invert(start);
                    nodes.reverse();
                }
                let path = canvas.push_path(
                    nodes,
                    segment,
                    theme.get_particle_or_default(particle.name()),
                    particle.linestyle(),
                );
                if theme.label_propagators {
                    canvas.labels.push(Label::propagator(particle, path, theme));
                }
            }
        }
        for v in self.vertices() {
            if let Some(d) = theme.get_vertex(v.interaction().name()) {
                canvas
                    .decorations
                    .push((DecorationPos::Node(first + v.id() + n_ext), *d));
            }
        }
    }
}

impl<M: ModelBase> DrawGrid for DiagramContainer<M>
where
    M::Particle: ParticleDraw,
{
    /// Draw the diagrams with indices `diagrams` in the given format in a grid on a single canvas. If specified, the
    /// grid will have `n_cols` diagrams per row, otherwise four.
    fn draw<B: Backend>(&self, diagrams: &[usize], n_cols: Option<usize>) -> B::Output {
        let theme = Theme::get_global();
        let n_cols = n_cols.unwrap_or(if (1..4).contains(&diagrams.len()) { diagrams.len() } else { 4 });
        let mut grid = CanvasGrid::<B>::new(n_cols, diagrams.len().div_ceil(n_cols), &theme);
        for (i, index) in diagrams.iter().enumerate() {
            let (col, row) = (i % n_cols, i / n_cols);
            let mut canvas = Canvas::default();
            self.view(*index).draw(&mut canvas, &theme);
            grid.draw_title(col, row, &format!("D{index}"));
            grid.draw(col, row, &canvas);
        }
        grid.finish()
    }

    /// Draw the diagrams with indices in `range` in the given format on a single canvas. If specified, the
    /// grid will have `n_cols` diagrams per row, otherwise four.
    fn draw_range<B: Backend>(&self, range: impl RangeBounds<usize>, n_cols: Option<usize>) -> B::Output {
        self.draw::<B>(&util::range_indices(range, self.len()), n_cols)
    }
}
