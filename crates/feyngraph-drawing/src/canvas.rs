use model::LineStyle;

use crate::{
    Decoration,
    backend::Backend,
    components::{DecorationPos, Label, LabelPos, Path, Segment},
    consts::{LABEL_ANCHOR, MIN_NODE_DISTANCE},
    math::Vec2D,
    style::{Anchor, PathStyle, Theme},
};

#[derive(Debug)]
pub struct CanvasGrid<'a, B> {
    backend: B,
    cols: usize,
    rows: usize,
    theme: &'a Theme,
}

impl<'a, B: Backend> CanvasGrid<'a, B> {
    pub fn new(cols: usize, rows: usize, theme: &'a Theme) -> Self {
        Self {
            cols,
            rows,
            backend: B::init(
                B::BASE_SIZE_X * cols as f64 * (1. + 2. * theme.border_size),
                B::BASE_SIZE_Y * rows as f64 * (1. + theme.title_size + theme.border_size),
                theme,
            ),
            theme,
        }
    }

    pub fn finish(self) -> B::Output { self.backend.finish() }

    pub fn draw_title(&mut self, col: usize, row: usize, title: &str) {
        let theme = self.theme;
        let pos = Vec2D {
            x: ((1. + 2. * theme.border_size) * col as f64 + theme.border_size + 0.5) * B::BASE_SIZE_X,
            y: (row as f64 * (1. + theme.title_size + theme.border_size) + 0.7 * theme.title_size) * B::BASE_SIZE_Y,
        };
        let label = Label {
            pos: LabelPos::Absolute(pos),
            text: title.into(),
            rotate: 0.,
            anchor: Anchor::Center,
            math: false,
        };
        self.backend.draw_label(pos, &label);
    }

    pub fn draw(&mut self, col: usize, row: usize, canvas: &Canvas) {
        assert!(col < self.cols);
        assert!(row < self.rows);
        let theme = self.theme;
        let origin = Vec2D {
            x: ((1. + 2. * theme.border_size) * col as f64 + theme.border_size) * B::BASE_SIZE_X,
            y: (theme.title_size + row as f64 * (1. + theme.title_size + theme.border_size)) * B::BASE_SIZE_Y,
        };
        let size = Vec2D {
            x: B::BASE_SIZE_X,
            y: B::BASE_SIZE_Y,
        };
        let transform = canvas.fit(size, theme).translate(origin);
        canvas.draw(&mut self.backend, &transform, theme);
    }
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Canvas {
    pub nodes: Vec<Vec2D>,
    pub paths: Vec<Path>,
    pub labels: Vec<Label>,
    pub decorations: Vec<(DecorationPos, Decoration)>,
}

impl Canvas {
    pub fn push_path(
        &mut self,
        nodes: [usize; 2],
        segment: Segment,
        mut style: PathStyle,
        linetype: LineStyle,
    ) -> usize {
        let decoration = style.decoration.take();
        self.paths.push(Path {
            nodes,
            start: self.nodes[nodes[0]],
            segment,
            style,
            linetype,
        });
        let path = self.paths.len() - 1;
        if let Some(decoration) = decoration {
            self.decorations.push((DecorationPos::Path(path), decoration));
        }
        path
    }

    pub fn bounding_box(&self, theme: &Theme) -> (Vec2D, Vec2D) {
        let unit = (Vec2D { x: 0., y: 0. }, Vec2D { x: 1., y: 1. });
        let paths = self.paths.iter().map(Path::bounding_box).reduce(merge_boxes);
        let (min, max) = paths.unwrap_or(unit);
        let layout = Transform {
            scale: 1.,
            offset: Vec2D::default(),
            cell: (max - min).norm(),
        };
        self.labels
            .iter()
            .map(|l| l.bounding_box(self.label_position(l, &layout), layout.cell, theme))
            .chain(paths)
            .reduce(merge_boxes)
            .unwrap_or(unit)
    }

    pub fn fit(&self, size: Vec2D, theme: &Theme) -> Transform {
        let (min, max) = self.bounding_box(theme);
        let extent = max - min;
        let scale = (size.x / extent.x).min(size.y / extent.y);
        let scale = if scale.is_finite() { scale } else { 1. };
        Transform {
            scale,
            offset: 0.5 * size - 0.5 * scale * (min + max),
            cell: size.x.min(size.y),
        }
    }

    pub fn draw<B: Backend>(&self, backend: &mut B, transform: &Transform, theme: &Theme) {
        for path in &self.paths {
            let mut path = path.transformed(transform);
            path.style.color = theme.resolve_color(path.style.color);
            path.draw(backend, theme);
        }
        for (pos, decoration) in &self.decorations {
            let decoration = Decoration {
                color: theme.resolve_color(decoration.color),
                ..*decoration
            };
            match *pos {
                DecorationPos::Node(node) => {
                    backend.draw_decoration(transform.apply(self.nodes[node]), decoration);
                }
                DecorationPos::Path(path) => {
                    self.paths[path]
                        .transformed(transform)
                        .draw_decoration(backend, decoration);
                }
            }
        }
        for label in &self.labels {
            backend.draw_label(self.label_position(label, transform), label);
        }
    }

    pub fn render<B: Backend>(&self, theme: &Theme) -> B::Output {
        let size = Vec2D {
            x: B::BASE_SIZE_X,
            y: B::BASE_SIZE_Y,
        };
        let border = theme.border_size * size;
        let mut backend = B::init(size.x + 2. * border.x, size.y + 2. * border.y, theme);
        self.draw(&mut backend, &self.fit(size, theme).translate(border), theme);
        backend.finish()
    }

    pub fn move_node(&mut self, node: usize, mut pos: Vec2D) {
        let old = self.nodes[node];
        let neighbors: Vec<Vec2D> = self
            .paths
            .iter()
            .filter_map(|p| match p.nodes {
                [a, b] if a == b => None,
                [a, b] if a == node => Some(self.nodes[b]),
                [a, b] if b == node => Some(self.nodes[a]),
                _ => None,
            })
            .collect();
        for x in &neighbors {
            if (pos - *x).norm() < MIN_NODE_DISTANCE {
                let direction = if pos == *x { old - *x } else { pos - *x };
                if direction.norm() == 0. {
                    return;
                }
                pos = *x + MIN_NODE_DISTANCE * direction.normalize();
            }
        }
        if neighbors.iter().any(|x| (pos - *x).norm() < 0.99 * MIN_NODE_DISTANCE) {
            return;
        }
        self.nodes[node] = pos;
        for path in self.paths.iter_mut().filter(|p| p.nodes.contains(&node)) {
            if path.nodes[0] == path.nodes[1] {
                path.shift(pos - old);
            } else {
                path.set_endpoints(self.nodes[path.nodes[0]], self.nodes[path.nodes[1]]);
            }
        }
    }

    pub fn label_position(&self, label: &Label, transform: &Transform) -> Vec2D {
        match label.pos {
            LabelPos::Node { node, offset } => transform.apply(self.nodes[node]) + transform.cell * offset,
            LabelPos::Path { path, offset } => {
                let path = &self.paths[path];
                let tangent = path.unit_tangent(LABEL_ANCHOR);
                transform.apply(path.eval(LABEL_ANCHOR))
                    + transform.cell * (offset.x * tangent + offset.y * tangent.perp())
            }
            LabelPos::Absolute(pos) => transform.apply(pos),
        }
    }

    pub fn move_label(&mut self, label: usize, pos: Vec2D, transform: &Transform) {
        self.labels[label].pos = match self.labels[label].pos {
            LabelPos::Node { node, .. } => self.node_label_pos(node, pos, transform),
            LabelPos::Path { path, .. } => self.path_label_pos(path, pos, transform),
            LabelPos::Absolute(_) => LabelPos::Absolute(transform.invert(pos)),
        };
    }

    pub fn attach_label_to_node(&mut self, label: usize, node: usize, transform: &Transform) {
        let pos = self.label_position(&self.labels[label], transform);
        self.labels[label].pos = self.node_label_pos(node, pos, transform);
    }

    pub fn attach_label_to_path(&mut self, label: usize, path: usize, transform: &Transform) {
        let pos = self.label_position(&self.labels[label], transform);
        self.labels[label].pos = self.path_label_pos(path, pos, transform);
    }

    pub fn detach_label(&mut self, label: usize, transform: &Transform) {
        let pos = self.label_position(&self.labels[label], transform);
        self.labels[label].pos = LabelPos::Absolute(transform.invert(pos));
    }

    fn node_label_pos(&self, node: usize, pos: Vec2D, transform: &Transform) -> LabelPos {
        LabelPos::Node {
            node,
            offset: (pos - transform.apply(self.nodes[node])) / transform.cell,
        }
    }

    fn path_label_pos(&self, path: usize, pos: Vec2D, transform: &Transform) -> LabelPos {
        let p = &self.paths[path];
        let tangent = p.unit_tangent(LABEL_ANCHOR);
        let v = (pos - transform.apply(p.eval(LABEL_ANCHOR))) / transform.cell;
        LabelPos::Path {
            path,
            offset: Vec2D {
                x: v * tangent,
                y: v * tangent.perp(),
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    pub scale: f64,
    pub offset: Vec2D,
    pub cell: f64,
}

impl Transform {
    pub fn apply(&self, v: Vec2D) -> Vec2D { self.scale * v + self.offset }

    pub fn invert(&self, v: Vec2D) -> Vec2D { (v - self.offset) / self.scale }

    pub fn translate(self, v: Vec2D) -> Self {
        Self {
            offset: self.offset + v,
            ..self
        }
    }
}

fn merge_boxes(a: (Vec2D, Vec2D), b: (Vec2D, Vec2D)) -> (Vec2D, Vec2D) {
    (
        Vec2D {
            x: a.0.x.min(b.0.x),
            y: a.0.y.min(b.0.y),
        },
        Vec2D {
            x: a.1.x.max(b.1.x),
            y: a.1.y.max(b.1.y),
        },
    )
}
