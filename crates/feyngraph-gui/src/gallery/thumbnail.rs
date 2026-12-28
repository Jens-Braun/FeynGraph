use iced::{
    Point, Rectangle, Renderer, Theme, Vector,
    mouse::Cursor,
    widget::canvas::{Frame, Geometry, Path, Program},
};

use crate::{
    canvas::backend::{PAGE, draw_diagram, into_color},
    theme::{Caches, Themes},
};

const CORNER_RADIUS: f32 = 6.;

pub struct Thumbnail {
    pub diagram: drawing::Canvas,
    caches: Caches,
}

impl Thumbnail {
    pub fn new(diagram: drawing::Canvas) -> Self {
        Self {
            diagram,
            caches: Caches::default(),
        }
    }

    pub fn redraw(&self) { self.caches.clear(); }
}

pub struct View<'a> {
    pub thumbnail: Option<&'a Thumbnail>,
    pub themes: &'a Themes,
}

impl<Message> Program<Message> for View<'_> {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let drawing_theme = self.themes.active(theme);
        let mut background = Frame::new(renderer, bounds.size());
        background.fill(
            &Path::rounded_rectangle(Point::ORIGIN, bounds.size(), CORNER_RADIUS.into()),
            into_color(drawing_theme.background),
        );
        let mut geometry = vec![background.into_geometry()];
        if let Some(thumbnail) = self.thumbnail {
            geometry.push(thumbnail.caches.active(theme).draw(renderer, bounds.size(), |frame| {
                let page = PAGE.x as f32;
                let border = 1. + 2. * drawing_theme.border_size as f32;
                let scale = bounds.width.min(bounds.height) / (border * page);
                let offset = |size: f32| 0.5 * (size - scale * page);
                frame.translate(Vector::new(offset(bounds.width), offset(bounds.height)));
                frame.scale(scale);
                let layout = thumbnail.diagram.fit(PAGE, drawing_theme);
                draw_diagram(&thumbnail.diagram, &layout, drawing_theme, frame, scale);
            }));
        }
        geometry
    }
}
