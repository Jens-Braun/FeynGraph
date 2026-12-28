use iced::{
    Point, Rectangle, Renderer, Size, Theme, Widget,
    mouse::Cursor,
    widget::{
        self,
        canvas::{Frame, Geometry, LineCap, LineJoin, Path, Program, Stroke},
    },
};

const SIZE: f32 = 16.;
const LINE_WIDTH: f32 = 1.5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Icon {
    Undo,
    Redo,
    Expand,
    Collapse,
    Minimize,
    Maximize,
    Restore,
    Close,
}

struct IconProgram {
    icon: Icon,
    is_enabled: bool,
}

pub fn icon<'a, Message: 'a>(icon: Icon, is_enabled: bool) -> impl Widget<Message> + 'a {
    widget::canvas(IconProgram { icon, is_enabled })
        .width(SIZE)
        .height(SIZE)
}

impl<Message> Program<Message> for IconProgram {
    type State = ();

    fn draw(
        &self,
        _state: &(),
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let point = |x: f32, y: f32| match self.icon {
            Icon::Redo => Point::new(SIZE - x, y),
            Icon::Collapse => Point::new(x, SIZE - y),
            _ => Point::new(x, y),
        };
        let path = Path::new(|builder| match self.icon {
            Icon::Undo | Icon::Redo => {
                builder.move_to(point(5.5, 2.5));
                builder.line_to(point(2.5, 5.5));
                builder.line_to(point(5.5, 8.5));
                builder.move_to(point(2.5, 5.5));
                builder.line_to(point(9.5, 5.5));
                builder.bezier_curve_to(point(11.7, 5.5), point(13.5, 7.3), point(13.5, 9.5));
                builder.bezier_curve_to(point(13.5, 11.7), point(11.7, 13.5), point(9.5, 13.5));
                builder.line_to(point(6., 13.5));
            }
            Icon::Expand | Icon::Collapse => {
                builder.move_to(point(4., 6.));
                builder.line_to(point(8., 10.));
                builder.line_to(point(12., 6.));
            }
            Icon::Minimize => {
                builder.move_to(point(4., 8.));
                builder.line_to(point(12., 8.));
            }
            Icon::Maximize => builder.rectangle(point(4., 4.), Size::new(8., 8.)),
            Icon::Restore => {
                builder.rectangle(point(3.5, 5.5), Size::new(7., 7.));
                builder.move_to(point(5.5, 3.5));
                builder.line_to(point(12.5, 3.5));
                builder.line_to(point(12.5, 10.5));
            }
            Icon::Close => {
                builder.move_to(point(4., 4.));
                builder.line_to(point(12., 12.));
                builder.move_to(point(12., 4.));
                builder.line_to(point(4., 12.));
            }
        });
        let opacity = if self.is_enabled { 1. } else { 0.3 };
        let mut frame = Frame::new(renderer, bounds.size());
        frame.stroke(
            &path,
            Stroke {
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Stroke::default()
                    .with_color(theme.palette().background.base.text.scale_alpha(opacity))
                    .with_width(LINE_WIDTH)
            },
        );
        vec![frame.into_geometry()]
    }
}
