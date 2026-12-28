use iced::{
    Fill, Point, Rectangle, Renderer, Size, Theme, Widget,
    border::rounded,
    mouse::{self, Button, Cursor},
    touch::{self, Finger},
    widget::{
        canvas::{Action, Event, Frame, Geometry, Path, Program, Stroke},
        container, stack,
    },
};

use super::{BORDER_RADIUS, canvas, outline, overlay, text};

const PADDING: f32 = 8.;
const ITEM_PADDING: [f32; 2] = [5., 8.];
const MOUSE_CLICK_DISTANCE: f32 = 4.;
const TOUCH_CLICK_DISTANCE: f32 = 10.;

// Workaround: `iced` buttons capture touches, which prevents scrolling by dragging a tile.
struct Tile<Message> {
    is_outlined: bool,
    is_selected: bool,
    on_click: Message,
}

#[derive(Default)]
struct Press {
    finger: Option<Finger>,
    start: Option<Point>,
}

pub fn tile<'a, Message: Clone + 'a>(
    content: impl Widget<Message> + 'a,
    is_selected: bool,
    on_click: Message,
) -> impl Widget<Message> + 'a {
    let content = container(content).width(Fill).padding(PADDING).style(|theme: &Theme| {
        container::Style::default()
            .background(overlay(theme, 0.04))
            .border(rounded(BORDER_RADIUS))
    });
    let clicks = canvas(Tile {
        is_outlined: true,
        is_selected,
        on_click,
    });
    stack![content, clicks]
}

pub fn list_item<'a, Message: Clone + 'a>(
    label: &'a str,
    is_selected: bool,
    on_click: Message,
) -> impl Widget<Message> + 'a {
    let content = container(text(label)).width(Fill).padding(ITEM_PADDING);
    let clicks = canvas(Tile {
        is_outlined: false,
        is_selected,
        on_click,
    });
    stack![content, clicks]
}

impl<Message: Clone> Program<Message> for Tile<Message> {
    type State = Press;

    fn update(&self, state: &mut Press, event: &Event, bounds: Rectangle, cursor: Cursor) -> Option<Action<Message>> {
        let position = cursor.position_over(bounds);
        match *event {
            Event::Mouse(mouse::Event::ButtonPressed(Button::Left)) if state.finger.is_none() => {
                state.start = Some(position?);
            }
            Event::Touch(touch::Event::FingerPressed { id, position: start }) if state.start.is_none() => {
                position?;
                state.start = Some(start);
                state.finger = Some(id);
            }
            Event::Mouse(mouse::Event::ButtonReleased(Button::Left)) if state.finger.is_none() => {
                let start = state.start.take()?;
                let is_click = position?.distance(start) <= MOUSE_CLICK_DISTANCE;
                return is_click.then(|| Action::publish(self.on_click.clone()));
            }
            Event::Touch(touch::Event::FingerMoved { id, position: end }) if state.finger == Some(id) => {
                if state.start?.distance(end) > TOUCH_CLICK_DISTANCE {
                    *state = Press::default();
                }
            }
            Event::Touch(touch::Event::FingerLifted { id, position: end }) if state.finger == Some(id) => {
                let start = std::mem::take(state).start?;
                let is_click = position.is_some() && end.distance(start) <= TOUCH_CLICK_DISTANCE;
                return is_click.then(|| Action::publish(self.on_click.clone()));
            }
            Event::Touch(touch::Event::FingerLost { id, .. }) if state.finger == Some(id) => {
                *state = Press::default();
            }
            Event::Mouse(mouse::Event::CursorMoved { .. } | mouse::Event::CursorLeft) => {}
            _ => return None,
        }
        // Workaround: `iced` only redraws a canvas on its own if the mouse interaction changes.
        Some(Action::request_redraw())
    }

    fn draw(
        &self,
        state: &Press,
        renderer: &Renderer,
        theme: &Theme,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let size = bounds.size();
        let border = Path::rounded_rectangle(Point::new(0.5, 0.5), size - Size::new(1., 1.), BORDER_RADIUS.into());
        if cursor.is_over(bounds) {
            frame.fill(&border, overlay(theme, if state.start.is_some() { 0.12 } else { 0.06 }));
        }
        let color = if self.is_selected {
            theme.palette().primary.base.color
        } else {
            outline(theme)
        };
        if self.is_outlined || self.is_selected {
            frame.stroke(&border, Stroke::default().with_color(color).with_width(1.));
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(&self, _state: &Press, bounds: Rectangle, cursor: Cursor) -> mouse::Interaction {
        if cursor.is_over(bounds) {
            mouse::Interaction::Pointer
        } else {
            mouse::Interaction::default()
        }
    }
}
