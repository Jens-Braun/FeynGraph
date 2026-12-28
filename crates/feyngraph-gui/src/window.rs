use iced::{
    Center, Fill, Length, Point, Subscription, Task, Widget,
    mouse::Interaction,
    widget::{column, mouse_area, row, space, stack},
    window::{self, Direction},
};

use crate::ui::{self, Icon};

pub const HAS_CONTROLS: bool = cfg!(not(target_arch = "wasm32"));
pub const BAR_HEIGHT: f32 = 40.;
const BAR_PADDING: f32 = 10.;
const BUTTON_SPACING: f32 = 4.;
const EDGE_WIDTH: f32 = 5.;
const CORNER_LENGTH: f32 = 16.;
const DRAG_THRESHOLD: f32 = 4.;

#[derive(Debug, Clone)]
pub enum Message {
    Press,
    Move(Point),
    Leave,
    Release,
    Minimize,
    ToggleMaximize,
    Close,
    Resize(Direction),
    Changed,
    Maximized(bool),
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum Grab {
    #[default]
    None,
    Pressed,
    Started(Point),
}

#[derive(Default)]
pub struct Window {
    is_maximized: bool,
    grab: Grab,
}

impl Window {
    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            // Workaround: dragging the window immediately would swallow the release and the double click.
            Message::Press => self.grab = Grab::Pressed,
            Message::Move(position) => match self.grab {
                Grab::None => {}
                Grab::Pressed => self.grab = Grab::Started(position),
                Grab::Started(start) if start.distance(position) < DRAG_THRESHOLD => {}
                Grab::Started(_) => return self.drag(),
            },
            Message::Leave if self.grab != Grab::None => return self.drag(),
            Message::Leave => {}
            Message::Release => self.grab = Grab::None,
            Message::Minimize => return with_window(|id| window::minimize(id, true)),
            Message::ToggleMaximize => {
                self.grab = Grab::None;
                return with_window(window::toggle_maximize);
            }
            Message::Close => return with_window(window::close),
            Message::Resize(direction) => return with_window(move |id| window::drag_resize(id, direction)),
            Message::Changed => return with_window(window::is_maximized).map(Message::Maximized),
            Message::Maximized(is_maximized) => self.is_maximized = is_maximized,
        }
        Task::none()
    }

    pub fn subscription() -> Subscription<Message> {
        Subscription::batch([
            window::open_events().map(|_| Message::Changed),
            window::resize_events().map(|_| Message::Changed),
            window::close_requests().map(|_| Message::Close),
        ])
    }

    pub fn bar<'a, M: Clone + 'static>(
        &self,
        actions: impl Widget<M> + 'a,
        on_message: fn(Message) -> M,
    ) -> impl Widget<M> + 'a {
        let maximize = if self.is_maximized { Icon::Restore } else { Icon::Maximize };
        let controls = HAS_CONTROLS.then(|| {
            row![
                drag_handle().map(on_message),
                ui::icon_button(Icon::Minimize).on_press(on_message(Message::Minimize)),
                ui::icon_button(maximize).on_press(on_message(Message::ToggleMaximize)),
                ui::icon_button(Icon::Close).on_press(on_message(Message::Close)),
            ]
            .spacing(BUTTON_SPACING)
            .align_y(Center)
        });
        row![actions, controls]
            .spacing(BUTTON_SPACING)
            .align_y(Center)
            .height(BAR_HEIGHT)
            .padding([0., BAR_PADDING])
    }

    pub fn frame<'a, M: Clone + 'static>(
        &self,
        content: impl Widget<M> + 'a,
        on_message: fn(Message) -> M,
    ) -> iced::Element<'a, M> {
        let edges = (HAS_CONTROLS && !self.is_maximized).then(|| ui::window_outline(edges()).map(on_message));
        stack![content, edges].boxed()
    }

    fn drag(&mut self) -> Task<Message> {
        self.grab = Grab::None;
        with_window(window::drag)
    }
}

fn with_window<T: Send + 'static>(action: impl Fn(window::Id) -> Task<T> + Send + 'static) -> Task<T> {
    window::oldest().and_then(action)
}

// This is a function because `map` in `bar` cannot infer the message type of an inlined `mouse_area`.
fn drag_handle<'a>() -> impl Widget<Message> + 'a {
    mouse_area(space().width(Fill).height(Fill))
        .on_press(Message::Press)
        .on_move(Message::Move)
        .on_exit(Message::Leave)
        .on_release(Message::Release)
        .on_double_click(Message::ToggleMaximize)
}

// Workaround: the window has no system decorations, so its edges have to be made resizable by hand.
fn edges<'a>() -> impl Widget<Message> + 'a {
    let horizontal = |left, center, right| {
        row![
            edge(left, CORNER_LENGTH, EDGE_WIDTH),
            edge(center, Fill, EDGE_WIDTH),
            edge(right, CORNER_LENGTH, EDGE_WIDTH),
        ]
    };
    let vertical = |top, center, bottom| {
        column![
            edge(top, EDGE_WIDTH, CORNER_LENGTH),
            edge(center, EDGE_WIDTH, Fill),
            edge(bottom, EDGE_WIDTH, CORNER_LENGTH),
        ]
    };
    row![
        vertical(Direction::NorthWest, Direction::West, Direction::SouthWest),
        column![
            horizontal(Direction::NorthWest, Direction::North, Direction::NorthEast),
            space().width(Fill).height(Fill),
            horizontal(Direction::SouthWest, Direction::South, Direction::SouthEast),
        ],
        vertical(Direction::NorthEast, Direction::East, Direction::SouthEast),
    ]
}

fn edge<'a>(direction: Direction, width: impl Into<Length>, height: impl Into<Length>) -> impl Widget<Message> + 'a {
    let interaction = match direction {
        Direction::North | Direction::South => Interaction::ResizingVertically,
        Direction::East | Direction::West => Interaction::ResizingHorizontally,
        Direction::NorthEast | Direction::SouthWest => Interaction::ResizingDiagonallyUp,
        Direction::NorthWest | Direction::SouthEast => Interaction::ResizingDiagonallyDown,
    };
    mouse_area(space().width(width).height(height))
        .on_press(Message::Resize(direction))
        .interaction(interaction)
}
