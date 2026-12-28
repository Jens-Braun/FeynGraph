use iced::{
    Theme, Widget,
    border::rounded,
    widget::{self, container, popover::Position},
};

use super::{BORDER_RADIUS, outline};

const WIDTH: f32 = 292.;
const PADDING: f32 = 10.;
const GAP: f32 = 4.;

pub fn popover<'a, Message: Clone + 'a>(
    content: impl Widget<Message> + 'a,
    popup: Option<impl Widget<Message> + 'a>,
    on_close: Message,
) -> impl Widget<Message> + 'a {
    let popup = popup.map(|popup| container(popup).width(WIDTH).padding(PADDING).style(style));
    widget::popover(content, popup)
        .capture_scroll(true)
        .position(Position::Bottom)
        .gap(GAP)
        .on_close(on_close)
}

fn style(theme: &Theme) -> container::Style {
    container::Style::default()
        .background(theme.palette().background.weakest.color)
        .border(rounded(BORDER_RADIUS).width(1.).color(outline(theme)))
}
