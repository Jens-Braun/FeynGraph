use iced::{
    Center, Fill, Widget,
    widget::{self, row, text::IntoFragment},
};

use super::{Icon, button::style, icon, text};

const HEIGHT: f32 = 28.;

pub fn section_header<'a, Message: Clone + 'a>(
    title: impl IntoFragment<'a>,
    is_open: bool,
    on_toggle: Message,
) -> impl Widget<Message> + 'a {
    let symbol = icon(if is_open { Icon::Collapse } else { Icon::Expand }, true);
    let content = row![text(title).width(Fill), symbol].height(HEIGHT).align_y(Center);
    widget::button(content).padding(0).style(style).on_press(on_toggle)
}
