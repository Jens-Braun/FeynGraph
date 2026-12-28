use iced::{
    Fill,
    border::rounded,
    widget::{self, Container, container::Style},
};

use super::{BORDER_RADIUS, outline};

pub const GROUP_PADDING: f32 = 8.;

pub fn group<'a, W>(content: W) -> Container<'a, W> {
    widget::container(content)
        .width(Fill)
        .padding(GROUP_PADDING)
        .style(|theme| Style::default().border(rounded(BORDER_RADIUS).width(1.).color(outline(theme))))
}
