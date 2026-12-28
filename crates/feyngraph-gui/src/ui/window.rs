use iced::{
    Border, Fill,
    widget::{self, Container, container::Style},
};

use super::overlay;

pub fn window_outline<'a, W>(content: W) -> Container<'a, W> {
    widget::container(content)
        .width(Fill)
        .height(Fill)
        .style(|theme| Style::default().border(Border::default().width(1.).color(overlay(theme, 0.25))))
}
