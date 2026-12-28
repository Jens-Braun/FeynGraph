use iced::{
    Theme,
    border::rounded,
    widget::{self, Container, container::Style},
};

use super::BORDER_RADIUS;

const PADDING: [f32; 2] = [2., 10.];
const OPACITY: f32 = 0.15;

pub fn badge<'a, W>(content: W) -> Container<'a, W> {
    widget::container(content).padding(PADDING).style(|theme: &Theme| {
        Style::default()
            .background(theme.palette().primary.base.color.scale_alpha(OPACITY))
            .border(rounded(BORDER_RADIUS))
    })
}
