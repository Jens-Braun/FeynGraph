use iced::{
    Color, Theme,
    border::rounded,
    widget::{
        self, Button, Space,
        button::{Status, Style},
    },
};

use super::{BORDER_RADIUS, overlay};

const SIZE: f32 = 28.;

pub fn swatch<'a, Message>(color: Option<Color>) -> Button<'a, Message, Space> {
    widget::button(widget::space())
        .width(SIZE)
        .height(SIZE)
        .style(move |theme, status| style(theme, status, color))
}

fn style(theme: &Theme, status: Status, color: Option<Color>) -> Style {
    let opacity = if matches!(status, Status::Active) { 0.25 } else { 0.6 };
    Style {
        border: rounded(BORDER_RADIUS).width(1.).color(overlay(theme, opacity)),
        ..Style::default()
    }
    .with_background(color.unwrap_or(theme.palette().background.base.text))
}
