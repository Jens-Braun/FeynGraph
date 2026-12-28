use iced::{
    Theme,
    border::rounded,
    widget::{
        self, Checkbox,
        checkbox::{Status, Style, primary},
    },
};

use super::{TEXT_SIZE, overlay};

const BORDER_RADIUS: f32 = 5.;

pub fn checkbox<'a, Message>(label: &'a str, is_checked: bool) -> Checkbox<'a, Message> {
    widget::checkbox(is_checked)
        .label(label)
        .text_size(TEXT_SIZE)
        .style(style)
}

fn style(theme: &Theme, status: Status) -> Style {
    let style = primary(theme, status);
    let text_color = theme.palette().background.base.text;
    let (background, border_color, text_color) = match status {
        Status::Active { is_checked: true } | Status::Hovered { is_checked: true } => {
            (style.background, style.border.color, text_color)
        }
        Status::Active { .. } => (overlay(theme, 0.05).into(), overlay(theme, 0.25), text_color),
        Status::Hovered { .. } => (overlay(theme, 0.1).into(), overlay(theme, 0.4), text_color),
        Status::Disabled { is_checked } => (
            overlay(theme, if is_checked { 0.2 } else { 0.03 }).into(),
            overlay(theme, 0.1),
            text_color.scale_alpha(0.4),
        ),
    };
    Style {
        background,
        border: rounded(BORDER_RADIUS).width(1.).color(border_color),
        text_color: Some(text_color),
        ..style
    }
}
