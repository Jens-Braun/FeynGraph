use iced::{
    Center, Color, Fill, Theme,
    border::rounded,
    widget::{
        self, TextInput,
        text_input::{Status, Style, default},
    },
};

use super::{BORDER_RADIUS, TEXT_SIZE, outline, overlay};

const WIDTH: f32 = 64.;

pub fn text_input<'a, Message: Clone>(value: String) -> TextInput<'a, Message> {
    widget::text_input("", value)
        .width(WIDTH)
        .size(TEXT_SIZE)
        .align_x(Center)
        .style(style)
}

pub fn text_field<'a, Message: Clone>(value: String) -> TextInput<'a, Message> {
    widget::text_input("", value)
        .width(Fill)
        .size(TEXT_SIZE)
        .style(outlined)
}

pub fn list_field<'a, Message: Clone>(placeholder: &'a str, value: &'a str, is_valid: bool) -> TextInput<'a, Message> {
    widget::text_input(placeholder, value)
        .width(Fill)
        .size(TEXT_SIZE)
        .style(move |theme, status| {
            let style = outlined(theme, status);
            if is_valid {
                return style;
            }
            Style {
                border: style.border.color(theme.palette().danger.base.color),
                ..style
            }
        })
}

fn outlined(theme: &Theme, status: Status) -> Style {
    match status {
        Status::Active | Status::Disabled => style(theme, Status::Hovered),
        _ => style(theme, status),
    }
}

fn style(theme: &Theme, status: Status) -> Style {
    let (background, border_color) = match status {
        Status::Active | Status::Disabled => (Color::TRANSPARENT, Color::TRANSPARENT),
        Status::Hovered => (overlay(theme, 0.05), outline(theme)),
        Status::Focused { .. } => (overlay(theme, 0.05), theme.palette().primary.base.color),
    };
    Style {
        background: background.into(),
        border: rounded(BORDER_RADIUS).width(1.).color(border_color),
        ..default(theme, status)
    }
}
