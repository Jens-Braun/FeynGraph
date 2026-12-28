use iced::{
    Theme, Widget,
    border::rounded,
    widget::{
        self, Button, Container, Text,
        button::{Status, Style},
        text::IntoFragment,
    },
};

use super::{BORDER_RADIUS, Icon, TEXT_SIZE, icon, outline, overlay};

const SIZE: f32 = 24.;
const TEXT_BUTTON_HEIGHT: f32 = 28.;
const ICON_BUTTON_SIZE: f32 = 28.;
const PADDING: f32 = 10.;

pub fn button<'a, Message>(label: &'a str) -> Button<'a, Message, Text<'a>> {
    widget::button(widget::text(label).center())
        .width(SIZE)
        .height(SIZE)
        .padding(0)
        .style(style)
}

pub fn text_button<'a, Message>(label: impl IntoFragment<'a>) -> Button<'a, Message, Text<'a>> {
    widget::button(widget::text(label).size(TEXT_SIZE).center())
        .height(TEXT_BUTTON_HEIGHT)
        .padding([0., PADDING])
        .style(outlined)
}

pub fn icon_button<'a, Message: 'a>(symbol: Icon) -> Button<'a, Message, Container<'a, impl Widget<Message> + 'a>> {
    widget::button(widget::container(icon(symbol, true)).center(ICON_BUTTON_SIZE))
        .padding(0)
        .style(style)
}

fn outlined(theme: &Theme, status: Status) -> Style {
    Style {
        border: rounded(BORDER_RADIUS).width(1.).color(outline(theme)),
        ..style(theme, status)
    }
}

pub fn style(theme: &Theme, status: Status) -> Style {
    let background = theme.palette().background;
    let style = Style {
        text_color: background.base.text,
        border: rounded(BORDER_RADIUS),
        ..Style::default()
    };
    match status {
        Status::Active => style,
        Status::Hovered => style.with_background(overlay(theme, 0.08)),
        Status::Pressed => style.with_background(overlay(theme, 0.16)),
        Status::Disabled => Style {
            text_color: background.base.text.scale_alpha(0.4),
            ..style
        },
    }
}
