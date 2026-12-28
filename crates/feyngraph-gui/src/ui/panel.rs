use iced::{
    Center, Color, Fill, Shadow, Theme, Vector, Widget,
    border::rounded,
    widget::{
        self, Button, Container, Opaque,
        button::{Status, Style as ButtonStyle},
        container::Style,
        row, space,
    },
};

use super::{GROUP_PADDING, button, outline, text};

const HEIGHT: f32 = 36.;
const PADDING: f32 = 10.;
const BORDER_RADIUS: f32 = 12.;
const OPACITY: f32 = 0.5;
const SETTINGS_WIDTH: f32 = 320.;
const SETTINGS_PADDING: f32 = 14.;
const GROUPED_PADDING: f32 = SETTINGS_PADDING - GROUP_PADDING;
const SETTINGS_OPACITY: f32 = 0.8;
pub const OVERLAY_OPACITY: f32 = 0.9;

pub fn panel<'a, W>(content: W) -> Opaque<Container<'a, W>> {
    widget::opaque(
        widget::container(content)
            .center_y(HEIGHT)
            .padding([0., PADDING])
            .style(|theme| style(theme, OPACITY)),
    )
}

pub fn panel_header<'a, Message: Clone + 'a>(
    title: &'a str,
    symbol: &'a str,
    on_close: Message,
) -> impl Widget<Message> + 'a {
    row![text(title), space().width(Fill), button(symbol).on_press(on_close)].align_y(Center)
}

pub fn settings_panel<'a, W>(content: W) -> Opaque<Container<'a, W>> {
    widget::opaque(
        widget::container(content)
            .width(SETTINGS_WIDTH)
            .padding(SETTINGS_PADDING)
            .style(|theme| style(theme, SETTINGS_OPACITY)),
    )
}

pub fn grouped_panel<'a, W>(content: W) -> Opaque<Container<'a, W>> {
    widget::opaque(
        widget::container(content)
            .width(SETTINGS_WIDTH)
            .padding(GROUPED_PADDING)
            .style(|theme| style(theme, SETTINGS_OPACITY)),
    )
}

pub fn side_panel<'a, W>(content: W) -> Opaque<Container<'a, W>> {
    widget::opaque(
        widget::container(content)
            .width(SETTINGS_WIDTH)
            .height(Fill)
            .padding(GROUPED_PADDING)
            .style(|theme| style(theme, SETTINGS_OPACITY)),
    )
}

pub fn overlay_panel<'a, W>(content: W) -> Opaque<Container<'a, W>> {
    widget::opaque(
        widget::container(content)
            .width(Fill)
            .height(Fill)
            .padding(SETTINGS_PADDING)
            .style(|theme| style(theme, OVERLAY_OPACITY)),
    )
}

pub fn panel_button<'a, W, Message>(content: W) -> Button<'a, Message, Container<'a, W>> {
    widget::button(widget::container(content).center(HEIGHT))
        .padding(0)
        .style(button_style)
}

fn button_style(theme: &Theme, status: Status) -> ButtonStyle {
    let panel = style(theme, OPACITY);
    let style = ButtonStyle {
        background: panel.background,
        text_color: theme.palette().background.base.text,
        border: panel.border,
        shadow: panel.shadow,
        ..ButtonStyle::default()
    };
    let tint = match status {
        Status::Active | Status::Disabled => return style,
        Status::Hovered => 0.1,
        Status::Pressed => 0.2,
    };
    style.with_background(fill(theme).mix(style.text_color, tint).scale_alpha(OPACITY))
}

pub fn style(theme: &Theme, opacity: f32) -> Style {
    let palette = theme.palette();
    let shadow_opacity = if palette.is_dark { 0.3 } else { 0.1 };
    Style::default()
        .background(fill(theme).scale_alpha(opacity))
        .border(rounded(BORDER_RADIUS).width(1.).color(outline(theme)))
        .shadow(Shadow {
            color: Color::BLACK.scale_alpha(shadow_opacity),
            offset: Vector::new(0., 4.),
            blur_radius: 12.,
        })
}

fn fill(theme: &Theme) -> Color {
    let palette = theme.palette();
    if palette.is_dark {
        palette.background.strong.color
    } else {
        palette.background.weakest.color
    }
}
