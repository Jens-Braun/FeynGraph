use iced::{
    Color, Fill,
    widget::{self, Container, Opaque, container::Style},
};

use super::panel::{OVERLAY_OPACITY, style};

const WIDTH: f32 = 320.;
const PADDING: f32 = 20.;
const DIM_OPACITY: f32 = 0.3;

pub fn dialog<'a, W>(content: W) -> Opaque<Container<'a, Container<'a, W>>> {
    let panel = widget::container(content)
        .width(WIDTH)
        .padding(PADDING)
        .style(|theme| style(theme, OVERLAY_OPACITY));
    widget::opaque(
        widget::container(panel)
            .center(Fill)
            .style(|_| Style::default().background(Color::BLACK.scale_alpha(DIM_OPACITY))),
    )
}
