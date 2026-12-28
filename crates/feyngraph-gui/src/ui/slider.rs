use std::ops::RangeInclusive;

use iced::{
    Theme,
    border::rounded,
    widget::{
        self, Slider,
        slider::{Handle, HandleShape, Rail, Status, Style, default},
    },
};

use super::overlay;

const WIDTH: f32 = 140.;
const HEIGHT: f32 = 28.;
const RAIL_WIDTH: f32 = 3.;

pub fn slider<'a, Message: Clone>(
    range: RangeInclusive<f64>,
    value: f64,
    on_change: impl Fn(f64) -> Message + 'a,
) -> Slider<'a, f64, Message> {
    widget::slider(range, value, on_change)
        .width(WIDTH)
        .height(HEIGHT)
        .style(style)
}

fn style(theme: &Theme, status: Status) -> Style {
    let style = default(theme, status);
    let radius = if status == Status::Active { 5. } else { 6. };
    Style {
        rail: Rail {
            backgrounds: (style.rail.backgrounds.0, overlay(theme, 0.15).into()),
            width: RAIL_WIDTH,
            border: rounded(0.5 * RAIL_WIDTH),
        },
        handle: Handle {
            shape: HandleShape::Circle { radius },
            ..style.handle
        },
    }
}
