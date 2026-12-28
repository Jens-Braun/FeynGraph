use iced::{
    Theme,
    border::rounded,
    widget::{
        self, Scrollable,
        scrollable::{Direction, Rail, Scrollbar, Scroller, Status, Style, default},
    },
};

use super::overlay;

const BAR_WIDTH: f32 = 4.;
const BAR_SPACING: f32 = 8.;

pub fn scrollable<'a, W, Message>(content: W) -> Scrollable<'a, Message, W> {
    let scrollbar = Scrollbar::new()
        .width(BAR_WIDTH)
        .scroller_width(BAR_WIDTH)
        .spacing(BAR_SPACING);
    widget::scrollable(content)
        .direction(Direction::Vertical(scrollbar))
        .style(style)
}

fn style(theme: &Theme, status: Status) -> Style {
    let opacity = if matches!(status, Status::Active { .. }) { 0.2 } else { 0.4 };
    let border = rounded(0.5 * BAR_WIDTH);
    Style {
        vertical_rail: Rail {
            background: None,
            border,
            scroller: Scroller {
                background: overlay(theme, opacity).into(),
                border,
            },
        },
        ..default(theme, status)
    }
}
