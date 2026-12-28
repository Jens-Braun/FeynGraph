use std::borrow::Borrow;

use iced::{
    Fill, Theme,
    border::rounded,
    overlay::menu,
    widget::{
        self, PickList,
        pick_list::{Status, Style, default},
    },
};

use super::{BORDER_RADIUS, TEXT_SIZE, outline, overlay};

const PADDING: [f32; 2] = [5., 10.];

pub fn pick_list<'a, T, L, Message>(
    selected: T,
    options: L,
    to_string: impl Fn(&T) -> String + 'a,
) -> PickList<'a, T, L, T, Message>
where
    T: PartialEq + Clone + 'a,
    L: Borrow<[T]> + 'a,
    Message: Clone,
{
    widget::pick_list(Some(selected), options, to_string)
        .width(Fill)
        .padding(PADDING)
        .text_size(TEXT_SIZE)
        .style(style)
        .menu_style(menu_style)
}

fn style(theme: &Theme, status: Status) -> Style {
    let text_color = theme.palette().background.base.text;
    let opacity = if matches!(status, Status::Active) { 0.05 } else { 0.1 };
    Style {
        text_color,
        handle_color: text_color.scale_alpha(0.6),
        background: overlay(theme, opacity).into(),
        border: rounded(BORDER_RADIUS).width(1.).color(outline(theme)),
        ..default(theme, status)
    }
}

fn menu_style(theme: &Theme) -> menu::Style {
    let palette = theme.palette();
    menu::Style {
        background: palette.background.weakest.color.into(),
        border: rounded(BORDER_RADIUS).width(1.).color(outline(theme)),
        text_color: palette.background.base.text,
        selected_text_color: palette.primary.base.text,
        selected_background: palette.primary.base.color.into(),
        ..menu::default(theme)
    }
}
