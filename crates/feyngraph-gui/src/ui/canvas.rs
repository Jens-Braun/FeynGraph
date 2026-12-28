use iced::{
    Color, Fill, Theme,
    widget::{self, canvas::Program},
};

pub fn canvas<P: Program<Message>, Message>(program: P) -> widget::Canvas<P, Message> {
    widget::canvas(program).width(Fill).height(Fill)
}

pub fn grid(theme: &Theme) -> Color { theme.palette().background.weak.color }

pub fn highlight(theme: &Theme, background: Color) -> Color { background.mix(theme.palette().primary.base.color, 0.3) }

pub fn control_line(theme: &Theme) -> Color { theme.palette().primary.base.color }
