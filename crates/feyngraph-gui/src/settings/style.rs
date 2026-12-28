use drawing::{PathStyle, Theme};
use iced::{Widget, widget::column};
use model::LineStyle;

use super::{
    SPACING,
    color_picker::{self, ColorPicker},
    number, percent,
};

#[derive(Debug, Clone)]
pub enum Message {
    Color(color_picker::Message),
    Width(f64),
    Amplitude(f64),
    PatternCount(f64),
}

#[derive(Default)]
pub struct StyleSettings {
    color: ColorPicker,
}

impl StyleSettings {
    pub fn reset(&mut self) { self.color.reset(); }

    pub fn update(&mut self, message: Message, style: &mut PathStyle) {
        match message {
            Message::Color(message) => self.color.update(message, &mut style.color),
            Message::Width(width) => style.width = width,
            Message::Amplitude(amplitude) => style.amplitude = Some(amplitude),
            Message::PatternCount(count) => style.pattern_count = Some(count.round() as usize),
        }
    }

    pub fn view(
        &self,
        style: &PathStyle,
        line: LineStyle,
        is_loop: bool,
        theme: &Theme,
    ) -> impl Widget<Message> + use<> {
        let pattern = match line {
            LineStyle::Wavy | LineStyle::Swavy => Some(("Waves", theme.wavy_amplitude)),
            LineStyle::Curly | LineStyle::Scurly => Some(("Curls", theme.curly_amplitude)),
            _ => None,
        };
        let pattern = pattern.map(|(name, amplitude)| {
            let amplitude = style.amplitude.unwrap_or(amplitude);
            let count = style.pattern_count.unwrap_or(theme.pattern_count);
            let multiplier = if is_loop { theme.self_loop_multiplier } else { 1 };
            column![
                number(
                    "Amplitude",
                    0.01..=0.2,
                    0.0025,
                    amplitude,
                    percent(amplitude),
                    Message::Amplitude
                ),
                number(
                    name,
                    2.0..=30.,
                    1.,
                    count as f64,
                    (count * multiplier).saturating_sub(1).to_string(),
                    Message::PatternCount
                ),
            ]
            .spacing(SPACING)
        });
        let width = style.width;
        column![
            self.color.view("Color", style.color, true).map(Message::Color),
            number(
                "Width",
                0.002..=0.03,
                0.0005,
                width,
                format!("{:.2} %", 100. * width),
                Message::Width
            ),
            pattern,
        ]
        .spacing(SPACING)
    }
}
