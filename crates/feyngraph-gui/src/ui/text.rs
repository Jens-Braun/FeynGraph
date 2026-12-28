use iced::widget::{
    self, Text,
    text::{IntoFragment, Wrapping},
};

use super::TEXT_SIZE;

pub fn text<'a>(content: impl IntoFragment<'a>) -> Text<'a> { widget::text(content).size(TEXT_SIZE) }

pub fn wrapped_text<'a>(content: impl IntoFragment<'a>) -> Text<'a> { text(content).wrapping(Wrapping::WordOrGlyph) }
