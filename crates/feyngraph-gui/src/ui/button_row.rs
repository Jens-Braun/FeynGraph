use iced::{
    Fill,
    widget::{self, Container, Row},
};

const SPACING: f32 = 12.;
const PADDING: [f32; 2] = [4., 0.];

pub fn button_row<'a, W>(buttons: Row<W>) -> Container<'a, Row<W>> {
    widget::container(buttons.spacing(SPACING))
        .center_x(Fill)
        .padding(PADDING)
}
