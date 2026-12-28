use std::f64::consts::PI;

use drawing::{Anchor, Label, LabelPos, tex::Formula};
use iced::{
    Widget,
    widget::{column, row},
};

use super::{SPACING, degrees, field, number};
use crate::{canvas, ui};

const ANCHORS: [Anchor; 3] = [Anchor::Left, Anchor::Center, Anchor::Right];
const ROTATION_STEP: f64 = PI / 36.;

#[derive(Debug, Clone)]
pub enum Message {
    TeX(String),
    Rotate(f64),
    Align(Anchor),
    Attach,
    Detach,
}

pub fn update(message: Message, label: &mut Label) -> Option<canvas::Message> {
    match message {
        Message::TeX(tex) => label.text.display_name = tex,
        Message::Rotate(rotate) => label.rotate = rotate,
        Message::Align(anchor) => label.anchor = anchor,
        Message::Attach => return Some(canvas::Message::Attach),
        Message::Detach => return Some(canvas::Message::Detach),
    }
    None
}

pub fn view<'a>(label: &'a Label, is_attaching: bool) -> impl Widget<Message> + 'a {
    let is_valid = Formula::new(&label.text.display_name, label.math).is_some();
    let (attached_to, is_attached) = match label.pos {
        LabelPos::Node { node, .. } => (format!("Node {node}"), true),
        LabelPos::Path { path, .. } => (format!("Path {path}"), true),
        LabelPos::Absolute(_) => ("Nothing".to_owned(), false),
    };
    let attached_to = if is_attaching { "Click a node or path".to_owned() } else { attached_to };
    let detach = (is_attached && !is_attaching).then_some(Message::Detach);
    column![
        field(
            "TeX",
            ui::list_field("", &label.text.display_name, is_valid).on_input(Message::TeX)
        ),
        number(
            "Rotation",
            -PI..=PI,
            ROTATION_STEP,
            label.rotate,
            degrees(label.rotate),
            Message::Rotate
        ),
        field(
            "Alignment",
            ui::pick_list(label.anchor, ANCHORS, |anchor| format!("{anchor:?}")).on_select(Message::Align)
        ),
        field("Attached to", ui::text(attached_to)),
        ui::button_row(row![
            ui::text_button(if is_attaching { "Cancel" } else { "Attach" }).on_press(Message::Attach),
            ui::text_button("Detach").on_press_maybe(detach),
        ]),
    ]
    .spacing(SPACING)
}
