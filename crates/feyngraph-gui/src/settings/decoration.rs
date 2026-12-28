use std::f64::consts::PI;

use drawing::{Canvas, Color, Decoration, DecorationKind, DecorationPos, Theme};
use iced::{Widget, widget::column};

use super::{
    SPACING,
    color_picker::{self, ColorPicker},
    degrees, field, number, percent,
};
use crate::ui;

const KINDS: [Option<DecorationKind>; 5] = [
    None,
    Some(DecorationKind::Circle),
    Some(DecorationKind::Cross),
    Some(DecorationKind::Box),
    Some(DecorationKind::Triangle),
];
const ROTATION_STEP: f64 = PI / 36.;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Place {
    Node,
    Path,
}

#[derive(Debug, Clone)]
pub enum Message {
    Kind(Option<DecorationKind>),
    Size(f64),
    Position(f64),
    Rotate(f64),
    Color(color_picker::Message),
}

#[derive(Default)]
pub struct DecorationSettings {
    color: ColorPicker,
}

impl DecorationSettings {
    pub fn reset(&mut self) { self.color.reset(); }

    pub fn update(&mut self, message: Message, decoration: &mut Option<Decoration>, theme: &Theme) {
        match (message, decoration.as_mut()) {
            (Message::Kind(None), _) => *decoration = None,
            (Message::Kind(Some(kind)), None) => {
                *decoration = Some(Decoration {
                    pos: 0.5,
                    rotate: 0.,
                    color: Color::default(),
                    size: theme.decoration_size,
                    kind,
                });
            }
            (Message::Kind(Some(kind)), Some(decoration)) => decoration.kind = kind,
            (Message::Size(size), Some(decoration)) => decoration.size = size,
            (Message::Position(pos), Some(decoration)) => decoration.pos = pos,
            (Message::Rotate(rotate), Some(decoration)) => decoration.rotate = rotate,
            (Message::Color(message), Some(decoration)) => self.color.update(message, &mut decoration.color),
            (_, None) => {}
        }
    }

    pub fn update_at(&mut self, message: Message, pos: DecorationPos, diagram: &mut Canvas, theme: &Theme) {
        let mut decoration = decoration_at(diagram, pos);
        self.update(message, &mut decoration, theme);
        let decorations = &mut diagram.decorations;
        let index = decorations.iter().position(|(other, _)| *other == pos);
        match (index, decoration) {
            (Some(index), Some(decoration)) => decorations[index].1 = decoration,
            (Some(index), None) => {
                decorations.remove(index);
            }
            (None, Some(decoration)) => decorations.push((pos, decoration)),
            (None, None) => {}
        }
    }

    pub fn view(&self, decoration: Option<Decoration>, place: Place) -> impl Widget<Message> + use<> {
        let kind = decoration.map(|decoration| decoration.kind);
        let settings = decoration.map(|decoration| {
            let path_settings = (place == Place::Path).then(|| {
                column![
                    number(
                        "Position",
                        0.0..=1.,
                        0.01,
                        decoration.pos,
                        percent(decoration.pos),
                        Message::Position
                    ),
                    number(
                        "Rotation",
                        -PI..=PI,
                        ROTATION_STEP,
                        decoration.rotate,
                        degrees(decoration.rotate),
                        Message::Rotate
                    ),
                ]
                .spacing(SPACING)
            });
            column![
                number(
                    "Size",
                    0.005..=0.15,
                    0.0025,
                    decoration.size,
                    percent(decoration.size),
                    Message::Size
                ),
                path_settings,
                self.color.view("Color", decoration.color, true).map(Message::Color),
            ]
            .spacing(SPACING)
        });
        let kind_name =
            |kind: &Option<DecorationKind>| kind.map_or_else(|| "None".to_owned(), |kind| format!("{kind:?}"));
        column![
            field("Decoration", ui::pick_list(kind, KINDS, kind_name).on_select(Message::Kind)),
            settings,
        ]
        .spacing(SPACING)
    }
}

pub fn decoration_at(diagram: &Canvas, pos: DecorationPos) -> Option<Decoration> {
    let (_, decoration) = diagram.decorations.iter().find(|(other, _)| *other == pos)?;
    Some(*decoration)
}
