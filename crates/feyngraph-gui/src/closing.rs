use iced::{
    Center, Event, Subscription, Widget, event,
    keyboard::{self, Key, key::Named},
    widget::{column, row},
};

use crate::ui;

const SPACING: f32 = 8.;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Message {
    Discard,
    Cancel,
}

pub fn subscription() -> Subscription<Message> {
    event::listen_with(|event, _, _| match event {
        Event::Keyboard(keyboard::Event::KeyPressed {
            key: Key::Named(Named::Escape), ..
        }) => Some(Message::Cancel),
        _ => None,
    })
}

pub fn view<'a>(edited: usize) -> impl Widget<Message> + 'a {
    let diagrams = if edited == 1 { "diagram" } else { "diagrams" };
    let question = format!("Closing discards your edits of {edited} {diagrams}.");
    ui::dialog(
        column![
            ui::text(question),
            ui::button_row(row![
                ui::text_button("Discard and close").on_press(Message::Discard),
                ui::text_button("Cancel").on_press(Message::Cancel),
            ]),
        ]
        .spacing(SPACING)
        .align_x(Center),
    )
}
