use drawing::Canvas;
use iced::{
    Event, Subscription, Widget,
    event::{self, Status},
    keyboard,
    mouse::{self, Button},
    touch,
    widget::row,
};

use crate::ui::{self, Icon};

const SPACING: f32 = 10.;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Message {
    Undo,
    Redo,
    Commit,
}

#[derive(Default)]
pub struct History {
    undo: Vec<Canvas>,
    redo: Vec<Canvas>,
    is_recording: bool,
}

impl History {
    pub fn update(&mut self, message: Message, diagram: &mut Canvas) {
        let (from, to) = match message {
            Message::Undo => (&mut self.undo, &mut self.redo),
            Message::Redo => (&mut self.redo, &mut self.undo),
            Message::Commit => {
                if self.is_recording && self.undo.last() == Some(diagram) {
                    self.undo.pop();
                }
                self.is_recording = false;
                return;
            }
        };
        if let Some(other) = from.pop() {
            to.push(std::mem::replace(diagram, other));
        }
        self.is_recording = false;
    }

    pub fn is_empty(&self) -> bool { self.undo.is_empty() && self.redo.is_empty() }

    pub fn is_edited(&self) -> bool { !self.undo.is_empty() }

    pub fn record(&mut self, before: Canvas) {
        if !self.is_recording {
            self.undo.push(before);
            self.is_recording = true;
        }
        self.redo.clear();
    }

    pub fn view(&self) -> impl Widget<Message> + use<> {
        let button = |icon, message, is_enabled: bool| {
            ui::panel_button(ui::icon(icon, is_enabled)).on_press_maybe(is_enabled.then_some(message))
        };
        row![
            button(Icon::Undo, Message::Undo, !self.undo.is_empty()),
            button(Icon::Redo, Message::Redo, !self.redo.is_empty()),
        ]
        .spacing(SPACING)
    }

    pub fn subscription() -> Subscription<Message> {
        event::listen_with(|event, status, _| match event {
            Event::Mouse(mouse::Event::ButtonReleased(Button::Left))
            | Event::Touch(touch::Event::FingerLifted { .. } | touch::Event::FingerLost { .. }) => {
                Some(Message::Commit)
            }
            Event::Keyboard(keyboard::Event::KeyPressed { key, physical_key, modifiers, .. })
                if status == Status::Ignored && modifiers.command() && key.to_latin(physical_key) == Some('z') =>
            {
                Some(if modifiers.shift() { Message::Redo } else { Message::Undo })
            }
            _ => None,
        })
    }
}
