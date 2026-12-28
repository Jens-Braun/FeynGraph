use iced::{
    Center, Fill, Task, Widget,
    widget::{column, row},
};

use super::{
    SPACING,
    picker::{FieldMessage, ParticleField},
};
use crate::{settings::field, ui};

const MAX_LOOPS: usize = 9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Incoming,
    Outgoing,
}

#[derive(Debug, Clone)]
pub enum Message {
    Particles(Side, FieldMessage),
    Loops(usize),
}

#[derive(Default)]
pub struct Process {
    pub incoming: ParticleField,
    pub outgoing: ParticleField,
    pub loops: usize,
}

impl Process {
    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Particles(side, message) => {
                let field = match side {
                    Side::Incoming => &mut self.incoming,
                    Side::Outgoing => &mut self.outgoing,
                };
                return field
                    .update(message)
                    .map(move |message| Message::Particles(side, message));
            }
            Message::Loops(loops) => self.loops = loops,
        }
        Task::none()
    }

    pub fn view<'a>(&'a self, particles: &'a [String]) -> impl Widget<Message> + 'a {
        let side = |name, side, particle_field: &'a ParticleField| {
            let is_valid = particle_field.names(particles).is_some();
            let content = particle_field.view("", particles, is_valid);
            field(name, content.map(move |message| Message::Particles(side, message)))
        };
        let step = |label, loops: Option<usize>| ui::button(label).on_press_maybe(loops.map(Message::Loops));
        let loops = row![
            step("−", self.loops.checked_sub(1)),
            ui::text(self.loops).width(24.).align_x(Center),
            step("+", (self.loops < MAX_LOOPS).then_some(self.loops + 1)),
        ]
        .width(Fill)
        .align_y(Center);
        column![
            side("Incoming", Side::Incoming, &self.incoming),
            side("Outgoing", Side::Outgoing, &self.outgoing),
            field("Loops", loops),
        ]
        .spacing(SPACING)
    }
}
