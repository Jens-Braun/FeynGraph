use iced::{
    Center, Shrink, Task, Widget,
    widget::{column, grid, operation, row},
};

use crate::ui;

const SEARCH: &str = "particle-search";
const SEPARATORS: [char; 2] = [',', ' '];
const COLUMNS: usize = 3;
const SPACING: f32 = 8.;
const ITEM_SPACING: f32 = 4.;
const LIST_HEIGHT: f32 = 220.;

#[derive(Debug, Clone)]
pub enum Message {
    Toggle,
    Close,
    Search(String),
    Select(String),
}

#[derive(Default)]
struct Picker {
    query: Option<String>,
}

impl Picker {
    fn update(&mut self, message: Message) -> Option<String> {
        match message {
            Message::Toggle => self.query = self.query.is_none().then(String::new),
            Message::Close => self.query = None,
            Message::Search(query) => self.query = Some(query),
            Message::Select(name) => {
                self.query = Some(String::new());
                return Some(name);
            }
        }
        None
    }

    fn view<'a>(&'a self, particles: &'a [String]) -> impl Widget<Message> + use<'a> {
        let popup = self.query.as_ref().map(|query| {
            let matches = search(particles, query);
            let first = matches.first().filter(|_| !query.is_empty()).copied();
            let items = matches
                .iter()
                .map(|name| ui::list_item(name, Some(*name) == first, Message::Select((*name).clone())).boxed());
            let items = grid(items.collect::<Vec<_>>())
                .columns(COLUMNS)
                .height(Shrink)
                .spacing(ITEM_SPACING);
            let search = ui::text_field(query.clone())
                .id(SEARCH)
                .on_input(Message::Search)
                .on_submit_maybe(first.cloned().map(Message::Select));
            column![search, ui::scrollable(items).height(LIST_HEIGHT)].spacing(SPACING)
        });
        ui::popover(ui::text_button("Pick").on_press(Message::Toggle), popup, Message::Close)
    }
}

#[derive(Debug, Clone)]
pub enum FieldMessage {
    Input(String),
    Picker(Message),
}

#[derive(Default)]
pub struct ParticleField {
    text: String,
    picker: Picker,
}

impl ParticleField {
    pub fn names(&self, particles: &[String]) -> Option<Vec<String>> {
        self.text
            .split(SEPARATORS)
            .filter(|name| !name.is_empty())
            .map(|name| particles.iter().find(|particle| *particle == name).cloned())
            .collect()
    }

    pub fn update(&mut self, message: FieldMessage) -> Task<FieldMessage> {
        match message {
            FieldMessage::Input(text) => self.text = text,
            FieldMessage::Picker(message) => {
                let is_toggle = matches!(message, Message::Toggle);
                if let Some(name) = self.picker.update(message) {
                    if !self.text.is_empty() && !self.text.ends_with(SEPARATORS) {
                        self.text.push(' ');
                    }
                    self.text.push_str(&name);
                }
                if is_toggle {
                    return operation::focus(SEARCH);
                }
            }
        }
        Task::none()
    }

    pub fn view<'a>(
        &'a self,
        placeholder: &'a str,
        particles: &'a [String],
        is_valid: bool,
    ) -> impl Widget<FieldMessage> + use<'a> {
        row![
            ui::list_field(placeholder, &self.text, is_valid).on_input(FieldMessage::Input),
            self.picker.view(particles).map(FieldMessage::Picker),
        ]
        .spacing(SPACING)
        .align_y(Center)
    }
}

fn search<'a>(names: &'a [String], query: &str) -> Vec<&'a String> {
    let query = query.trim();
    let lowercase = query.to_lowercase();
    let mut matches: Vec<_> = names
        .iter()
        .filter(|name| name.to_lowercase().contains(&lowercase))
        .collect();
    if !query.is_empty() {
        matches.sort_by_key(|name| {
            (
                *name != query,
                name.to_lowercase() != lowercase,
                !name.starts_with(query),
                !name.to_lowercase().starts_with(&lowercase),
            )
        });
    }
    matches
}
