use std::path::Path;

use drawing::Canvas;
use export::Export;
use iced::{Task, Widget, widget::column};
use theme::ThemeSettings;
use tracing::warn;

use crate::{files, theme::Themes, ui};

pub mod export;
pub mod theme;

const SPACING: f32 = 8.;

#[derive(Debug, Clone)]
pub enum Message {
    Toggle,
    Export(export::Message),
    Theme(theme::Message),
}

pub enum Action {
    None,
    Run(Task<Message>),
    Theme(theme::Action),
}

#[derive(Default)]
pub struct Menu {
    is_open: bool,
    pub theme: ThemeSettings,
    export: Export,
}

impl Menu {
    pub fn reset(&mut self) { self.export.reset(); }

    pub fn update(&mut self, message: Message, diagram: Option<&Canvas>, themes: &mut Themes) -> Action {
        match message {
            Message::Toggle => self.is_open = !self.is_open,
            Message::Export(message) => {
                if let Some(diagram) = diagram {
                    let task = self.export.update(message, diagram, &themes.light);
                    return Action::Run(task.map(Message::Export));
                }
            }
            Message::Theme(message) => return Action::Theme(self.theme.update(message, themes)),
        }
        Action::None
    }

    pub fn view<'a>(&'a self, themes: &'a Themes) -> iced::Element<'a, Message> {
        if !self.is_open {
            return ui::panel_button(ui::text("»")).on_press(Message::Toggle).boxed();
        }
        let export = column![
            ui::panel_header("Export", "«", Message::Toggle),
            self.export.view().map(Message::Export),
        ]
        .spacing(SPACING);
        let theme = column![ui::text("Theme"), self.theme.view(themes).map(Message::Theme)].spacing(SPACING);
        ui::grouped_panel(column![ui::group(export), ui::scrollable(ui::group(theme))].spacing(SPACING)).boxed()
    }
}

fn save_status(file: &Path, result: Result<(), String>) -> Option<String> {
    match result {
        Ok(()) => files::HAS_SAVE_DIALOG.then(|| format!("Saved to `{}`", file.display())),
        Err(error) => {
            let error = format!("Could not write `{}`: {error}", file.display());
            warn!("{error}");
            Some(error)
        }
    }
}
