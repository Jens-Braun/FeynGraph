use std::path::PathBuf;

use drawing::{Canvas, SVGBackend, Theme, TikzBackend, TypstBackend};
use iced::{
    Center, Fill, Task, Widget,
    widget::{column, row},
};
use tracing::warn;

use super::save_status;
use crate::{clipboard, files, settings::field, ui};

const SPACING: f32 = 8.;
const TITLE: &str = "Export diagram";
const DEFAULT_NAME: &str = "diagram";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Format {
    #[default]
    SVG,
    TikZ,
    Typst,
}

impl Format {
    pub const ALL: [Self; 3] = [Self::SVG, Self::TikZ, Self::Typst];

    pub fn extension(self) -> &'static str {
        match self {
            Self::SVG => "svg",
            Self::TikZ => "tex",
            Self::Typst => "typ",
        }
    }

    pub fn render(self, diagram: &Canvas, theme: &Theme) -> String {
        match self {
            Self::SVG => diagram.render::<SVGBackend>(theme),
            Self::TikZ => diagram.render::<TikzBackend>(theme),
            Self::Typst => diagram.render::<TypstBackend>(theme),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Purpose {
    Select,
    Export,
}

#[derive(Debug, Clone)]
pub enum Message {
    Format(Format),
    Browse,
    Export,
    Copy,
    Selected(Option<PathBuf>, Purpose),
    Written(PathBuf, Result<(), String>),
    Copied(Result<(), String>),
}

#[derive(Default)]
pub struct Export {
    is_selecting: bool,
    format: Format,
    file: Option<PathBuf>,
    last_file: Option<PathBuf>,
    status: Option<String>,
}

impl Export {
    pub fn reset(&mut self) { self.status = None; }

    pub fn update(&mut self, message: Message, diagram: &Canvas, theme: &Theme) -> Task<Message> {
        match message {
            Message::Format(format) => {
                if format != self.format && !self.is_selecting {
                    self.format = format;
                    self.file = None;
                    self.status = None;
                }
            }
            Message::Browse => return self.select(Purpose::Select),
            Message::Export => match self.file.clone() {
                Some(file) => return self.write(file, diagram, theme),
                None => return self.select(Purpose::Export),
            },
            Message::Copy => return clipboard::copy(self.format.render(diagram, theme)).map(Message::Copied),
            Message::Selected(file, purpose) => {
                self.is_selecting = false;
                if let Some(file) = file {
                    self.last_file = Some(file.clone());
                    self.file = Some(file.clone());
                    self.status = None;
                    if purpose == Purpose::Export {
                        return self.write(file, diagram, theme);
                    }
                }
            }
            Message::Written(file, result) => self.status = save_status(&file, result),
            Message::Copied(result) => {
                self.status = Some(match result {
                    Ok(()) => "Copied to the clipboard".to_owned(),
                    Err(error) => {
                        let error = format!("Could not copy the diagram: {error}");
                        warn!("{error}");
                        error
                    }
                });
            }
        }
        Task::none()
    }

    pub fn view(&self) -> impl Widget<Message> + '_ {
        let file_name = self.file.as_ref().and_then(|file| file.file_name());
        let file_name = file_name.map_or_else(|| "None".into(), |name| name.to_string_lossy());
        let enabled = |message| (!self.is_selecting).then_some(message);
        column![
            field(
                "Format",
                ui::pick_list(self.format, Format::ALL, |format| format!("{format:?}")).on_select(Message::Format)
            ),
            files::HAS_SAVE_DIALOG.then(|| field(
                "File",
                row![
                    ui::wrapped_text(file_name).width(Fill),
                    ui::text_button("Browse").on_press_maybe(enabled(Message::Browse)),
                ]
                .spacing(SPACING)
                .align_y(Center)
            )),
            ui::button_row(row![
                ui::text_button("Export").on_press_maybe(enabled(Message::Export)),
                ui::text_button("Copy").on_press(Message::Copy),
            ]),
            self.status.as_ref().map(ui::wrapped_text),
        ]
        .spacing(SPACING)
    }

    fn select(&mut self, purpose: Purpose) -> Task<Message> {
        self.is_selecting = true;
        let extension = self.format.extension();
        let name = self.last_file.as_ref().and_then(|file| file.file_stem());
        let name = name.map_or_else(|| DEFAULT_NAME.into(), |name| name.to_string_lossy());
        let name = format!("{name}.{extension}");
        let directory = self.last_file.as_ref().and_then(|file| file.parent());
        files::select_target(TITLE, &format!("{:?}", self.format), extension, &name, directory)
            .map(move |file| Message::Selected(file, purpose))
    }

    fn write(&self, file: PathBuf, diagram: &Canvas, theme: &Theme) -> Task<Message> {
        files::write(file.clone(), self.format.render(diagram, theme))
            .map(move |result| Message::Written(file.clone(), result))
    }
}
