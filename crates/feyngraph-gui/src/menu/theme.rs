use std::path::PathBuf;

use iced::{
    Task, Widget,
    widget::{column, row},
};
use tracing::warn;

use super::save_status;
use crate::{
    files,
    settings::{
        color_picker::{self, ColorPicker},
        number, percent,
    },
    styles::Set,
    theme::Themes,
    ui,
};

const SPACING: f32 = 8.;
const IMPORT_TITLE: &str = "Import theme";
const EXPORT_TITLE: &str = "Export theme";
const FORMAT: &str = "JSON";
const EXTENSION: &str = "json";
const DEFAULT_NAME: &str = "theme.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeColor {
    LightForeground,
    LightBackground,
    DarkForeground,
    DarkBackground,
}

#[derive(Debug, Clone)]
pub enum Message {
    Color(ThemeColor, color_picker::Message),
    FontSize(f64),
    WavyAmplitude(f64),
    CurlyAmplitude(f64),
    PatternCount(f64),
    ArrowSize(f64),
    Border(f64),
    EditStyles(Set),
    Import,
    Imported(Result<Box<Themes>, String>),
    Export,
    Exported(PathBuf, Result<(), String>),
}

pub enum Action {
    None,
    Run(Task<Message>),
    Changed,
    Imported,
    EditStyles(Set),
}

#[derive(Default)]
pub struct ThemeSettings {
    light_foreground: ColorPicker,
    light_background: ColorPicker,
    dark_foreground: ColorPicker,
    dark_background: ColorPicker,
    status: Option<String>,
}

impl ThemeSettings {
    pub fn reset(&mut self) {
        self.light_foreground.reset();
        self.light_background.reset();
        self.dark_foreground.reset();
        self.dark_background.reset();
    }

    pub fn update(&mut self, message: Message, themes: &mut Themes) -> Action {
        self.status = None;
        match message {
            Message::Color(color, message) => {
                let (picker, color) = match color {
                    ThemeColor::LightForeground => (&mut self.light_foreground, &mut themes.light.foreground),
                    ThemeColor::LightBackground => (&mut self.light_background, &mut themes.light.background),
                    ThemeColor::DarkForeground => (&mut self.dark_foreground, &mut themes.dark.foreground),
                    ThemeColor::DarkBackground => (&mut self.dark_background, &mut themes.dark.background),
                };
                picker.update(message, color);
            }
            Message::FontSize(size) => themes.edit(|theme| theme.font_size = size),
            Message::WavyAmplitude(amplitude) => themes.edit(|theme| theme.wavy_amplitude = amplitude),
            Message::CurlyAmplitude(amplitude) => themes.edit(|theme| theme.curly_amplitude = amplitude),
            Message::PatternCount(count) => themes.edit(|theme| theme.pattern_count = count.round() as usize),
            Message::ArrowSize(size) => themes.edit(|theme| theme.decoration_size = size),
            Message::Border(size) => themes.edit(|theme| theme.border_size = size),
            Message::EditStyles(set) => return Action::EditStyles(set),
            Message::Import => {
                return Action::Run(files::open_text(IMPORT_TITLE, FORMAT, EXTENSION).map(|content| {
                    Message::Imported(
                        content.and_then(|content| serde_json::from_str(&content).map_err(|error| error.to_string())),
                    )
                }));
            }
            Message::Imported(Ok(imported)) => {
                *themes = *imported;
                return Action::Imported;
            }
            Message::Imported(Err(error)) => {
                let error = format!("Could not read the theme: {error}");
                warn!("{error}");
                self.status = Some(error);
                return Action::None;
            }
            Message::Export => match serde_json::to_string_pretty(themes) {
                Ok(content) => {
                    let target = files::select_target(EXPORT_TITLE, FORMAT, EXTENSION, DEFAULT_NAME, None);
                    return Action::Run(target.and_then(move |file| {
                        files::write(file.clone(), content.clone())
                            .map(move |result| Message::Exported(file.clone(), result))
                    }));
                }
                Err(error) => {
                    self.status = Some(format!("Could not export the theme: {error}"));
                    return Action::None;
                }
            },
            Message::Exported(file, result) => {
                self.status = save_status(&file, result);
                return Action::None;
            }
        }
        Action::Changed
    }

    pub fn view(&self, themes: &Themes) -> impl Widget<Message> + use<> {
        let theme = &themes.light;
        let color = |name, picker: &ColorPicker, value, color| {
            picker
                .view(name, value, false)
                .map(move |message| Message::Color(color, message))
        };
        let size = |name, range, step, value, on_change: fn(f64) -> Message| {
            number(name, range, step, value, percent(value), on_change)
        };
        column![
            color(
                "Light text",
                &self.light_foreground,
                themes.light.foreground,
                ThemeColor::LightForeground
            ),
            color(
                "Light canvas",
                &self.light_background,
                themes.light.background,
                ThemeColor::LightBackground
            ),
            color(
                "Dark text",
                &self.dark_foreground,
                themes.dark.foreground,
                ThemeColor::DarkForeground
            ),
            color(
                "Dark canvas",
                &self.dark_background,
                themes.dark.background,
                ThemeColor::DarkBackground
            ),
            size("Font size", 0.02..=0.15, 0.005, theme.font_size, Message::FontSize),
            size(
                "Wavy amplitude",
                0.01..=0.2,
                0.0025,
                theme.wavy_amplitude,
                Message::WavyAmplitude
            ),
            size(
                "Curly amplitude",
                0.01..=0.2,
                0.0025,
                theme.curly_amplitude,
                Message::CurlyAmplitude
            ),
            number(
                "Waves, curls",
                2.0..=30.,
                1.,
                theme.pattern_count as f64,
                theme.pattern_count.saturating_sub(1).to_string(),
                Message::PatternCount
            ),
            size("Arrow size", 0.005..=0.15, 0.0025, theme.decoration_size, Message::ArrowSize),
            size("Border", 0.0..=0.3, 0.01, theme.border_size, Message::Border),
            ui::button_row(row![
                ui::text_button("Particle styles").on_press(Message::EditStyles(Set::Particles)),
                ui::text_button("Vertex styles").on_press(Message::EditStyles(Set::Vertices)),
            ]),
            ui::button_row(row![
                ui::text_button("Import").on_press(Message::Import),
                ui::text_button("Export").on_press(Message::Export),
            ]),
            self.status.clone().map(ui::wrapped_text),
        ]
        .spacing(SPACING)
    }
}
