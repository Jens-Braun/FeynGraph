use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use iced::{
    Center, Fill, Task, Widget,
    widget::{column, container, row},
};
use model::{Diagrams, Loaded, Source};
use picker::ParticleField;
use process::Process;
use selectors::{Options, Selectors};
use tracing::{info, warn};

use crate::{
    files,
    gallery::export::Request,
    logging,
    menu::{
        export::Format,
        theme::{self, ThemeSettings},
    },
    styles::model::Components,
    theme::Themes,
    ui,
};

pub mod model;
mod picker;
mod process;
mod selectors;

const SPACING: f32 = 8.;
const MIN_SIZE: usize = 2;

#[derive(Debug, Clone)]
pub enum Message {
    Load(Source),
    BrowseUFO,
    BrowseQGRAF,
    Loaded(usize, Result<Loaded, String>),
    Process(process::Message),
    Selectors(selectors::Message),
    ToggleSelectors,
    Theme(theme::Message),
    ToggleTheme,
    Generate,
    ConfirmDiscard(bool),
    Cancel,
    Generated(usize, Result<Arc<dyn Diagrams>, String>),
    SelectFormat(bool),
    Export(Format),
    ExportTo(PathBuf, Format),
    Exported(usize, PathBuf, Result<usize, String>),
}

pub enum Action {
    None,
    Run(Task<Message>),
    Theme(theme::Action),
    ModelReplaced,
    Export { run: usize, request: Request },
    Show(Arc<dyn Diagrams>),
}

enum Operation {
    Idle,
    Loading { run: usize },
    ConfirmingGeneration,
    Generating { run: usize, is_cancelled: Arc<AtomicBool> },
    SelectingExportFormat,
    Exporting { run: usize, is_cancelled: Arc<AtomicBool> },
}

impl Operation {
    fn run(&self) -> Option<usize> {
        match *self {
            Self::Loading { run } | Self::Generating { run, .. } | Self::Exporting { run, .. } => Some(run),
            Self::Idle | Self::ConfirmingGeneration | Self::SelectingExportFormat => None,
        }
    }

    fn cancel(&self) {
        if let Self::Generating { is_cancelled, .. } | Self::Exporting { is_cancelled, .. } = self {
            is_cancelled.store(true, Ordering::Relaxed);
        }
    }
}

pub struct Generator {
    pub theme: ThemeSettings,
    loaded: Loaded,
    options: Options,
    process: Process,
    selectors: Selectors,
    status: Option<String>,
    is_selectors_open: bool,
    is_theme_open: bool,
    operation: Operation,
    last_run: usize,
}

impl Default for Generator {
    fn default() -> Self {
        let loaded = Loaded::sm();
        Self {
            theme: ThemeSettings::default(),
            options: Options::new(&*loaded.model),
            loaded,
            process: Process::default(),
            selectors: Selectors::default(),
            status: None,
            is_selectors_open: false,
            is_theme_open: false,
            operation: Operation::Idle,
            last_run: 0,
        }
    }
}

impl Generator {
    pub fn is_generating(&self) -> bool { matches!(self.operation, Operation::Generating { .. }) }

    pub fn components(&self) -> &Components { self.loaded.model.components() }

    pub fn update(&mut self, message: Message, edited: usize, themes: &mut Themes) -> Action {
        match message {
            Message::Load(source) => return self.load(source),
            Message::BrowseUFO => {
                return Action::Run(files::open_ufo("Open UFO model").map(|source| Message::Load(Source::UFO(source))));
            }
            Message::BrowseQGRAF => {
                return Action::Run(
                    files::open_qgraf("Open QGRAF model").map(|source| Message::Load(Source::QGRAF(source))),
                );
            }
            Message::Loaded(run, _) | Message::Generated(run, _) | Message::Exported(run, ..)
                if self.operation.run() != Some(run) => {}
            Message::Loaded(_, result) => {
                self.operation = Operation::Idle;
                match result {
                    Ok(loaded) => {
                        self.set_model(loaded);
                        return Action::ModelReplaced;
                    }
                    Err(error) => {
                        warn!("Could not load the model: {error}");
                        self.status = Some(error);
                    }
                }
            }
            Message::Process(message) => return Action::Run(self.process.update(message).map(Message::Process)),
            Message::Selectors(message) => {
                let task = self.selectors.update(message, &self.options);
                return Action::Run(task.map(Message::Selectors));
            }
            Message::ToggleSelectors => self.is_selectors_open = !self.is_selectors_open,
            Message::Theme(message) => return Action::Theme(self.theme.update(message, themes)),
            Message::ToggleTheme => self.is_theme_open = !self.is_theme_open,
            Message::Generate if edited > 0 => self.operation = Operation::ConfirmingGeneration,
            Message::Generate | Message::ConfirmDiscard(true) => return self.generate(),
            Message::ConfirmDiscard(false) | Message::SelectFormat(false) => self.operation = Operation::Idle,
            Message::Cancel => {
                self.operation.cancel();
                if self.is_generating() {
                    self.operation = Operation::Idle;
                }
            }
            Message::Generated(_, result) => {
                self.operation = Operation::Idle;
                match result {
                    Ok(diagrams) => return Action::Show(diagrams),
                    Err(error) => {
                        warn!("Could not generate the diagrams: {error}");
                        self.status = Some(error);
                    }
                }
            }
            Message::SelectFormat(true) => self.operation = Operation::SelectingExportFormat,
            Message::Export(format) => {
                self.operation = Operation::Idle;
                let folder = files::open_folder("Export all diagrams");
                return Action::Run(folder.map(move |folder| Message::ExportTo(folder, format)));
            }
            Message::ExportTo(folder, format) => {
                let run = self.start_run();
                let is_cancelled = Arc::new(AtomicBool::new(false));
                self.operation = Operation::Exporting {
                    run,
                    is_cancelled: is_cancelled.clone(),
                };
                return Action::Export {
                    run,
                    request: Request { format, folder, is_cancelled },
                };
            }
            Message::Exported(_, folder, result) => {
                self.operation = Operation::Idle;
                self.status = Some(match result {
                    Ok(n) => format!("Saved {} to `{}`", count(n), folder.display()),
                    Err(error) => {
                        warn!("Could not export the diagrams: {error}");
                        error
                    }
                });
            }
        }
        Action::None
    }

    pub fn view<'a>(
        &'a self,
        n_diagrams: Option<usize>,
        edited: usize,
        themes: &'a Themes,
    ) -> impl Widget<Message> + 'a {
        let is_busy = self.operation.run().is_some();
        let load = |label, message| ui::text_button(label).on_press_maybe((!is_busy).then_some(message));
        let name = match self.operation {
            Operation::Loading { .. } => "Loading…",
            _ => &self.loaded.name,
        };
        let selectors_title = match self.selectors.len() {
            0 => "Selectors".to_owned(),
            n => format!("Selectors ({n})"),
        };
        let selectors = self
            .is_selectors_open
            .then(|| self.selectors.view(&self.options).map(Message::Selectors));
        let theme = self.is_theme_open.then(|| self.theme.view(themes).map(Message::Theme));
        let model = column![
            row![
                ui::text("Model"),
                container(ui::badge(ui::wrapped_text(name))).center_x(Fill),
            ]
            .spacing(SPACING)
            .align_y(Center),
            ui::button_row(row![
                load("SM", Message::Load(Source::SM)),
                load("UFO", Message::BrowseUFO),
                load("QGRAF", Message::BrowseQGRAF),
            ]),
        ];
        let process = column![
            ui::text("Process"),
            self.process.view(&self.options.particles).map(Message::Process),
        ];
        let selectors = column![
            ui::section_header(selectors_title, self.is_selectors_open, Message::ToggleSelectors),
            selectors,
        ];
        let theme = column![
            ui::section_header("Theme", self.is_theme_open, Message::ToggleTheme),
            theme,
        ];
        let settings = column![
            ui::group(model.spacing(SPACING)),
            ui::group(process.spacing(SPACING)),
            ui::group(selectors.spacing(SPACING)),
            ui::group(theme.spacing(SPACING)),
        ]
        .spacing(SPACING);
        let status = self.status.as_ref().map(ui::wrapped_text);
        let footer = column![status, self.controls(n_diagrams, edited)];
        ui::side_panel(
            column![
                ui::scrollable(settings).height(Fill),
                container(footer.spacing(SPACING)).padding(ui::GROUP_PADDING),
            ]
            .spacing(SPACING),
        )
    }

    fn controls(&self, n_diagrams: Option<usize>, edited: usize) -> iced::Element<'_, Message> {
        match &self.operation {
            Operation::Generating { .. } => progress("Generating…").boxed(),
            Operation::Exporting { .. } => progress("Exporting…").boxed(),
            Operation::ConfirmingGeneration => {
                let discard = self.request().is_ok().then_some(Message::ConfirmDiscard(true));
                column![
                    ui::text(format!("This discards your edits of {}.", count(edited))),
                    ui::button_row(row![
                        ui::text_button("Discard and generate").on_press_maybe(discard),
                        ui::text_button("Keep").on_press(Message::ConfirmDiscard(false)),
                    ]),
                ]
                .spacing(SPACING)
                .boxed()
            }
            Operation::SelectingExportFormat => {
                let format = |format: Format| ui::text_button(format!("{format:?}")).on_press(Message::Export(format));
                let [svg, tikz, typst] = Format::ALL.map(format);
                column![
                    ui::text(format!("Export {} as", count(n_diagrams.unwrap_or_default()))),
                    ui::button_row(row![
                        svg,
                        tikz,
                        typst,
                        ui::text_button("Cancel").on_press(Message::SelectFormat(false)),
                    ]),
                ]
                .spacing(SPACING)
                .boxed()
            }
            Operation::Idle | Operation::Loading { .. } => {
                let is_idle = matches!(self.operation, Operation::Idle);
                let request = self.request();
                let generate = (is_idle && request.is_ok()).then_some(Message::Generate);
                let info = match (request, n_diagrams) {
                    (Err(hint), _) => hint.to_owned(),
                    (Ok(_), Some(n)) => count(n),
                    (Ok(_), None) => String::new(),
                };
                let export = (files::HAS_SAVE_DIALOG && n_diagrams.is_some_and(|n| n > 0)).then(|| {
                    ui::text_button("Export all").on_press_maybe(is_idle.then_some(Message::SelectFormat(true)))
                });
                row![
                    ui::text(info).width(Fill),
                    export,
                    ui::text_button("Generate").on_press_maybe(generate),
                ]
                .spacing(SPACING)
                .align_y(Center)
                .boxed()
            }
        }
    }

    fn start_run(&mut self) -> usize {
        self.operation.cancel();
        self.status = None;
        self.last_run += 1;
        self.last_run
    }

    fn load(&mut self, source: Source) -> Action {
        let run = self.start_run();
        self.operation = Operation::Loading { run };
        // Workaround: the executor drops panicking tasks silently, and the GUI would wait for the result forever.
        Action::Run(Task::future(async move {
            let result = catch_unwind(AssertUnwindSafe(|| Loaded::read(source))).unwrap_or_else(|_| {
                let output = logging::OUTPUT;
                Err(format!("The model could not be read. Details were printed to the {output}."))
            });
            Message::Loaded(run, result)
        }))
    }

    fn set_model(&mut self, loaded: Loaded) {
        self.status = (loaded.n_diagnostics > 0).then(|| {
            let n = loaded.n_diagnostics;
            format!(
                "The model was loaded with {n} warnings. They were printed to the {}.",
                logging::OUTPUT
            )
        });
        info!("Loaded the model `{}`", loaded.name);
        self.options = Options::new(&*loaded.model);
        self.selectors.retain(&self.options);
        self.loaded = loaded;
    }

    fn request(&self) -> Result<model::Request, &'static str> {
        let process = &self.process;
        let names = |field: &ParticleField| field.names(&self.options.particles).ok_or("Unknown particle");
        let incoming = names(&process.incoming)?;
        let outgoing = names(&process.outgoing)?;
        let n_external = incoming.len() + outgoing.len();
        if n_external == 0 || n_external + process.loops < MIN_SIZE {
            return Err("Enter a process");
        }
        let selection = self.selectors.selection(&self.options);
        Ok(model::Request {
            incoming,
            outgoing,
            loops: process.loops,
            selection: selection.ok_or("Incomplete selector")?,
        })
    }

    fn generate(&mut self) -> Action {
        let Ok(request) = self.request() else {
            return Action::None;
        };
        let run = self.start_run();
        let is_cancelled = Arc::new(AtomicBool::new(false));
        self.operation = Operation::Generating {
            run,
            is_cancelled: is_cancelled.clone(),
        };
        let model = self.loaded.model.clone();
        // Workaround: the executor drops panicking tasks silently, and the GUI would wait for the result forever.
        Action::Run(Task::future(async move {
            let result =
                catch_unwind(AssertUnwindSafe(|| model.generate(request, is_cancelled))).unwrap_or_else(|_| {
                    let output = logging::OUTPUT;
                    Err(format!("The generation failed. Details were printed to the {output}."))
                });
            Message::Generated(run, result)
        }))
    }
}

fn progress<'a>(text: &'a str) -> impl Widget<Message> + 'a {
    row![
        ui::text(text).width(Fill),
        ui::text_button("Cancel").on_press(Message::Cancel),
    ]
    .align_y(Center)
}

fn count(n: usize) -> String { if n == 1 { "1 diagram".to_owned() } else { format!("{n} diagrams") } }
