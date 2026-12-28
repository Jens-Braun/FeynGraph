use std::{
    collections::{BTreeMap, HashMap},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Arc,
};

use export::Request;
use iced::{
    Center, Fill, Size, Task, Widget,
    widget::{
        center, column,
        operation::{self, Animation, scrollable::AbsoluteOffset},
        responsive, row, sensor, space,
    },
};
use thumbnail::{Thumbnail, View};

use crate::{
    editor::{self, Editor},
    generator::model::Diagrams,
    history::History,
    logging,
    styles::model::Components,
    theme::Themes,
    ui,
};

pub mod export;
mod thumbnail;

const SCROLLABLE: &str = "gallery";
const SPACING: f32 = 10.;
const TILE_WIDTH: f32 = 200.;
const TILE_PADDING: f32 = 8.;
const NAME_HEIGHT: f32 = 20.;
const SCROLLBAR_WIDTH: f32 = 12.;
const EXTRA_ROWS: usize = 1;
const BATCH_SIZE: usize = 16;
const MAX_PENDING: usize = 512;

#[derive(Debug, Clone)]
pub enum Message {
    Scroll(f32),
    Show(usize),
    Drawn(usize, Vec<(usize, drawing::Canvas)>),
    Open(usize),
}

pub enum Action {
    Run(Task<Message>),
    Open(Box<Editor>),
}

struct Edit {
    thumbnail: Thumbnail,
    history: History,
}

#[derive(Default)]
pub struct Gallery {
    diagrams: Option<Arc<dyn Diagrams>>,
    thumbnails: HashMap<usize, Thumbnail>,
    edits: BTreeMap<usize, Edit>,
    pending: Vec<usize>,
    is_drawing: bool,
    revision: usize,
    offset: f32,
}

impl Gallery {
    pub fn show(&mut self, diagrams: Arc<dyn Diagrams>) -> Task<Message> {
        *self = Self {
            diagrams: Some(diagrams),
            revision: self.revision + 1,
            ..Self::default()
        };
        self.scroll()
    }

    pub fn components(&self) -> Option<&Components> { self.diagrams.as_ref().map(|diagrams| diagrams.components()) }

    pub fn n_diagrams(&self) -> Option<usize> { self.diagrams.as_ref().map(|diagrams| diagrams.n_diagrams()) }

    pub fn edited(&self) -> usize { self.edits.values().filter(|edit| edit.history.is_edited()).count() }

    fn open(&mut self, index: usize, themes: &Themes) -> Option<Editor> {
        let (diagram, history) = match self.edits.remove(&index) {
            Some(edit) => (edit.thumbnail.diagram, edit.history),
            None => (self.thumbnails.get(&index)?.diagram.clone(), History::default()),
        };
        Some(Editor::new(index, diagram, history, themes))
    }

    pub fn close(&mut self, editor: Editor) -> Task<Message> {
        if !editor.history.is_empty() {
            let edit = Edit {
                thumbnail: Thumbnail::new(editor.diagram),
                history: editor.history,
            };
            self.edits.insert(editor.index, edit);
        }
        self.redraw();
        self.scroll()
    }

    pub fn export(&self, request: Request, themes: &Themes) -> Task<Result<usize, String>> {
        let Some(diagrams) = self.diagrams.clone() else {
            return Task::none();
        };
        let edits = self
            .edits
            .iter()
            .map(|(index, edit)| (*index, edit.thumbnail.diagram.clone()))
            .collect();
        let theme = themes.light.clone();
        // Workaround: the executor drops panicking tasks silently, and the GUI would wait for the result forever.
        Task::future(async move {
            catch_unwind(AssertUnwindSafe(|| request.run(&*diagrams, edits, &theme)))
                .unwrap_or_else(|_| Err(format!("The export failed. Details were printed to the {}.", logging::OUTPUT)))
        })
    }

    pub fn redraw(&self) {
        for thumbnail in self.thumbnails.values() {
            thumbnail.redraw();
        }
        for edit in self.edits.values() {
            edit.thumbnail.redraw();
        }
    }

    pub fn restyle(&mut self, editor: Option<&mut Editor>, themes: &Themes) {
        let Some(diagrams) = &self.diagrams else {
            return;
        };
        if let Some(editor) = editor {
            editor.restyle(diagrams.draw(editor.index, &themes.light));
        }
        for (index, edit) in &mut self.edits {
            let drawn = diagrams.draw(*index, &themes.light);
            editor::restyle(&mut edit.thumbnail.diagram, &mut edit.history, drawn);
            edit.thumbnail.redraw();
        }
        self.thumbnails.clear();
        self.pending.clear();
        self.is_drawing = false;
        self.revision += 1;
    }

    pub fn update(&mut self, message: Message, themes: &Themes) -> Action {
        match message {
            Message::Scroll(offset) => self.offset = offset,
            Message::Show(index) => {
                if !self.thumbnails.contains_key(&index) {
                    self.pending.retain(|other| *other != index);
                    self.pending.push(index);
                }
            }
            Message::Drawn(revision, _) if revision != self.revision => return Action::Run(Task::none()),
            Message::Drawn(_, drawings) => {
                self.is_drawing = false;
                for (index, diagram) in drawings {
                    self.thumbnails.insert(index, Thumbnail::new(diagram));
                }
            }
            Message::Open(index) => {
                if let Some(editor) = self.open(index, themes) {
                    return Action::Open(Box::new(editor));
                }
            }
        }
        Action::Run(self.draw_pending(themes))
    }

    pub fn view<'a>(&'a self, themes: &'a Themes) -> iced::Element<'a, Message> {
        let hint = |hint| center(ui::text(hint)).boxed();
        match self.n_diagrams() {
            None => hint("Choose a process and generate its diagrams."),
            Some(0) => hint("No diagrams match these settings."),
            Some(len) => responsive(move |size| self.grid(len, size, themes)).boxed(),
        }
    }

    fn grid<'a>(&'a self, len: usize, size: Size, themes: &'a Themes) -> impl Widget<Message> + use<'a> {
        let width = size.width - SCROLLBAR_WIDTH;
        let cols = (((width + SPACING) / (TILE_WIDTH + SPACING)) as usize).max(1);
        let tile_width = (width - (cols - 1) as f32 * SPACING) / cols as f32;
        let thumbnail_size = (tile_width - 2. * TILE_PADDING).max(1.);
        let row_height = thumbnail_size + NAME_HEIGHT + 2. * TILE_PADDING + SPACING;
        let n_rows = len.div_ceil(cols);
        let last = n_rows.min(((self.offset + size.height) / row_height).ceil() as usize + EXTRA_ROWS);
        let first = ((self.offset / row_height) as usize)
            .saturating_sub(EXTRA_ROWS)
            .min(last);
        let rows = (first..last).map(|i| {
            let tiles = (0..cols).map(|col| {
                let index = i * cols + col;
                if index < len {
                    self.tile(index, thumbnail_size, themes)
                } else {
                    space().width(Fill).boxed()
                }
            });
            row(tiles.collect::<Vec<_>>())
                .spacing(SPACING)
                .height(row_height - SPACING)
        });
        let content = column![
            space().height(first as f32 * row_height),
            column(rows.collect::<Vec<_>>()).spacing(SPACING),
            space().height((n_rows - last) as f32 * row_height),
        ];
        ui::scrollable(content)
            .id(SCROLLABLE)
            .width(Fill)
            .height(Fill)
            .on_scroll(|scroll| Message::Scroll(scroll.viewport.absolute_offset().y))
    }

    fn tile<'a>(&'a self, index: usize, size: f32, themes: &'a Themes) -> iced::Element<'a, Message> {
        let edit = self.edits.get(&index);
        let thumbnail = edit.map(|edit| &edit.thumbnail).or_else(|| self.thumbnails.get(&index));
        let edited = edit
            .is_some_and(|edit| edit.history.is_edited())
            .then(|| ui::text("edited"));
        let content = column![
            ui::canvas(View { thumbnail, themes }).height(size),
            row![ui::text(format!("D{index}")).width(Fill), edited]
                .height(NAME_HEIGHT)
                .align_y(Center),
        ];
        sensor(ui::tile(content, false, Message::Open(index)))
            .key((self.revision, index))
            .on_show(move |_| Message::Show(index))
            .boxed()
    }

    fn draw_pending(&mut self, themes: &Themes) -> Task<Message> {
        let Some(diagrams) = self.diagrams.clone().filter(|_| !self.is_drawing) else {
            return Task::none();
        };
        self.pending.drain(..self.pending.len().saturating_sub(MAX_PENDING));
        let batch = self.pending.split_off(self.pending.len().saturating_sub(BATCH_SIZE));
        if batch.is_empty() {
            return Task::none();
        }
        self.is_drawing = true;
        let theme = themes.light.clone();
        let revision = self.revision;
        // Workaround: the executor drops panicking tasks silently, and the GUI would wait for the result forever.
        Task::future(async move {
            let draw = |index| (index, diagrams.draw(index, &theme));
            let drawings = catch_unwind(AssertUnwindSafe(|| batch.into_iter().map(draw).collect()));
            Message::Drawn(revision, drawings.unwrap_or_default())
        })
    }

    fn scroll(&self) -> Task<Message> {
        let offset = AbsoluteOffset { x: 0., y: self.offset };
        operation::scrollable::scroll_to(SCROLLABLE, offset, Animation::Instant)
    }
}
