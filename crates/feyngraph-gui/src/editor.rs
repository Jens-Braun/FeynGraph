use iced::{
    Fill, Padding, Widget,
    widget::{bottom, right, stack},
};

use crate::{
    canvas::{self, Canvas},
    history::{self, History},
    settings::{self, Settings},
    theme::Themes,
};

pub const PADDING: f32 = 10.;
pub const PANEL_PADDING: Padding = Padding {
    top: PADDING,
    right: PADDING,
    bottom: 56.,
    left: PADDING,
};

#[derive(Debug, Clone)]
pub enum Message {
    Canvas(canvas::Message),
    Settings(settings::Message),
    History(history::Message),
}

pub struct Editor {
    pub index: usize,
    pub diagram: drawing::Canvas,
    pub history: History,
    pub canvas: Canvas,
    settings: Settings,
}

impl Editor {
    pub fn new(index: usize, mut diagram: drawing::Canvas, history: History, themes: &Themes) -> Self {
        let mut canvas = Canvas::default();
        canvas.update(canvas::Message::Fit, &mut diagram, &themes.light);
        Self {
            index,
            diagram,
            history,
            canvas,
            settings: Settings::default(),
        }
    }

    pub fn update(&mut self, message: Message, themes: &Themes) -> bool {
        let before = self.diagram.clone();
        match message {
            Message::Canvas(message) => {
                let selected = self.canvas.selected();
                self.canvas.update(message, &mut self.diagram, &themes.light);
                if self.canvas.selected() != selected {
                    self.settings.select(self.canvas.selected());
                }
            }
            Message::Settings(message) => {
                let message = self
                    .settings
                    .update(message, self.canvas.selected(), &mut self.diagram, &themes.light);
                if let Some(message) = message {
                    self.canvas.update(message, &mut self.diagram, &themes.light);
                }
                self.canvas.reset_interaction();
                self.canvas.redraw();
            }
            Message::History(message) => {
                self.history.update(message, &mut self.diagram);
                if message != history::Message::Commit {
                    self.settings.reset();
                    self.canvas.reset_interaction();
                    self.canvas.redraw();
                }
                return self.diagram != before;
            }
        }
        let is_changed = self.diagram != before;
        if is_changed {
            self.history.record(before);
        }
        is_changed
    }

    pub fn redraw(&mut self) { self.canvas.redraw(); }

    pub fn restyle(&mut self, drawn: drawing::Canvas) {
        restyle(&mut self.diagram, &mut self.history, drawn);
        self.settings.reset();
        self.canvas.redraw();
    }

    pub fn view<'a>(&'a self, themes: &'a Themes) -> impl Widget<Message> + 'a {
        let settings = self.settings.view(&self.canvas, &self.diagram, &themes.light);
        stack![
            self.view_canvas(themes),
            bottom(self.history.view().map(Message::History)).padding(PADDING),
            right(settings.map(Message::Settings))
                .align_top(Fill)
                .padding(PANEL_PADDING),
        ]
    }

    pub fn view_canvas<'a>(&'a self, themes: &'a Themes) -> impl Widget<Message> + 'a {
        self.canvas.view(&self.diagram, themes).map(Message::Canvas)
    }
}

pub fn restyle(diagram: &mut drawing::Canvas, history: &mut History, drawn: drawing::Canvas) {
    let before = diagram.clone();
    for (path, drawn) in diagram.paths.iter_mut().zip(drawn.paths) {
        path.style = drawn.style;
        path.linetype = drawn.linetype;
    }
    diagram.decorations = drawn.decorations;
    if *diagram != before {
        history.record(before);
        history.update(history::Message::Commit, diagram);
    }
}
