use iced::{
    Fill, Padding, Subscription, Task, Widget,
    widget::{center, column, container, row, space, stack},
};

use crate::{
    closing,
    editor::{self, Editor, PADDING, PANEL_PADDING},
    gallery::{self, Gallery},
    generator::{self, Generator},
    history::{self, History},
    menu::{self, Menu, theme},
    styles::{self, StyleEditor},
    theme::Themes,
    ui,
    window::{self, BAR_HEIGHT, HAS_CONTROLS, Window},
};

const TOP: f32 = if HAS_CONTROLS { BAR_HEIGHT } else { PADDING };
const GALLERY_PADDING: Padding = Padding {
    top: if HAS_CONTROLS { 0. } else { PADDING },
    right: PADDING,
    bottom: PADDING,
    left: PADDING,
};
const BELOW_BAR: Padding = Padding { top: TOP, ..GALLERY_PADDING };

#[derive(Default)]
pub struct App {
    window: Window,
    pub themes: Themes,
    generator: Generator,
    pub gallery: Gallery,
    pub editor: Option<Editor>,
    menu: Menu,
    pub styles: StyleEditor,
    is_closing: bool,
}

#[derive(Debug, Clone)]
pub enum Message {
    Window(window::Message),
    Generator(generator::Message),
    Gallery(gallery::Message),
    Editor(editor::Message),
    Menu(menu::Message),
    Styles(styles::Message),
    Back,
    Closing(closing::Message),
}

impl App {
    pub fn update(&mut self, message: Message) -> Task<Message> {
        match message {
            Message::Window(window::Message::Close) if self.edited() > 0 => self.is_closing = true,
            Message::Window(message) => return self.window.update(message).map(Message::Window),
            Message::Generator(message) => {
                let edited = self.gallery.edited();
                match self.generator.update(message, edited, &mut self.themes) {
                    generator::Action::None => {}
                    generator::Action::Run(task) => return task.map(Message::Generator),
                    generator::Action::Theme(action) => {
                        return self.apply_theme_action(action, |message| {
                            Message::Generator(generator::Message::Theme(message))
                        });
                    }
                    generator::Action::ModelReplaced => {
                        if self.editor.is_none() {
                            let action = self.styles.close();
                            self.apply_style_action(action);
                        }
                    }
                    generator::Action::Export { run, request } => {
                        let folder = request.folder.clone();
                        return self.gallery.export(request, &self.themes).map(move |result| {
                            Message::Generator(generator::Message::Exported(run, folder.clone(), result))
                        });
                    }
                    generator::Action::Show(diagrams) => {
                        self.is_closing = false;
                        return self.gallery.show(diagrams).map(Message::Gallery);
                    }
                }
            }
            Message::Gallery(message) => match self.gallery.update(message, &self.themes) {
                gallery::Action::Run(task) => return task.map(Message::Gallery),
                gallery::Action::Open(editor) => {
                    self.editor = Some(*editor);
                    self.menu.reset();
                }
            },
            Message::Editor(message) => {
                // Workaround: the keyboard subscription also receives events while an overlay covers the editor.
                let is_blocked = (self.styles.is_open() || self.is_closing)
                    && matches!(&message, editor::Message::History(message) if *message != history::Message::Commit);
                if let Some(editor) = self.editor.as_mut().filter(|_| !is_blocked)
                    && editor.update(message, &self.themes)
                {
                    self.menu.reset();
                }
            }
            Message::Menu(message) => {
                let diagram = self.editor.as_ref().map(|editor| &editor.diagram);
                match self.menu.update(message, diagram, &mut self.themes) {
                    menu::Action::None => {}
                    menu::Action::Run(task) => return task.map(Message::Menu),
                    menu::Action::Theme(action) => {
                        return self.apply_theme_action(action, |message| Message::Menu(menu::Message::Theme(message)));
                    }
                }
            }
            Message::Styles(message) => {
                let components = match (&self.editor, self.gallery.components()) {
                    (Some(_), Some(components)) => components,
                    _ => self.generator.components(),
                };
                let action = self.styles.update(message, components, &mut self.themes);
                self.apply_style_action(action);
            }
            Message::Back => {
                if let Some(editor) = self.editor.take() {
                    return self.gallery.close(editor).map(Message::Gallery);
                }
            }
            Message::Closing(closing::Message::Discard) => {
                return self.window.update(window::Message::Close).map(Message::Window);
            }
            Message::Closing(closing::Message::Cancel) => self.is_closing = false,
        }
        Task::none()
    }

    pub fn subscription(&self) -> Subscription<Message> {
        let history = || History::subscription().map(|message| Message::Editor(editor::Message::History(message)));
        Subscription::batch(
            [
                Some(Window::subscription().map(Message::Window)),
                self.editor.is_some().then(history),
                self.is_closing.then(|| closing::subscription().map(Message::Closing)),
            ]
            .into_iter()
            .flatten(),
        )
    }

    pub fn view(&self) -> iced::Element<'_, Message> {
        let content = match &self.editor {
            Some(editor) => {
                let gallery = (!self.styles.is_open()).then(|| ui::text_button("Gallery").on_press(Message::Back));
                let editor = container(self.view_editor(editor)).width(Fill).height(Fill);
                column![self.window.bar(gallery, Message::Window), editor].boxed()
            }
            None => self.view_gallery(),
        };
        let dialog = self
            .is_closing
            .then(|| closing::view(self.edited()).map(Message::Closing));
        self.window.frame(stack![content, dialog], Message::Window)
    }

    fn edited(&self) -> usize {
        let is_edited = self.editor.as_ref().is_some_and(|editor| editor.history.is_edited());
        self.gallery.edited() + usize::from(is_edited)
    }

    fn apply_theme_action(
        &mut self,
        action: theme::Action,
        on_message: fn(theme::Message) -> Message,
    ) -> Task<Message> {
        match action {
            theme::Action::None => return Task::none(),
            theme::Action::Run(task) => return task.map(on_message),
            theme::Action::EditStyles(set) => {
                self.styles.open(set);
                return Task::none();
            }
            theme::Action::Imported => {
                self.generator.theme.reset();
                self.menu.theme.reset();
                self.gallery.restyle(self.editor.as_mut(), &self.themes);
            }
            theme::Action::Changed => {}
        }
        if let Some(editor) = &mut self.editor {
            editor.redraw();
        }
        self.gallery.redraw();
        self.menu.reset();
        Task::none()
    }

    fn apply_style_action(&mut self, action: styles::Action) {
        if matches!(action, styles::Action::Restyle) {
            self.gallery.restyle(self.editor.as_mut(), &self.themes);
            self.menu.reset();
        }
    }

    fn view_editor<'a>(&'a self, editor: &'a Editor) -> iced::Element<'a, Message> {
        let components = self.gallery.components();
        if let Some(styles) = components.and_then(|components| self.styles.view(components, &self.themes)) {
            return stack![
                editor.view_canvas(&self.themes).map(Message::Editor),
                container(styles.map(Message::Styles)).padding(PADDING),
            ]
            .boxed();
        }
        stack![
            editor.view(&self.themes).map(Message::Editor),
            container(self.menu.view(&self.themes).map(Message::Menu)).padding(PANEL_PADDING),
        ]
        .boxed()
    }

    fn view_gallery(&self) -> iced::Element<'_, Message> {
        let gallery = if self.generator.is_generating() {
            center(ui::text("Generating…")).boxed()
        } else {
            self.gallery.view(&self.themes).map(Message::Gallery).boxed()
        };
        let settings = self
            .generator
            .view(self.gallery.n_diagrams(), self.gallery.edited(), &self.themes);
        let view = row![
            container(settings.map(Message::Generator)).padding(Padding {
                top: if self.styles.is_open() { TOP } else { PADDING },
                right: 0.,
                ..PADDING.into()
            }),
            column![
                HAS_CONTROLS.then(|| self.window.bar(space(), Message::Window)),
                container(gallery).width(Fill).height(Fill).padding(GALLERY_PADDING),
            ],
        ];
        let styles = self.styles.view(self.generator.components(), &self.themes);
        let styles = styles.map(|styles| container(styles.map(Message::Styles)).padding(BELOW_BAR));
        stack![view, styles].boxed()
    }
}
