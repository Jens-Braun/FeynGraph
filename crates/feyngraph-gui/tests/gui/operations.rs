use std::{fs, path::PathBuf};

use feyngraph_gui::{
    app::Message,
    generator::{self, model::Source},
    menu::{self, export::Format, theme},
    styles::{self, Set},
};
use iced::Task;

use crate::Gui;

const N_DIAGRAMS: usize = 3;

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!("feyngraph-gui-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn n_files(&self) -> usize { fs::read_dir(&self.0).unwrap().count() }
}

impl Drop for Folder {
    fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
}

fn ready() -> Gui { Gui::with_process("g g", "u u~", 0) }

fn generated() -> Gui {
    let mut gui = ready();
    gui.click_text("Generate");
    assert_eq!(gui.app.gallery.n_diagrams(), Some(N_DIAGRAMS));
    gui
}

fn start(gui: &mut Gui, message: generator::Message) -> Task<Message> { gui.app.update(Message::Generator(message)) }

fn export(gui: &mut Gui, folder: &Folder) -> Task<Message> {
    start(gui, generator::Message::ExportTo(folder.0.clone(), Format::SVG))
}

fn load(gui: &mut Gui) -> Task<Message> { start(gui, generator::Message::Load(Source::SM)) }

fn open_styles(gui: &mut Gui) {
    let message = generator::Message::Theme(theme::Message::EditStyles(Set::Particles));
    gui.send(Message::Generator(message));
    assert!(gui.app.styles.is_open());
}

#[test]
fn loading_cancels_generating() {
    for generating_finishes_first in [true, false] {
        let mut gui = ready();
        let generating = start(&mut gui, generator::Message::Generate);
        assert!(gui.shows("Cancel"));
        let loading = load(&mut gui);
        assert!(gui.shows("Loading…") && !gui.shows("Cancel"));
        if generating_finishes_first {
            gui.run(generating);
            assert!(gui.shows("Loading…"));
            gui.run(loading);
        } else {
            gui.run(loading);
            gui.run(generating);
        }
        assert!(gui.shows("Generate") && !gui.shows("Loading…"));
        assert_eq!(gui.app.gallery.n_diagrams(), None);
    }
}

#[test]
fn cancelled_generation_shows_no_diagrams() {
    let mut gui = ready();
    let generating = start(&mut gui, generator::Message::Generate);
    gui.click_text("Cancel");
    gui.run(generating);
    assert!(gui.shows("Generate"));
    assert_eq!(gui.app.gallery.n_diagrams(), None);
    gui.click_text("Generate");
    assert_eq!(gui.app.gallery.n_diagrams(), Some(N_DIAGRAMS));
}

#[test]
fn exporting_writes_every_diagram() {
    let mut gui = generated();
    let folder = Folder::new("all");
    let exporting = export(&mut gui, &folder);
    assert!(gui.shows("Exporting…"));
    gui.run(exporting);
    assert_eq!(folder.n_files(), N_DIAGRAMS);
    assert!(gui.shows(&format!("Saved {N_DIAGRAMS} diagrams to `{}`", folder.0.display())));
}

#[test]
fn cancelled_export_reports_the_written_files() {
    let mut gui = generated();
    let folder = Folder::new("cancelled");
    let exporting = export(&mut gui, &folder);
    gui.click_text("Cancel");
    assert!(gui.shows("Exporting…"));
    gui.run(exporting);
    assert_eq!(folder.n_files(), 0);
    assert!(gui.shows(&format!("Saved 0 diagrams to `{}`", folder.0.display())));
    assert!(gui.shows("Generate"));
}

#[test]
fn new_operations_cancel_an_export() {
    let mut gui = generated();
    let [first, second] = ["first", "second"].map(Folder::new);
    let first_export = export(&mut gui, &first);
    let second_export = export(&mut gui, &second);
    gui.run(first_export);
    assert!(gui.shows("Exporting…"));
    gui.run(second_export);
    assert_eq!([first.n_files(), second.n_files()], [0, N_DIAGRAMS]);

    let exporting = export(&mut gui, &first);
    let loading = load(&mut gui);
    gui.run(exporting);
    assert!(gui.shows("Loading…"));
    gui.run(loading);
    assert_eq!(first.n_files(), 0);
    assert!(gui.shows("Generate") && !gui.shows("Loading…"));
}

#[test]
fn loading_closes_questions() {
    let mut gui = generated();
    gui.click_text("Export all");
    assert!(gui.shows("TikZ"));
    let loading = load(&mut gui);
    assert!(!gui.shows("TikZ"));
    gui.run(loading);
    assert!(gui.shows("Export all"));
}

#[test]
fn only_a_loaded_model_closes_the_style_editor() {
    let mut gui = Gui::new();
    open_styles(&mut gui);
    let missing = Source::UFO("/nonexistent".into());
    gui.send(Message::Generator(generator::Message::Load(missing)));
    assert!(gui.app.styles.is_open());
    let outdated = load(&mut gui);
    let current = load(&mut gui);
    gui.run(outdated);
    assert!(gui.app.styles.is_open());
    gui.run(current);
    assert!(!gui.app.styles.is_open());
    open_styles(&mut gui);
    gui.send(Message::Styles(styles::Message::Close));
    assert!(!gui.app.styles.is_open());
}

#[test]
fn both_theme_panels_change_the_theme() {
    let mut gui = Gui::new();
    let from_generator = |message| Message::Generator(generator::Message::Theme(message));
    let from_menu = |message| Message::Menu(menu::Message::Theme(message));
    gui.send(from_generator(theme::Message::FontSize(0.1)));
    assert_eq!(gui.app.themes.light.font_size, 0.1);
    gui.send(from_menu(theme::Message::FontSize(0.08)));
    assert_eq!(gui.app.themes.light.font_size, 0.08);
    assert_eq!(gui.app.themes.dark.font_size, 0.08);
    gui.send(from_menu(theme::Message::EditStyles(Set::Vertices)));
    assert!(gui.app.styles.is_open());
}
