use iced::{Point, Vector};

use crate::Gui;

const TILE: Point = Point::new(900., 600.);

fn generated() -> Gui {
    let mut gui = Gui::with_process("g g", "u u~", 1);
    gui.click_text("Generate");
    gui
}

fn edit_first_diagram(gui: &mut Gui) -> drawing::Canvas {
    gui.click_text("D0");
    let node = gui.node(4);
    gui.drag(node, node + Vector::new(30., 20.));
    let edited = gui.diagram();
    gui.click_text("Gallery");
    edited
}

#[test]
fn process_input_leads_to_diagrams() {
    let mut gui = Gui::new();
    assert!(gui.shows("Choose a process and generate its diagrams."));
    gui.type_into("Incoming", "g g");
    gui.type_into("Outgoing", "ux");
    assert!(gui.shows("Unknown particle"));
    gui.click_text("Generate");
    assert_eq!(gui.app.gallery.n_diagrams(), None);

    let mut gui = Gui::with_process("g g", "u u~", 0);
    gui.click_text("Generate");
    assert!(gui.shows("3 diagrams") && gui.shows("D2") && !gui.shows("D3"));
    gui.click_text("+");
    gui.click_text("Generate");
    assert!(gui.shows("595 diagrams") && gui.shows("D3"));
}

#[test]
fn scrolling_does_not_open_a_diagram() {
    let mut gui = generated();
    gui.scroll(TILE, -20.);
    assert!(!gui.shows("D0"));
    gui.scroll(TILE, 100.);
    assert!(gui.shows("D0"));
    gui.touch(1, TILE);
    gui.move_finger(1, TILE - Vector::new(0., 40.));
    gui.move_finger(1, TILE - Vector::new(0., 500.));
    gui.lift(1, TILE - Vector::new(0., 500.));
    assert!(!gui.shows("D0"));
    assert!(gui.app.editor.is_none());
}

#[test]
fn closing_a_diagram_restores_the_scroll_position() {
    let mut gui = generated();
    gui.scroll(TILE, -20.);
    gui.touch(1, TILE);
    gui.lift(1, TILE + Vector::new(2., 1.));
    let name = format!("D{}", gui.editor().index);
    gui.click_text("Gallery");
    assert!(gui.app.editor.is_none());
    assert_eq!(gui.app.gallery.edited(), 0);
    assert!(gui.find(&name).is_some_and(|name| (name.y - TILE.y).abs() < 250.));
}

#[test]
fn edited_diagrams_keep_their_history() {
    let mut gui = generated();
    let edited = edit_first_diagram(&mut gui);
    assert_eq!(gui.app.gallery.edited(), 1);
    gui.click_text("edited");
    assert!(gui.diagram() == edited);
    gui.undo();
    assert!(gui.diagram() != edited);
    gui.click_text("Gallery");
    assert!(!gui.shows("edited"));
}

#[test]
fn generating_asks_before_discarding_edits() {
    let mut gui = generated();
    edit_first_diagram(&mut gui);
    gui.click_text("Generate");
    gui.click_text("Keep");
    assert_eq!(gui.app.gallery.edited(), 1);
    gui.click_text("Generate");
    assert!(gui.shows("This discards your edits of 1 diagram."));
    gui.click_text("Discard and generate");
    assert_eq!(gui.app.gallery.edited(), 0);
    assert_eq!(gui.app.gallery.n_diagrams(), Some(595));
}
