use iced::{Point, Vector, keyboard::Modifiers, mouse::Button};

use crate::Gui;

const EMPTY: Point = Point::new(60., 700.);

fn drag_node(gui: &mut Gui, node: usize) -> drawing::Canvas {
    let position = gui.node(node);
    gui.drag(position, position + Vector::new(30., 20.));
    gui.diagram()
}

#[test]
fn every_drag_is_one_step() {
    let mut gui = Gui::with_editor();
    let start = gui.diagram();
    let first = drag_node(&mut gui, 4);
    gui.drag(EMPTY, EMPTY + Vector::new(20., 20.));
    gui.scroll(EMPTY, 1.);
    gui.click(EMPTY);
    let second = drag_node(&mut gui, 5);
    assert!(start != first && first != second);
    gui.press_z(Modifiers::empty());
    assert!(gui.diagram() == second);
    for expected in [&first, &start, &start] {
        gui.undo();
        assert!(gui.diagram() == *expected);
    }
    for expected in [&first, &second, &second] {
        gui.redo();
        assert!(gui.diagram() == *expected);
    }
}

#[test]
fn touch_drags_are_one_step() {
    let mut gui = Gui::with_editor();
    let start = gui.diagram();
    let node = gui.node(5);
    gui.touch(1, node);
    gui.move_finger(1, node + Vector::new(30., 0.));
    gui.move_finger(1, node + Vector::new(50., 0.));
    gui.lift(1, node + Vector::new(50., 0.));
    assert!(gui.diagram() != start);
    gui.undo();
    assert!(gui.diagram() == start);
}

#[test]
fn new_edits_clear_redo() {
    let mut gui = Gui::with_editor();
    let start = gui.diagram();
    drag_node(&mut gui, 4);
    gui.undo();
    let edited = drag_node(&mut gui, 5);
    gui.redo();
    assert!(gui.diagram() == edited);
    gui.undo();
    assert!(gui.diagram() == start);
}

#[test]
fn slider_movement_is_one_step() {
    let mut gui = Gui::with_editor();
    gui.click(gui.path(0, 0.3));
    gui.click_text("«");
    let start = gui.diagram();
    let width = gui.find("Width").unwrap();
    let slider = Point::new(width.x + width.width + 30., width.center_y());
    gui.drag(slider, slider + Vector::new(40., 0.));
    let edited = gui.diagram();
    assert!(edited != start);
    gui.undo();
    assert!(gui.diagram() == start);
    gui.redo();
    assert!(gui.diagram() == edited);
}

#[test]
fn undo_ends_a_drag() {
    let mut gui = Gui::with_editor();
    let start = gui.diagram();
    let node = gui.node(5);
    gui.move_to(node);
    gui.press(Button::Left);
    gui.move_to(node + Vector::new(30., 0.));
    assert!(gui.diagram() != start);
    gui.undo();
    assert!(gui.diagram() == start);
    gui.move_to(node + Vector::new(60., 0.));
    gui.release(Button::Left);
    assert!(gui.diagram() == start);
}
