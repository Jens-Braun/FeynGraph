use drawing::{Segment, Vec2D};
use feyngraph_gui::canvas::{Element, Message};
use iced::{Point, Vector, mouse::Button};

use crate::{Gui, assert_close};

const EMPTY: Point = Point::new(60., 700.);
const AWAY: Point = Point::new(30., 60.);
const EXTERNAL_NODE: usize = 0;
const INTERNAL_NODE: usize = 5;

fn loop_path(gui: &Gui) -> usize {
    let diagram = gui.diagram();
    diagram
        .paths
        .iter()
        .position(|path| path.nodes[0] == path.nodes[1])
        .unwrap()
}

fn path_between_nodes(gui: &Gui) -> usize {
    let diagram = gui.diagram();
    diagram
        .paths
        .iter()
        .position(|path| path.nodes[0] != path.nodes[1])
        .unwrap()
}

fn control_point(gui: &Gui, path: usize, index: usize) -> Point {
    let diagram = gui.diagram();
    let Segment::CubicBezier(first, second, _) = diagram.paths[path].segment else {
        panic!("The path is not a cubic Bézier curve")
    };
    gui.position([first, second][index])
}

fn assert_same_page_position(gui: &Gui, position: Point, expected: Vec2D) {
    assert!((gui.page_position(position) - expected).norm() < 1e-3);
}

#[test]
fn dragging_empty_space_pans() {
    let mut gui = Gui::with_editor();
    let diagram = gui.diagram();
    for button in [Button::Left, Button::Right] {
        let other = if button == Button::Left { Button::Right } else { Button::Left };
        let node = gui.node(EXTERNAL_NODE);
        gui.move_to(EMPTY);
        gui.press(button);
        gui.move_to(EMPTY + Vector::new(50., -20.));
        assert_close(gui.node(EXTERNAL_NODE), node + Vector::new(50., -20.));
        gui.release(other);
        gui.move_to(EMPTY + Vector::new(60., -20.));
        gui.release(button);
        gui.move_to(EMPTY);
        assert_close(gui.node(EXTERNAL_NODE), node + Vector::new(60., -20.));
    }
    assert!(gui.diagram() == diagram);
}

#[test]
fn dragging_moves_nodes_and_labels() {
    let mut gui = Gui::with_editor();
    let offset = Vector::new(30., 20.);
    let node = gui.node(INTERNAL_NODE);
    gui.drag(node, node + offset);
    assert_close(gui.node(INTERNAL_NODE), node + offset);
    assert_eq!(gui.selected(), Some(Element::Node(INTERNAL_NODE)));
    let label = gui.label(2);
    gui.drag(label, label + offset);
    assert_close(gui.label(2), label + offset);
    assert_eq!(gui.selected(), Some(Element::Label(2)));
}

#[test]
fn touch_drags_and_pans() {
    let mut gui = Gui::with_editor();
    let node = gui.node(INTERNAL_NODE);
    let finger = node + Vector::new(10., 11.);
    let offset = Vector::new(30., -20.);
    gui.touch(1, finger);
    gui.move_finger(1, finger + offset);
    gui.lift(1, finger + offset);
    assert_close(gui.node(INTERNAL_NODE), node + offset);

    let diagram = gui.diagram();
    let node = gui.node(INTERNAL_NODE);
    gui.touch(1, EMPTY);
    gui.move_finger(1, EMPTY + offset);
    gui.lift(1, EMPTY + offset);
    assert_close(gui.node(INTERNAL_NODE), node + offset);
    assert!(gui.diagram() == diagram);
}

#[test]
fn pinching_keeps_the_page_under_the_fingers() {
    let mut gui = Gui::with_editor();
    let [first, second] = [EMPTY, EMPTY + Vector::new(80., 0.)];
    let pages = [first, second].map(|finger| gui.page_position(finger));
    let [first_end, second_end] = [Point::new(400., 400.), Point::new(560., 400.)];
    gui.touch(1, first);
    gui.touch(2, second);
    gui.move_finger(1, first_end);
    gui.move_finger(2, second_end);
    assert_same_page_position(&gui, first_end, pages[0]);
    assert_same_page_position(&gui, second_end, pages[1]);

    let node = gui.node(INTERNAL_NODE);
    let offset = Vector::new(-20., 30.);
    gui.lift(1, first_end);
    assert_close(gui.node(INTERNAL_NODE), node);
    gui.move_finger(2, second_end + offset);
    assert_close(gui.node(INTERNAL_NODE), node + offset);
    gui.lose(2, second_end + offset);
    gui.move_finger(2, EMPTY);
    assert_close(gui.node(INTERNAL_NODE), node + offset);
}

#[test]
fn second_finger_does_not_move_elements() {
    let mut gui = Gui::with_editor();
    let diagram = gui.diagram();
    let node = gui.node(INTERNAL_NODE);
    gui.touch(1, node);
    gui.touch(2, node + Vector::new(100., 0.));
    gui.move_finger(2, node + Vector::new(200., 50.));
    gui.move_finger(1, node + Vector::new(-50., 50.));
    gui.lift(2, node);
    gui.lift(1, node);
    assert!(gui.diagram() == diagram);
}

#[test]
fn wheel_zooms_around_the_pointer() {
    let mut gui = Gui::with_editor();
    let pointer = Point::new(300., 300.);
    let page = gui.page_position(pointer);
    let scale = gui.screen().scale;
    gui.scroll(pointer, 3.);
    assert!(gui.screen().scale > 1.3 * scale);
    assert_same_page_position(&gui, pointer, page);
    gui.scroll(pointer, 100.);
    assert!((gui.screen().scale / scale - 5.).abs() < 1e-9);
    gui.scroll(pointer, -200.);
    assert!((gui.screen().scale / scale - 0.2).abs() < 1e-9);
}

#[test]
fn clicking_selects_every_kind_of_element() {
    let mut gui = Gui::with_editor();
    assert_eq!(gui.selected(), None);
    for path in 0..gui.diagram().paths.len() {
        gui.click(gui.path(path, 0.25));
        gui.move_to(AWAY);
        assert_eq!(gui.selected(), Some(Element::Path(path)));
    }
    gui.click(EMPTY);
    assert_eq!(gui.selected(), None);
    gui.click(gui.node(INTERNAL_NODE));
    assert_eq!(gui.selected(), Some(Element::Node(INTERNAL_NODE)));
    gui.click(gui.label(2));
    assert_eq!(gui.selected(), Some(Element::Label(2)));
}

#[test]
fn panning_and_right_clicks_keep_the_selection() {
    let mut gui = Gui::with_editor();
    let selected = Some(Element::Label(2));
    gui.click(gui.label(2));
    gui.drag(EMPTY, EMPTY + Vector::new(40., 0.));
    assert_eq!(gui.selected(), selected);
    let path = gui.path(loop_path(&gui), 0.25);
    gui.drag(path, path + Vector::new(-30., 0.));
    assert_eq!(gui.selected(), selected);
    for position in [EMPTY, gui.node(INTERNAL_NODE)] {
        gui.move_to(position);
        gui.press(Button::Right);
        gui.release(Button::Right);
        assert_eq!(gui.selected(), selected);
    }
}

#[test]
fn small_movements_are_clicks() {
    let mut gui = Gui::with_editor();
    let diagram = gui.diagram();
    let node = gui.node(INTERNAL_NODE);
    gui.drag(node, node + Vector::new(3., 0.));
    assert_eq!(gui.selected(), Some(Element::Node(INTERNAL_NODE)));
    let path = path_between_nodes(&gui);
    let finger = gui.path(path, 0.3);
    gui.touch(1, finger);
    gui.move_finger(1, finger + Vector::new(5., 0.));
    gui.lift(1, finger + Vector::new(5., 0.));
    assert_eq!(gui.selected(), Some(Element::Path(path)));
    assert!(gui.diagram() == diagram);
}

#[test]
fn only_a_tap_with_one_finger_deselects() {
    let mut gui = Gui::with_editor();
    let selected = Some(Element::Node(INTERNAL_NODE));
    gui.click(gui.node(INTERNAL_NODE));
    gui.touch(1, EMPTY);
    gui.lose(1, EMPTY);
    assert_eq!(gui.selected(), selected);
    let second = EMPTY + Vector::new(100., 0.);
    gui.touch(1, EMPTY);
    gui.touch(2, second);
    gui.lift(1, EMPTY);
    gui.lift(2, second);
    assert_eq!(gui.selected(), selected);
    gui.touch(1, EMPTY);
    gui.lift(1, EMPTY);
    assert_eq!(gui.selected(), None);
}

#[test]
fn moving_an_end_of_the_selected_path_keeps_it_selected() {
    let mut gui = Gui::with_editor();
    let path = path_between_nodes(&gui);
    let [_, end] = gui.diagram().paths[path].nodes;
    gui.click(gui.path(path, 0.3));
    let node = gui.node(end);
    gui.drag(node, node + Vector::new(20., 15.));
    assert_close(gui.node(end), node + Vector::new(20., 15.));
    assert_eq!(gui.selected(), Some(Element::Path(path)));
    gui.click(gui.node(end));
    assert_eq!(gui.selected(), Some(Element::Node(end)));
}

#[test]
fn control_points_move_only_while_their_path_is_selected() {
    let mut gui = Gui::with_editor();
    let path = loop_path(&gui);
    let diagram = gui.diagram();
    let [first, second] = [0, 1].map(|index| control_point(&gui, path, index));
    let offset = Vector::new(30., -20.);
    gui.click(first);
    assert_ne!(gui.selected(), Some(Element::Path(path)));
    gui.drag(first, first + offset);
    assert!(gui.diagram() == diagram);
    gui.send_canvas(Message::Fit);

    gui.click(gui.path(path, 0.25));
    gui.drag(first, first + offset);
    assert_close(control_point(&gui, path, 0), first + offset);
    assert_close(control_point(&gui, path, 1), second);
    gui.touch(1, second);
    gui.move_finger(1, second + offset);
    gui.lift(1, second + offset);
    assert_close(control_point(&gui, path, 1), second + offset);
    assert_eq!(gui.selected(), Some(Element::Path(path)));
    assert!(gui.diagram().nodes == diagram.nodes);
}

#[test]
fn nodes_snap_to_near_and_free_grid_points() {
    let mut gui = Gui::with_editor();
    let start = gui.diagram().nodes[INTERNAL_NODE];
    let grid = Vec2D {
        x: 0.5 * (2. * start.x).round() + 0.5,
        y: 0.5 * (2. * start.y).round(),
    };
    let near = grid + Vec2D { x: 0.03, y: 0.02 };
    let drop = |gui: &mut Gui, node: usize, target: Vec2D, expected: Vec2D| {
        let detour = target + Vec2D { x: 0.25, y: 0.25 };
        for target in [detour, target] {
            gui.drag(gui.node(node), gui.position(target));
        }
        let result = gui.diagram().nodes[node];
        assert!((result - expected).norm() < 1e-3, "{result:?} instead of {expected:?}");
    };
    drop(&mut gui, INTERNAL_NODE, near, near);

    gui.send_canvas(Message::SnapToGrid(true));
    for (x, y, snaps) in [
        (0.03, 0.02, true),
        (-0.03, 0.03, true),
        (0.099, 0., true),
        (0.101, 0., false),
        (0.08, 0.08, false),
        (0.25, 0.25, false),
    ] {
        let target = grid + Vec2D { x, y };
        drop(&mut gui, INTERNAL_NODE, target, if snaps { grid } else { target });
    }

    drop(&mut gui, INTERNAL_NODE, near, grid);
    let occupied = grid + Vec2D { x: 0.02, y: 0. };
    drop(&mut gui, EXTERNAL_NODE, occupied, occupied);

    let free = grid + Vec2D { x: 1., y: 0. };
    drop(&mut gui, EXTERNAL_NODE, free, free);
    gui.send_canvas(Message::ShowGrid(false));
    drop(&mut gui, INTERNAL_NODE, near, near);
}
