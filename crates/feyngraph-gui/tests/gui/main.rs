use std::time::Duration;

use drawing::Vec2D;
use feyngraph_gui::{
    app::{App, Message},
    canvas::{self, Element, backend::label_bounds},
    editor::{self, Editor},
    gallery, settings,
    window::BAR_HEIGHT,
};
use iced::{
    Event, Point, Rectangle, Renderer, Size, Task,
    advanced::{
        renderer,
        subscription::{self, into_recipes},
        widget::{
            Operation,
            operation::{Outcome, black_box},
        },
    },
    event::Status,
    futures::{executor::block_on_stream, stream},
    keyboard::{self, Modifiers},
    mouse::{self, Button, Cursor, ScrollDelta},
    time::Instant,
    touch::{self, Finger},
    window,
};
use iced_test::{
    Selector,
    core::{shell, window::Headless as HeadlessWindow},
    runtime::{Action, UserInterface, task::into_stream, user_interface::Cache},
    simulator::{press_key, typewrite},
};

mod canvas_input;
mod gallery_view;
mod operations;
mod undo;

const SIZE: Size = Size::new(1300., 900.);
const LOOP_DIAGRAM: usize = 20;

struct Gui {
    app: App,
    renderer: Renderer,
    cache: Cache,
    cursor: Cursor,
    now: Instant,
}

impl Gui {
    fn new() -> Self {
        Self {
            app: App::default(),
            renderer: Renderer::new(renderer::Settings::default()),
            cache: Cache::default(),
            cursor: Cursor::Unavailable,
            now: Instant::now(),
        }
    }

    fn with_process(incoming: &str, outgoing: &str, loops: usize) -> Self {
        let mut gui = Self::new();
        gui.type_into("Incoming", incoming);
        gui.type_into("Outgoing", outgoing);
        for _ in 0..loops {
            gui.click_text("+");
        }
        gui
    }

    fn with_editor() -> Self {
        let mut gui = Self::with_process("g g", "u u~", 1);
        gui.click_text("Generate");
        gui.send(Message::Gallery(gallery::Message::Show(LOOP_DIAGRAM)));
        gui.send(Message::Gallery(gallery::Message::Open(LOOP_DIAGRAM)));
        for _ in 0..2 {
            gui.send(Message::Editor(editor::Message::Settings(settings::Message::Toggle)));
        }
        gui
    }

    fn send(&mut self, message: Message) {
        let task = self.app.update(message);
        self.run(task);
    }

    fn send_canvas(&mut self, message: canvas::Message) {
        self.send(Message::Editor(editor::Message::Canvas(message)));
    }

    fn run(&mut self, task: Task<Message>) {
        for action in into_stream(task).into_iter().flat_map(block_on_stream) {
            match action {
                Action::Output(message) => self.send(message),
                Action::Widget(operation) => self.operate(operation),
                _ => {}
            }
        }
    }

    fn operate(&mut self, operation: Box<dyn Operation>) {
        let mut next = Some(operation);
        while let Some(mut operation) = next.take() {
            self.visit(&mut *operation);
            if let Outcome::Chain(operation) = operation.finish() {
                next = Some(operation);
            }
        }
    }

    fn visit(&mut self, operation: &mut dyn Operation) {
        let cache = std::mem::take(&mut self.cache);
        let mut interface = UserInterface::build(self.app.view(), SIZE, cache, &mut self.renderer);
        interface.operate(&self.renderer, operation);
        self.cache = interface.into_cache();
    }

    fn input(&mut self, event: Event) {
        self.process(event);
        loop {
            self.now += Duration::from_secs(1);
            if !self.process(Event::Window(window::Event::RedrawRequested(self.now))) {
                break;
            }
        }
    }

    fn process(&mut self, event: Event) -> bool {
        let mut bus = shell::Bus::new();
        let cache = std::mem::take(&mut self.cache);
        let mut interface = UserInterface::build(self.app.view(), SIZE, cache, &mut self.renderer);
        let (_, statuses) = interface.update(
            &HeadlessWindow,
            &shell::Waker::noop(),
            std::slice::from_ref(&event),
            self.cursor,
            &mut self.renderer,
            &mut bus,
        );
        self.cache = interface.into_cache();
        let mut messages: Vec<_> = bus.drain().map(|(message, _)| message).collect();
        messages.extend(self.subscribed(&event, statuses[0]));
        let has_messages = !messages.is_empty();
        for message in messages {
            self.send(message);
        }
        has_messages
    }

    fn subscribed(&self, event: &Event, status: Status) -> Vec<Message> {
        let event = subscription::Event::Interaction {
            window: window::Id::unique(),
            event: event.clone(),
            status,
        };
        into_recipes(self.app.subscription())
            .into_iter()
            .flat_map(|recipe| block_on_stream(recipe.stream(Box::pin(stream::iter([event.clone()])))))
            .collect()
    }

    fn find(&mut self, text: &str) -> Option<Rectangle> {
        let mut operation = Selector::find(text);
        self.visit(&mut black_box(&mut operation));
        match operation.finish() {
            Outcome::Some(target) => target?.visible_bounds(),
            _ => None,
        }
    }

    fn shows(&mut self, text: &str) -> bool { self.find(text).is_some() }

    fn move_to(&mut self, position: Point) {
        self.cursor = Cursor::Available(position);
        self.input(Event::Mouse(mouse::Event::CursorMoved { position }));
    }

    fn press(&mut self, button: Button) { self.input(Event::Mouse(mouse::Event::ButtonPressed(button))); }

    fn release(&mut self, button: Button) { self.input(Event::Mouse(mouse::Event::ButtonReleased(button))); }

    fn click(&mut self, position: Point) {
        self.move_to(position);
        self.press(Button::Left);
        self.release(Button::Left);
    }

    fn click_text(&mut self, text: &str) {
        let bounds = self.find(text).unwrap_or_else(|| panic!("`{text}` is not visible"));
        self.click(bounds.center());
    }

    fn drag(&mut self, from: Point, to: Point) {
        self.move_to(from);
        self.press(Button::Left);
        self.move_to(from + (to - from) * 0.5);
        self.move_to(to);
        self.release(Button::Left);
    }

    fn scroll(&mut self, position: Point, lines: f32) {
        self.move_to(position);
        self.input(Event::Mouse(mouse::Event::WheelScrolled {
            delta: ScrollDelta::Lines { x: 0., y: lines },
        }));
    }

    fn touch(&mut self, finger: u64, position: Point) {
        self.cursor = Cursor::Available(position);
        self.input(Event::Touch(touch::Event::FingerPressed { id: Finger(finger), position }));
    }

    fn move_finger(&mut self, finger: u64, position: Point) {
        self.cursor = Cursor::Available(position);
        self.input(Event::Touch(touch::Event::FingerMoved { id: Finger(finger), position }));
    }

    fn lift(&mut self, finger: u64, position: Point) {
        self.input(Event::Touch(touch::Event::FingerLifted { id: Finger(finger), position }));
    }

    fn lose(&mut self, finger: u64, position: Point) {
        self.input(Event::Touch(touch::Event::FingerLost { id: Finger(finger), position }));
    }

    fn type_into(&mut self, label: &str, text: &str) {
        let label = self.find(label).unwrap();
        self.click(Point::new(label.x + label.width + 20., label.center_y()));
        for event in typewrite(text) {
            self.input(event);
        }
    }

    fn press_z(&mut self, modifiers: Modifiers) {
        let mut event = press_key(keyboard::Key::Character("z".into()), None);
        if let Event::Keyboard(keyboard::Event::KeyPressed { modifiers: pressed, .. }) = &mut event {
            *pressed = modifiers;
        }
        self.input(event);
    }

    fn undo(&mut self) { self.press_z(Modifiers::COMMAND); }

    fn redo(&mut self) { self.press_z(Modifiers::COMMAND | Modifiers::SHIFT); }

    fn editor(&self) -> &Editor { self.app.editor.as_ref().unwrap() }

    fn diagram(&self) -> drawing::Canvas { self.editor().diagram.clone() }

    fn selected(&self) -> Option<Element> { self.editor().canvas.selected() }

    fn screen(&self) -> drawing::Transform {
        let size = Size::new(SIZE.width, SIZE.height - BAR_HEIGHT);
        let screen = self.editor().canvas.screen(size, &self.app.themes.light);
        screen.translate(Vec2D { x: 0., y: BAR_HEIGHT.into() })
    }

    fn page_position(&self, position: Point) -> Vec2D {
        self.screen().invert(Vec2D {
            x: position.x.into(),
            y: position.y.into(),
        })
    }

    fn position(&self, pos: Vec2D) -> Point {
        let Vec2D { x, y } = self.screen().apply(self.editor().canvas.layout.apply(pos));
        Point::new(x as f32, y as f32)
    }

    fn node(&self, node: usize) -> Point { self.position(self.editor().diagram.nodes[node]) }

    fn path(&self, path: usize, t: f64) -> Point { self.position(self.editor().diagram.paths[path].eval(t)) }

    fn label(&self, label: usize) -> Point {
        let Editor { diagram, canvas, .. } = self.editor();
        let label = &diagram.labels[label];
        let center = label_bounds(label, &self.app.themes.light).center();
        let center = Vec2D {
            x: center.x.into(),
            y: center.y.into(),
        };
        let Vec2D { x, y } = self
            .screen()
            .apply(diagram.label_position(label, &canvas.layout) + center);
        Point::new(x as f32, y as f32)
    }
}

fn assert_close(a: Point, b: Point) {
    assert!(a.distance(b) < 0.1, "{a:?} is not close to {b:?}");
}
