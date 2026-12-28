use std::ops::RangeInclusive;

use decoration::{DecorationSettings, Place, decoration_at};
use drawing::{DecorationPos, Theme};
use iced::{
    Center, Fill, Widget,
    widget::{column, row},
};
use path::PathSettings;

use crate::{
    canvas::{self, Canvas, Element},
    ui,
};

pub mod color_picker;
pub mod decoration;
mod label;
mod path;
pub mod style;

const NAME_WIDTH: f32 = 104.;
const VALUE_WIDTH: f32 = 52.;
const SPACING: f32 = 8.;

#[derive(Debug, Clone)]
pub enum Message {
    Toggle,
    Node(decoration::Message),
    Label(label::Message),
    Path(path::Message),
}

#[derive(Default)]
pub struct Settings {
    open: Option<bool>,
    node: DecorationSettings,
    path: PathSettings,
}

impl Settings {
    pub fn select(&mut self, selected: Option<Element>) {
        let open = self.open.or(selected.map(|_| true));
        *self = Self { open, ..Self::default() };
    }

    pub fn reset(&mut self) {
        self.node.reset();
        self.path.reset();
    }

    pub fn update(
        &mut self,
        message: Message,
        selected: Option<Element>,
        diagram: &mut drawing::Canvas,
        theme: &Theme,
    ) -> Option<canvas::Message> {
        match (message, selected) {
            (Message::Toggle, _) => self.open = Some(!self.is_open()),
            (Message::Node(message), Some(Element::Node(node))) => {
                self.node.update_at(message, DecorationPos::Node(node), diagram, theme);
            }
            (Message::Label(message), Some(Element::Label(label))) => {
                return label::update(message, &mut diagram.labels[label]);
            }
            (Message::Path(message), Some(Element::Path(path))) => self.path.update(message, path, diagram, theme),
            _ => {}
        }
        None
    }

    pub fn view<'a>(
        &'a self,
        canvas: &'a Canvas,
        diagram: &'a drawing::Canvas,
        theme: &'a Theme,
    ) -> iced::Element<'a, Message> {
        if !self.is_open() {
            return ui::panel_button(ui::text("«")).on_press(Message::Toggle).boxed();
        }
        let (title, content) = match canvas.selected() {
            Some(Element::Node(node)) => {
                let decoration = decoration_at(diagram, DecorationPos::Node(node));
                let content = self.node.view(decoration, Place::Node);
                ("Node", content.map(Message::Node).boxed())
            }
            Some(Element::Label(label)) => {
                let content = label::view(&diagram.labels[label], canvas.is_attaching());
                ("Label", content.map(Message::Label).boxed())
            }
            Some(Element::Path(path)) => ("Path", self.path.view(path, diagram, theme).map(Message::Path).boxed()),
            Some(Element::ControlPoint { .. }) | None => {
                ("Settings", ui::text("Select an element to edit it.").width(Fill).boxed())
            }
        };
        let header = ui::panel_header(title, "»", Message::Toggle);
        ui::settings_panel(column![header, ui::scrollable(content)].spacing(SPACING)).boxed()
    }

    fn is_open(&self) -> bool { self.open.unwrap_or(false) }
}

pub fn field<'a, Message: 'a>(name: &'a str, control: impl Widget<Message> + 'a) -> impl Widget<Message> + 'a {
    row![ui::text(name).width(NAME_WIDTH), control]
        .spacing(SPACING)
        .align_y(Center)
}

pub fn number<'a, Message: Clone + 'a>(
    name: &'a str,
    range: RangeInclusive<f64>,
    step: f64,
    value: f64,
    text: String,
    on_change: impl Fn(f64) -> Message + 'a,
) -> impl Widget<Message> + 'a {
    let slider = ui::slider(range, value, on_change).step(step).width(Fill);
    let value = ui::text(text).width(VALUE_WIDTH).align_x(iced::Right);
    field(name, row![slider, value].spacing(SPACING).align_y(Center))
}

pub fn percent(value: f64) -> String { format!("{:.1} %", 100. * value) }

fn degrees(angle: f64) -> String { format!("{:.0}°", angle.to_degrees()) }
