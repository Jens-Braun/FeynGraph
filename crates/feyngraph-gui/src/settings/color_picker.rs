use drawing::Color;
use iced::{
    Point, Rectangle, Renderer, Theme, Widget,
    mouse::{self, Button, Cursor},
    touch::{self, Finger},
    widget::{
        canvas::{self, Action, Event, Frame, Geometry, Path, Stroke, gradient::Linear},
        column, row,
    },
};

use super::{SPACING, field};
use crate::{canvas::backend::into_color, ui};

const AREA_HEIGHT: f32 = 120.;
const HUE_HEIGHT: f32 = 16.;
const HANDLE_RADIUS: f32 = 6.;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HSVColor {
    hue: f32,
    saturation: f32,
    value: f32,
}

impl From<HSVColor> for Color {
    fn from(HSVColor { hue, saturation, value }: HSVColor) -> Self {
        let channel = |n: f32| {
            let k = (n + hue / 60.) % 6.;
            let v = value * (1. - saturation * k.min(4. - k).clamp(0., 1.));
            (255. * v).round() as u8
        };
        Self::from_rgb(channel(5.), channel(3.), channel(1.))
    }
}

impl From<Color> for HSVColor {
    fn from(color: Color) -> Self {
        let [r, g, b] = [color.r, color.g, color.b].map(|channel| f32::from(channel) / 255.);
        let max = r.max(g).max(b);
        let range = max - r.min(g).min(b);
        let sector = if range == 0. {
            0.
        } else if max == r {
            ((g - b) / range).rem_euclid(6.)
        } else if max == g {
            (b - r) / range + 2.
        } else {
            (r - g) / range + 4.
        };
        Self {
            hue: 60. * sector,
            saturation: if max == 0. { 0. } else { range / max },
            value: max,
        }
    }
}

#[derive(Debug, Clone)]
pub enum Message {
    Toggle,
    Pick(HSVColor),
    Input(String),
    Submit,
    Automatic,
}

#[derive(Default)]
pub struct ColorPicker {
    open: bool,
    // Workaround: RGB loses the hue of gray colors, so the picked HSV color is kept.
    hsv: Option<HSVColor>,
    input: Option<String>,
}

impl ColorPicker {
    pub fn reset(&mut self) { self.input = None; }

    pub fn update(&mut self, message: Message, color: &mut Color) {
        match message {
            Message::Toggle => self.open = !self.open,
            Message::Pick(hsv) => {
                self.hsv = Some(hsv);
                self.input = None;
                *color = hsv.into();
            }
            Message::Input(input) => {
                if let Some(new_color) = parse(&input) {
                    *color = new_color;
                }
                self.input = Some(input);
            }
            Message::Submit => self.input = None,
            Message::Automatic => {
                self.input = None;
                *color = Color::default();
            }
        }
    }

    pub fn view<'a>(&self, name: &'a str, color: Color, allow_automatic: bool) -> impl Widget<Message> + use<'a> {
        // Workaround: `drawing::Color` has no automatic value, so its default, black, stands for it.
        let is_automatic = allow_automatic && color == Color::default();
        let swatch = (!is_automatic).then(|| into_color(color));
        let text = self.input.clone().unwrap_or_else(|| {
            if is_automatic {
                "Automatic".to_owned()
            } else {
                format!("#{:02X}{:02X}{:02X}", color.r, color.g, color.b)
            }
        });
        let hsv = self
            .hsv
            .filter(|hsv| Color::from(*hsv) == color)
            .unwrap_or_else(|| color.into());
        let area = |component, height| ui::canvas(Area { hsv, component }).height(height);
        let picker = self.open.then(|| {
            column![
                area(Component::SaturationValue, AREA_HEIGHT),
                area(Component::Hue, HUE_HEIGHT)
            ]
            .spacing(SPACING)
        });
        column![
            field(
                name,
                row![
                    ui::swatch(swatch).on_press(Message::Toggle),
                    ui::text_field(text).on_input(Message::Input).on_submit(Message::Submit),
                    allow_automatic.then(|| {
                        ui::text_button("Auto").on_press_maybe((!is_automatic).then_some(Message::Automatic))
                    }),
                ]
                .spacing(SPACING)
            ),
            picker,
        ]
        .spacing(SPACING)
    }
}

fn parse(input: &str) -> Option<Color> {
    let digits = input.trim().trim_start_matches('#');
    if digits.len() != 6 || !digits.bytes().all(|digit| digit.is_ascii_hexdigit()) {
        return None;
    }
    let [_, r, g, b] = u32::from_str_radix(digits, 16).ok()?.to_be_bytes();
    Some(Color::from_rgb(r, g, b))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Component {
    SaturationValue,
    Hue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pointer {
    Mouse,
    Finger(Finger),
}

struct Area {
    hsv: HSVColor,
    component: Component,
}

impl Area {
    fn pick(&self, pos: Point, bounds: Rectangle) -> Action<Message> {
        let x = (pos.x / bounds.width).clamp(0., 1.);
        let y = (pos.y / bounds.height).clamp(0., 1.);
        let hsv = match self.component {
            Component::SaturationValue => HSVColor {
                saturation: x,
                value: 1. - y,
                ..self.hsv
            },
            Component::Hue => HSVColor { hue: 360. * x, ..self.hsv },
        };
        Action::publish(Message::Pick(hsv)).and_capture()
    }

    fn handle(&self, bounds: Rectangle) -> Point {
        let (x, y) = match self.component {
            Component::SaturationValue => (self.hsv.saturation, 1. - self.hsv.value),
            Component::Hue => (self.hsv.hue / 360., 0.5),
        };
        Point::new(
            (x * bounds.width).clamp(HANDLE_RADIUS, bounds.width - HANDLE_RADIUS),
            (y * bounds.height).clamp(HANDLE_RADIUS, bounds.height - HANDLE_RADIUS),
        )
    }
}

impl canvas::Program<Message> for Area {
    type State = Option<Pointer>;

    fn update(
        &self,
        state: &mut Option<Pointer>,
        event: &Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<Action<Message>> {
        match event {
            Event::Mouse(mouse::Event::ButtonPressed(Button::Left)) => {
                let pos = cursor.position_in(bounds)?;
                *state = Some(Pointer::Mouse);
                Some(self.pick(pos, bounds))
            }
            Event::Touch(touch::Event::FingerPressed { id, .. }) => {
                let pos = cursor.position_in(bounds)?;
                *state = Some(Pointer::Finger(*id));
                Some(self.pick(pos, bounds))
            }
            Event::Mouse(mouse::Event::CursorMoved { .. }) if *state == Some(Pointer::Mouse) => {
                Some(self.pick(cursor.observe().position_from(bounds.position())?, bounds))
            }
            Event::Touch(touch::Event::FingerMoved { id, .. }) if *state == Some(Pointer::Finger(*id)) => {
                Some(self.pick(cursor.observe().position_from(bounds.position())?, bounds))
            }
            Event::Mouse(mouse::Event::ButtonReleased(Button::Left)) if *state == Some(Pointer::Mouse) => {
                *state = None;
                Some(Action::capture())
            }
            Event::Touch(touch::Event::FingerLifted { id, .. } | touch::Event::FingerLost { id, .. })
                if *state == Some(Pointer::Finger(*id)) =>
            {
                *state = None;
                Some(Action::capture())
            }
            _ => None,
        }
    }

    fn draw(
        &self,
        _state: &Option<Pointer>,
        renderer: &Renderer,
        _theme: &Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let mut frame = Frame::new(renderer, bounds.size());
        let area = Path::rectangle(Point::ORIGIN, bounds.size());
        let right = Point::new(bounds.width, 0.);
        let bottom = Point::new(0., bounds.height);
        let hue = |hue: f32| into_color(HSVColor { hue, saturation: 1., value: 1. }.into());
        match self.component {
            Component::SaturationValue => {
                let (white, black) = (iced::Color::WHITE, iced::Color::BLACK);
                let saturation = Linear::new(Point::ORIGIN, right)
                    .add_stop(0., white)
                    .add_stop(1., hue(self.hsv.hue));
                let value = Linear::new(Point::ORIGIN, bottom)
                    .add_stop(0., black.scale_alpha(0.))
                    .add_stop(1., black);
                frame.fill(&area, saturation);
                frame.fill(&area, value);
            }
            Component::Hue => {
                let hues = (0..=6).fold(Linear::new(Point::ORIGIN, right), |gradient, i| {
                    gradient.add_stop(i as f32 / 6., hue(60. * i as f32))
                });
                frame.fill(&area, hues);
            }
        }
        let handle = Path::circle(self.handle(bounds), HANDLE_RADIUS);
        for (color, width) in [(iced::Color::BLACK, 3.), (iced::Color::WHITE, 1.5)] {
            frame.stroke(&handle, Stroke::default().with_color(color).with_width(width));
        }
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(&self, _state: &Option<Pointer>, bounds: Rectangle, cursor: Cursor) -> mouse::Interaction {
        if cursor.is_over(bounds) {
            mouse::Interaction::Crosshair
        } else {
            mouse::Interaction::default()
        }
    }
}
