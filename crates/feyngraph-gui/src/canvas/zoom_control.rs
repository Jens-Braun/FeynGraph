use iced::{Center, Widget, widget::row};

use super::{MAX_ZOOM, MIN_ZOOM};
use crate::ui;

const LEVELS: [f64; 13] = [20., 25., 33., 50., 67., 75., 100., 125., 150., 200., 300., 400., 500.];
const SLIDER_STEPS: f64 = 200.;
const SPACING: f32 = 6.;

#[derive(Debug, Clone)]
pub enum Message {
    Set(f64),
    Input(String),
    Submit,
}

#[derive(Default)]
pub struct ZoomControl {
    input: Option<String>,
}

impl ZoomControl {
    pub fn update(&mut self, message: Message) -> Option<f64> {
        match message {
            Message::Set(zoom) => {
                self.input = None;
                Some(zoom)
            }
            Message::Input(input) => {
                self.input = Some(input);
                None
            }
            Message::Submit => self.input.take().and_then(|input| parse(&input)),
        }
    }

    pub fn reset(&mut self) { self.input = None; }

    pub fn view(&self, zoom: f64) -> impl Widget<Message> + use<> {
        let percent = (100. * zoom).round();
        let lower = LEVELS.into_iter().rev().find(|level| *level < percent);
        let higher = LEVELS.into_iter().find(|level| *level > percent);
        let set = |level: f64| Message::Set(level / 100.);
        let (min, max) = (MIN_ZOOM.ln(), MAX_ZOOM.ln());
        let text = self.input.clone().unwrap_or_else(|| format!("{percent} %"));
        row![
            ui::button("-").on_press_maybe(lower.map(set)),
            ui::slider(min..=max, zoom.ln(), |value| Message::Set(value.exp())).step((max - min) / SLIDER_STEPS),
            ui::button("+").on_press_maybe(higher.map(set)),
            ui::text_input(text).on_input(Message::Input).on_submit(Message::Submit),
        ]
        .spacing(SPACING)
        .align_y(Center)
    }
}

fn parse(input: &str) -> Option<f64> {
    let percent: f64 = input.trim().trim_end_matches('%').trim_end().parse().ok()?;
    percent.is_finite().then(|| (percent / 100.).clamp(MIN_ZOOM, MAX_ZOOM))
}
