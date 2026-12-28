use drawing::Color;
use iced::{Theme, widget::canvas::Cache};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Themes {
    pub light: drawing::Theme,
    pub dark: drawing::Theme,
}

impl Default for Themes {
    fn default() -> Self {
        Self {
            light: drawing_theme(&Theme::Light),
            dark: drawing_theme(&Theme::Dark),
        }
    }
}

impl Themes {
    pub fn active(&self, theme: &Theme) -> &drawing::Theme {
        if theme.palette().is_dark { &self.dark } else { &self.light }
    }

    pub fn edit(&mut self, edit: impl Fn(&mut drawing::Theme)) {
        edit(&mut self.light);
        edit(&mut self.dark);
    }
}

#[derive(Default)]
pub struct Caches {
    light: Cache,
    dark: Cache,
}

impl Caches {
    pub fn active(&self, theme: &Theme) -> &Cache { if theme.palette().is_dark { &self.dark } else { &self.light } }

    pub fn clear(&self) {
        self.light.clear();
        self.dark.clear();
    }
}

fn drawing_theme(theme: &Theme) -> drawing::Theme {
    let base = theme.palette().background.base;
    drawing::Theme {
        foreground: from_iced(base.text),
        background: from_iced(base.color),
        ..Default::default()
    }
}

fn from_iced(color: iced::Color) -> Color {
    let [r, g, b, _] = color.into_rgba8();
    Color::from_rgb(r, g, b)
}
