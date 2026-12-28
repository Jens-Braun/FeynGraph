pub mod canvas;

mod badge;
mod button;
mod button_row;
mod checkbox;
mod dialog;
mod group;
mod icon;
mod panel;
mod pick_list;
mod popover;
mod scrollable;
mod section;
mod slider;
mod swatch;
mod text;
mod text_input;
mod tile;
mod window;

pub use badge::badge;
pub use button::{button, icon_button, text_button};
pub use button_row::button_row;
pub use canvas::canvas;
pub use checkbox::checkbox;
pub use dialog::dialog;
pub use group::{GROUP_PADDING, group};
use iced::{Color, Theme};
pub use icon::{Icon, icon};
pub use panel::{grouped_panel, overlay_panel, panel, panel_button, panel_header, settings_panel, side_panel};
pub use pick_list::pick_list;
pub use popover::popover;
pub use scrollable::scrollable;
pub use section::section_header;
pub use slider::slider;
pub use swatch::swatch;
pub use text::{text, wrapped_text};
pub use text_input::{list_field, text_field, text_input};
pub use tile::{list_item, tile};
pub use window::window_outline;

const TEXT_SIZE: f32 = 14.;
const BORDER_RADIUS: f32 = 8.;

fn outline(theme: &Theme) -> Color { overlay(theme, 0.1) }

fn overlay(theme: &Theme, opacity: f32) -> Color { theme.palette().background.base.text.scale_alpha(opacity) }
