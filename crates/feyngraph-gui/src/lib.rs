pub mod app;
pub mod canvas;
mod clipboard;
mod closing;
pub mod editor;
mod files;
pub mod gallery;
pub mod generator;
mod history;
#[cfg(target_arch = "wasm32")]
pub mod initial_size;
pub mod logging;
pub mod menu;
pub mod settings;
pub mod styles;
pub mod theme;
mod ui;
#[cfg(target_arch = "wasm32")]
pub mod webgl_resolve;
pub mod window;
