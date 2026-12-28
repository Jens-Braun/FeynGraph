use std::{
    io::{self, Write},
    panic,
    sync::Once,
};

use ariadne::Source;
use tracing::{Level, Metadata, error, level_filters::LevelFilter, warn};
use tracing_subscriber::fmt::MakeWriter;
use util::parsing::diagnostic::{DiagnosticContainer, DiagnosticContext, Kind};
use wasm_bindgen::prelude::wasm_bindgen;

pub const OUTPUT: &str = "browser console";

pub type Result = iced::Result;

struct Console;

struct Entry(Level);

impl MakeWriter<'_> for Console {
    type Writer = Entry;

    fn make_writer(&self) -> Entry { Entry(Level::INFO) }

    fn make_writer_for(&self, metadata: &Metadata<'_>) -> Entry { Entry(*metadata.level()) }
}

impl Write for Entry {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        let text = String::from_utf8_lossy(buffer);
        let text = text.trim_end();
        match self.0 {
            Level::ERROR => console_error(text),
            Level::WARN => console_warn(text),
            Level::INFO => console_info(text),
            Level::DEBUG | Level::TRACE => console_debug(text),
        }
        Ok(buffer.len())
    }

    fn flush(&mut self) -> io::Result<()> { Ok(()) }
}

pub fn init() -> Result {
    // Workaround: a panic aborts the WASM module and leaves a frozen page, so an overlay offers to reload it.
    static CRASH: Once = Once::new();
    panic::set_hook(Box::new(|info| CRASH.call_once(|| show_crash(&info.to_string()))));
    tracing_subscriber::fmt()
        .with_max_level(LevelFilter::WARN)
        .with_ansi(false)
        .with_level(false)
        .without_time()
        .with_writer(Console)
        .init();
    Ok(())
}

// Workaround: `DiagnosticContainer::emit` prints to stderr, which does not exist in the browser.
pub fn report<T>(result: &DiagnosticContainer<T>) {
    for file in &result.diagnostics {
        let errors = render(file, |kind| *kind == Kind::Error);
        if !errors.is_empty() {
            error!("{}\n{errors}", file.name);
        }
        let warnings = render(file, |kind| *kind != Kind::Error);
        if !warnings.is_empty() {
            warn!("{}\n{warnings}", file.name);
        }
    }
}

fn render(file: &DiagnosticContext, is_included: impl Fn(&Kind) -> bool) -> String {
    let source = Source::from(file.input.as_str());
    let mut text = Vec::new();
    for diagnostic in &file.sink.diagnostics {
        if is_included(&diagnostic.kind())
            && let Err(error) = diagnostic
                .build(&file.name)
                .write((file.name.as_str(), &source), &mut text)
        {
            warn!("Could not write a diagnostic: {error}");
        }
    }
    strip_colors(&String::from_utf8_lossy(&text))
}

// Workaround: the diagnostics contain ANSI colors, which the browser console would print as text.
fn strip_colors(text: &str) -> String {
    let mut parts = text.split("\x1b[");
    let first = parts.next().unwrap_or_default();
    let rest = parts.map(|part| part.split_once('m').map_or(part, |(_, text)| text));
    std::iter::once(first).chain(rest).collect()
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(text: &str);
    #[wasm_bindgen(js_namespace = console, js_name = warn)]
    fn console_warn(text: &str);
    #[wasm_bindgen(js_namespace = console, js_name = info)]
    fn console_info(text: &str);
    #[wasm_bindgen(js_namespace = console, js_name = debug)]
    fn console_debug(text: &str);
}

#[wasm_bindgen(inline_js = r#"
export function show_crash(message) {
    console.error(message);
    const overlay = document.createElement("div");
    overlay.style.cssText = "position: fixed; inset: 0; z-index: 1000; display: flex; flex-direction: column; "
        + "align-items: center; justify-content: center; gap: 16px; padding: 16px; text-align: center; "
        + "font: 16px sans-serif; color: white; background: rgb(0 0 0 / 0.75)";
    const text = document.createElement("div");
    text.textContent = "FeynGraph crashed. Details were printed to the browser console.";
    const button = document.createElement("button");
    button.textContent = "Reload";
    button.style.cssText = "font: inherit; padding: 6px 16px; cursor: pointer";
    button.onclick = () => window.location.reload();
    overlay.append(text, button);
    document.body.append(overlay);
}
"#)]
extern "C" {
    fn show_crash(message: &str);
}
