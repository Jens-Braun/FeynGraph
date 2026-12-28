use tracing::{level_filters::LevelFilter, warn};
use tracing_subscriber::EnvFilter;
use util::parsing::diagnostic::DiagnosticContainer;

pub const OUTPUT: &str = "terminal";

pub type Result = color_eyre::Result<()>;

pub fn init() -> Result {
    color_eyre::install()?;
    let filter = EnvFilter::builder()
        .with_default_directive(LevelFilter::WARN.into())
        .from_env_lossy();
    tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .init();
    Ok(())
}

pub fn report<T>(result: &DiagnosticContainer<T>) {
    if let Err(error) = result.emit() {
        warn!("Could not print the diagnostics: {error}");
    }
}
