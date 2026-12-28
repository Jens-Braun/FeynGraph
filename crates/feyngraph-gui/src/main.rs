use feyngraph_gui::{app::App, logging};
#[cfg(target_arch = "wasm32")]
use feyngraph_gui::{initial_size, webgl_resolve};

fn main() -> logging::Result {
    logging::init()?;
    #[cfg(target_arch = "wasm32")]
    {
        initial_size::report_initial_size();
        webgl_resolve::disable_resolve_clipping();
    }
    iced::application(App::default, App::update, App::view)
        .title("FeynGraph")
        .decorations(false)
        .exit_on_close_request(false)
        .subscription(App::subscription)
        .run()?;
    Ok(())
}
