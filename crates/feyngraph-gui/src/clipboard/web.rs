use iced::Task;
use wasm_bindgen::prelude::{JsValue, wasm_bindgen};

// Workaround: `iced` has no clipboard support on WASM, `iced::clipboard::write` always fails there.
pub fn copy(content: String) -> Task<Result<(), String>> {
    Task::future(async move { write(&content).await.map_err(|error| format!("{error:?}")) })
}

#[wasm_bindgen(inline_js = r#"
export async function write(content) {
    if (!navigator.clipboard) {
        throw new Error("The clipboard is only available over HTTPS or on localhost");
    }
    await navigator.clipboard.writeText(content);
}
"#)]
extern "C" {
    #[wasm_bindgen(catch)]
    async fn write(content: &str) -> Result<(), JsValue>;
}
