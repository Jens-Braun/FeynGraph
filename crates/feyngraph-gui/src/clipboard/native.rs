use iced::{Task, clipboard};

pub fn copy(content: String) -> Task<Result<(), String>> {
    clipboard::write(content).map(|result| result.map_err(|error| format!("{error:?}")))
}
