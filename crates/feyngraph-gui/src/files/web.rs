use std::path::{Path, PathBuf};

use iced::Task;
use qgraf::QGRAFModel;
use rfd::{AsyncFileDialog, FileHandle};
use ufo::UFOModel;
use util::{HashMap, parsing::diagnostic::DiagnosticContainer};
use wasm_bindgen::prelude::wasm_bindgen;

pub const HAS_SAVE_DIALOG: bool = false;
const INIT: &str = "__init__.py";

pub type UFOSource = HashMap<String, String>;

#[derive(Debug, Clone)]
pub struct QGRAFSource {
    name: String,
    content: String,
}

// Workaround: `rfd` cannot pick folders on WASM, so the user selects the files of the model instead.
pub fn open_ufo(title: &str) -> Task<UFOSource> {
    let files = AsyncFileDialog::new()
        .set_title(format!("{title}: select all `.py` files"))
        .add_filter("Python", &["py"])
        .pick_files();
    Task::future(async move {
        let mut source = HashMap::default();
        for file in files.await? {
            source.insert(file.file_name(), read(&file).await);
        }
        Some(source)
    })
    .and_then(Task::done)
}

pub fn open_qgraf(title: &str) -> Task<QGRAFSource> {
    let file = AsyncFileDialog::new().set_title(title).pick_file();
    Task::future(async move {
        let file = file.await?;
        Some(QGRAFSource {
            name: file.file_name(),
            content: read(&file).await,
        })
    })
    .and_then(Task::done)
}

pub fn open_folder(_title: &str) -> Task<PathBuf> { Task::none() }

pub fn open_text(title: &str, format: &str, extension: &str) -> Task<Result<String, String>> {
    let file = AsyncFileDialog::new()
        .set_title(title)
        .add_filter(format, &[extension])
        .pick_file();
    Task::future(async move { Some(Ok(read(&file.await?).await)) }).and_then(Task::done)
}

pub fn read_ufo(source: &UFOSource) -> Result<(String, DiagnosticContainer<UFOModel>), String> {
    if !source.contains_key(INIT) {
        return Err(format!("Select all `.py` files of the model, including `{INIT}`."));
    }
    let model = UFOModel::read_files(source).map_err(|error| error.to_string())?;
    Ok(("UFO".to_owned(), model))
}

pub fn read_qgraf(source: &QGRAFSource) -> Result<(String, DiagnosticContainer<QGRAFModel>), String> {
    Ok((source.name.clone(), QGRAFModel::read_str(&source.name, &source.content)))
}

pub fn select_target(
    _title: &str,
    _format: &str,
    _extension: &str,
    name: &str,
    _directory: Option<&Path>,
) -> Task<Option<PathBuf>> {
    Task::done(Some(name.into()))
}

// Workaround: `rfd` shows an extra dialog with a download link on WASM, so the download is started directly.
pub fn write(file: PathBuf, content: String) -> Task<Result<(), String>> {
    download(&file.to_string_lossy(), &content);
    Task::done(Ok(()))
}

async fn read(file: &FileHandle) -> String { String::from_utf8_lossy(&file.read().await).into_owned() }

#[wasm_bindgen(inline_js = r#"
export function download(name, content) {
    const url = URL.createObjectURL(new Blob([content], { type: "application/octet-stream" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
}
"#)]
extern "C" {
    fn download(name: &str, content: &str);
}
