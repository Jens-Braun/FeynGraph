use std::{
    fs,
    path::{Path, PathBuf},
};

use iced::{
    Task,
    window::{self, Window},
};
use qgraf::QGRAFModel;
use rfd::{AsyncFileDialog, FileHandle};
use ufo::{ParseMethod, UFOModel};
use util::parsing::diagnostic::DiagnosticContainer;

pub const HAS_SAVE_DIALOG: bool = true;

pub type UFOSource = PathBuf;
pub type QGRAFSource = PathBuf;

pub fn open_ufo(title: &str) -> Task<UFOSource> { open_folder(title) }

pub fn open_qgraf(title: &str) -> Task<QGRAFSource> {
    run(AsyncFileDialog::new().set_title(title), AsyncFileDialog::pick_file).and_then(Task::done)
}

pub fn open_folder(title: &str) -> Task<PathBuf> {
    run(AsyncFileDialog::new().set_title(title), AsyncFileDialog::pick_folder).and_then(Task::done)
}

pub fn open_text(title: &str, format: &str, extension: &str) -> Task<Result<String, String>> {
    let dialog = AsyncFileDialog::new().set_title(title).add_filter(format, &[extension]);
    run(dialog, AsyncFileDialog::pick_file)
        .and_then(|file| Task::done(fs::read_to_string(file).map_err(|error| error.to_string())))
}

pub fn read_ufo(source: &UFOSource) -> Result<(String, DiagnosticContainer<UFOModel>), String> {
    let model = UFOModel::read(source, ParseMethod::Native).map_err(|error| error.to_string())?;
    Ok((file_name(source), model))
}

pub fn read_qgraf(source: &QGRAFSource) -> Result<(String, DiagnosticContainer<QGRAFModel>), String> {
    let model = QGRAFModel::read(source).map_err(|error| error.to_string())?;
    Ok((file_name(source), model))
}

pub fn select_target(
    title: &str,
    format: &str,
    extension: &str,
    name: &str,
    directory: Option<&Path>,
) -> Task<Option<PathBuf>> {
    let mut dialog = AsyncFileDialog::new()
        .set_title(title)
        .add_filter(format, &[extension])
        .set_file_name(name);
    if let Some(directory) = directory {
        dialog = dialog.set_directory(directory);
    }
    run(dialog, AsyncFileDialog::save_file)
}

pub fn write(file: PathBuf, content: String) -> Task<Result<(), String>> {
    Task::future(async move { fs::write(file, content).map_err(|error| error.to_string()) })
}

fn run<F>(dialog: AsyncFileDialog, open: fn(AsyncFileDialog) -> F) -> Task<Option<PathBuf>>
where
    F: Future<Output = Option<FileHandle>> + Send + 'static,
{
    window::latest()
        .and_then(move |id| {
            let dialog = dialog.clone();
            window::run(id, move |window: &dyn Window| open(dialog.set_parent(&window)))
        })
        .then(Task::future)
        .map(|file| file.map(|file| file.path().to_owned()))
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .unwrap_or(path.as_os_str())
        .to_string_lossy()
        .into_owned()
}
