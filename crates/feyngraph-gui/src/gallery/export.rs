use std::{
    collections::BTreeMap,
    fs,
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use drawing::{Canvas, Theme};

use crate::{generator::model::Diagrams, menu::export::Format};

pub struct Request {
    pub format: Format,
    pub folder: PathBuf,
    pub is_cancelled: Arc<AtomicBool>,
}

impl Request {
    pub fn run(
        self,
        diagrams: &dyn Diagrams,
        mut edits: BTreeMap<usize, Canvas>,
        theme: &Theme,
    ) -> Result<usize, String> {
        for index in 0..diagrams.n_diagrams() {
            if self.is_cancelled.load(Ordering::Relaxed) {
                return Ok(index);
            }
            let diagram = edits.remove(&index).unwrap_or_else(|| diagrams.draw(index, theme));
            let file = self.folder.join(format!("D{index}.{}", self.format.extension()));
            fs::write(&file, self.format.render(&diagram, theme))
                .map_err(|error| format!("Could not write `{}`: {error}", file.display()))?;
        }
        Ok(diagrams.n_diagrams())
    }
}
