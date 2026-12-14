use std::error::Error;

#[derive(Debug)]
pub struct UFOError {
    pub kind: ErrorKind,
}

impl std::fmt::Display for UFOError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.kind {
            ErrorKind::ParseError(s) => write!(f, "Error while parsing model: {s}"),
            ErrorKind::FileIOError(file, e) => write!(f, "Error while reading file `{file}`: {e}"),
            ErrorKind::MissingModule(m) => write!(f, "Required module `{m}` is missing"),
            #[cfg(feature = "cpython")]
            ErrorKind::Py(e) => write!(f, "{}", e),
        }
    }
}

impl Error for UFOError {}

#[derive(Debug)]
pub enum ErrorKind {
    ParseError(String),
    FileIOError(String, std::io::Error),
    MissingModule(String),
    #[cfg(feature = "cpython")]
    Py(pyo3::PyErr),
}

#[cfg(feature = "cpython")]
impl From<pyo3::PyErr> for UFOError {
    fn from(value: pyo3::PyErr) -> Self {
        Self { kind: ErrorKind::Py(value) }
    }
}

#[cfg(feature = "cpython")]
impl From<UFOError> for pyo3::PyErr {
    fn from(value: UFOError) -> Self {
        match value.kind {
            ErrorKind::ParseError(s) => {
                pyo3::exceptions::PySyntaxError::new_err(format!("Error while parsing model: {s}"))
            }
            ErrorKind::FileIOError(file, e) => {
                pyo3::exceptions::PyIOError::new_err(format!("Error while reading file `{file}`: {e}"))
            }
            ErrorKind::MissingModule(m) => {
                pyo3::exceptions::PyImportError::new_err(format!("Required module `{m}` is missing"))
            }
            ErrorKind::Py(e) => e,
        }
    }
}
