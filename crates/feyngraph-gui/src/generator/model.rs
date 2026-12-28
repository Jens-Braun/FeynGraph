use std::{
    fmt,
    panic::resume_unwind,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use drawing::Draw;
use feyngraph_core::diagram::{DiagramContainer, DiagramGenerator, DiagramSelector};
use iced::time::Instant;
use model::{ModelBase, ParticleDraw, SimpleModel};
use tracing::info;

use super::selectors::Selection;
use crate::{
    files::{self, QGRAFSource, UFOSource},
    logging,
    styles::model::Components,
};

#[derive(Debug, Clone)]
pub enum Source {
    SM,
    UFO(UFOSource),
    QGRAF(QGRAFSource),
}

#[derive(Debug, Clone)]
pub struct Request {
    pub incoming: Vec<String>,
    pub outgoing: Vec<String>,
    pub loops: usize,
    pub selection: Selection,
}

pub trait Model: Send + Sync {
    fn components(&self) -> &Components;
    fn couplings(&self) -> &[String];
    fn generate(&self, request: Request, is_cancelled: Arc<AtomicBool>) -> Result<Arc<dyn Diagrams>, String>;
}

pub trait Diagrams: Send + Sync {
    fn components(&self) -> &Components;
    fn n_diagrams(&self) -> usize;
    fn draw(&self, index: usize, theme: &drawing::Theme) -> drawing::Canvas;
}

impl fmt::Debug for dyn Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.debug_struct("Model").finish_non_exhaustive() }
}

impl fmt::Debug for dyn Diagrams {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.debug_struct("Diagrams").finish_non_exhaustive() }
}

#[derive(Debug, Clone)]
pub struct Loaded {
    pub name: String,
    pub model: Arc<dyn Model>,
    pub n_diagnostics: usize,
}

impl Loaded {
    pub fn sm() -> Self { Self::new("SM", SimpleModel::sm(), 0) }

    pub fn read(source: Source) -> Result<Self, String> {
        let invalid = || format!("The model has errors. They were printed to the {}.", logging::OUTPUT);
        match source {
            Source::SM => Ok(Self::sm()),
            Source::UFO(source) => {
                let (name, result) = files::read_ufo(&source)?;
                logging::report(&result);
                let n_diagnostics = result.diagnostics.iter().map(|file| file.sink.diagnostics.len()).sum();
                let mut model = result.get().ok_or_else(invalid)?;
                model.merge_vertices();
                Ok(Self::new(name, model, n_diagnostics))
            }
            Source::QGRAF(source) => {
                let (name, result) = files::read_qgraf(&source)?;
                logging::report(&result);
                let n_diagnostics = result.diagnostics.iter().map(|file| file.sink.diagnostics.len()).sum();
                let model = result.get().ok_or_else(invalid)?;
                Ok(Self::new(name, model, n_diagnostics))
            }
        }
    }

    fn new<M>(name: impl Into<String>, model: M, n_diagnostics: usize) -> Self
    where
        M: ModelBase + Clone + 'static,
        M::Particle: ParticleDraw,
    {
        let model = TypedModel {
            components: Arc::new(Components::new(&model)),
            couplings: model.couplings().map(|coupling| coupling.as_ref().to_owned()).collect(),
            model: model::Model::from_base(model),
        };
        Self {
            name: name.into(),
            model: Arc::new(model),
            n_diagnostics,
        }
    }
}

struct TypedModel<M> {
    model: model::Model<M>,
    components: Arc<Components>,
    couplings: Vec<String>,
}

impl<M> Model for TypedModel<M>
where
    M: ModelBase + Clone + 'static,
    M::Particle: ParticleDraw,
{
    fn components(&self) -> &Components { &self.components }

    fn couplings(&self) -> &[String] { &self.couplings }

    fn generate(&self, request: Request, is_cancelled: Arc<AtomicBool>) -> Result<Arc<dyn Diagrams>, String> {
        let start = Instant::now();
        let mut selector = request.selection.selector();
        cancel_with(&mut selector, is_cancelled);
        let diagrams = DiagramGenerator::new(
            request.incoming,
            request.outgoing,
            request.loops,
            self.model.clone(),
            Some(selector),
        )
        .map_err(|error| error.to_string())?
        .par_generate();
        info!("Generated {} diagrams in {:.2?}", diagrams.len(), start.elapsed());
        Ok(Arc::new(TypedDiagrams {
            diagrams,
            components: self.components.clone(),
        }))
    }
}

struct TypedDiagrams<M: ModelBase> {
    diagrams: DiagramContainer<M>,
    components: Arc<Components>,
}

impl<M> Diagrams for TypedDiagrams<M>
where
    M: ModelBase + 'static,
    M::Particle: ParticleDraw,
{
    fn components(&self) -> &Components { &self.components }

    fn n_diagrams(&self) -> usize { self.diagrams.len() }

    fn draw(&self, index: usize, theme: &drawing::Theme) -> drawing::Canvas {
        let mut canvas = drawing::Canvas::default();
        self.diagrams.view(index).draw(&mut canvas, theme);
        canvas
    }
}

// Workaround: the generators cannot be cancelled, so the selector functions unwind out of them.
// `resume_unwind` skips the panic hook, and the task catches the panic.
fn cancel_with<M: ModelBase + 'static>(selector: &mut DiagramSelector<M>, is_cancelled: Arc<AtomicBool>) {
    let check = move || {
        if is_cancelled.load(Ordering::Relaxed) {
            resume_unwind(Box::new("The generation was cancelled"));
        }
        true
    };
    let check_topology = check.clone();
    selector.add_topology_function(Arc::new(move |_| check_topology()));
    selector.add_custom_function(Arc::new(move |_| check()));
}
