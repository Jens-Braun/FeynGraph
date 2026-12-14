use pyo3::prelude::*;
use std::{path::PathBuf, sync::Arc};

use amplitude::{Amplitude, ToAmplitude};
use expression::{Expression, LaTeXTranslator, Translator};
use feyngraph_core::{DiagramGenerator, diagram::DiagramContainer};
use feyngraph_model::Model;
use feyngraph_ufo::{UFOAtom, UFOLaTeXDictionary, UFOModel};

#[pyfunction]
#[pyo3(signature = (
    particles_in,
    particles_out,
    model,
    n_loops = 0,
))]
pub fn construct_amplitude(
    py: Python<'_>,
    particles_in: Vec<String>,
    particles_out: Vec<String>,
    model: PathBuf,
    n_loops: usize,
) -> PyResult<Vec<PyAmplitude>> {
    let model = UFOModel::read(&model, feyngraph_ufo::ParseMethod::CPython)?
        .get()
        .unwrap();
    let diags = py.detach(|| -> PyResult<DiagramContainer<UFOModel>> {
        Ok(
            DiagramGenerator::new(&particles_in, &particles_out, n_loops, Model::from_base(model.clone()), None)
                .unwrap()
                .generate(),
        )
    })?;
    let m = Arc::new(model);
    Ok(diags
        .views()
        .map(|d| PyAmplitude {
            amp: d.to_amplitude(),
            model: m.clone(),
        })
        .collect())
}

#[pyclass]
#[pyo3(name = "Amplitude")]
pub struct PyAmplitude {
    amp: Amplitude<UFOModel>,
    model: Arc<UFOModel>,
}

#[pymethods]
impl PyAmplitude {
    fn _repr_latex_(&self) -> String {
        let mut trans = LaTeXTranslator::new(self.model.as_ref());
        let expr = if self.amp.denominators.len() > 0 {
            self.amp.numerator.clone().normalize()
                / self
                    .amp
                    .denominators
                    .iter()
                    .map(|ip| {
                        Expression::Power(Box::new(ip.momentum.clone()), Box::new(Expression::IConst(2)))
                            - Expression::Power(Box::new(ip.mass.clone()), Box::new(Expression::IConst(2)))
                    })
                    .fold(Expression::IConst(1), |acc, x| acc * x)
        } else {
            self.amp.numerator.clone().normalize()
        };
        let amp = <LaTeXTranslator<UFOModel> as Translator<UFOAtom, UFOLaTeXDictionary>>::translate(&mut trans, &expr)
            .unwrap();
        format!("$${}$$", amp)
    }
}
