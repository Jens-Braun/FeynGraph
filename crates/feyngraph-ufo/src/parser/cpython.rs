use pyo3::{
    prelude::*,
    types::{PyDict, PyList},
};
use std::{ffi::OsStr, path::Path};

use crate::{
    components::*,
    error::UFOError,
    parser::{
        ParseDriver, UFOParser,
        expressions::{RawCTParameterValue, RawCouplingValue, RawParameterValue},
    },
};
use util::HashMap;

macro_rules! extract {
    ($py:expr, $field:literal) => {
        match $py.getattr($field) {
            Ok(ref v) => v.extract().map_err(|e| PyErr::from(e)),
            Err(e) => Err(PyErr::from(e)),
        }
    };
    ($py:expr, $field:literal => $subfield:literal) => {
        match $py.getattr($field) {
            Ok(ref v) => match v.getattr($subfield) {
                Ok(ref v) => v.extract().map_err(|e| PyErr::from(e)),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        }
    };
    ($py:expr, $field:literal, $type:ty) => {
        match $py.getattr($field) {
            Ok(ref v) => v.extract::<$type>().map_err(|e| PyErr::from(e)),
            Err(e) => Err(e),
        }
    };
    ($py:expr, $field:literal => $subfield:literal, $type:ty) => {
        match $py.getattr($field) {
            Ok(ref v) => match v.getattr($subfield) {
                Ok(ref v) => v.extract::<$type>().map_err(|e| PyErr::from(e)),
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        }
    };
}

macro_rules! extract_map {
    ($py:expr, $field:literal => $subfield:literal) => {
        $py.getattr($field)?
            .cast_into::<PyList>()
            .map_err(|e| PyErr::from(e))?
            .into_iter()
            .map(|p| match p.getattr($subfield) {
                Ok(v) => v.extract(),
                Err(e) => Err(e),
            })
            .collect::<Result<Vec<_>, _>>()
    };
    ($py:expr, $field:literal => $subfield:literal, $type:ty) => {
        $py.getattr($field)?
            .cast_into::<PyList>()?
            .into_iter()
            .map(|p| match p.getattr($subfield) {
                Ok(v) => v.extract::<$type>(),
                Err(e) => Err(e),
            })
            .collect::<Result<Vec<_>, _>>();
    };
}

#[derive(Debug)]
pub(crate) struct CPythonDriver {
    model: Py<PyModule>,
}

impl ParseDriver for CPythonDriver {
    fn new(model: &Path, _base: &mut UFOParser) -> Result<Self, UFOError> {
        let model = Python::attach(|py| -> PyResult<Py<PyModule>> {
            let syspath = py.import("sys")?.getattr("path")?.cast_into::<PyList>()?;
            syspath.insert(0, model.canonicalize()?.parent().unwrap().display().to_string())?;
            return PyModule::import(py, model.file_name().unwrap_or(&OsStr::new("ufomodel"))).map(|m| m.unbind());
        });
        match model {
            Ok(m) => return Ok(Self { model: m }),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        };
    }

    fn read_particles(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> PyResult<()> {
            let all_particles = self.model.bind(py).getattr("all_particles")?.cast_into::<PyList>()?;
            for p in all_particles.iter() {
                let pdg = extract!(p, "pdg_code")?;
                if pdg < 0 {
                    // Anti particles in this list have already been added to the model
                    continue;
                }
                let name = extract!(p, "name", String)?;
                let anti_name = extract!(p, "antiname", String)?;
                let spin = extract!(p, "spin")?;
                base.push_particle(
                    pdg,
                    name,
                    anti_name,
                    spin,
                    extract!(p, "color")?,
                    extract!(p, "mass" => "name", String)?,
                    extract!(p, "width" => "name", String)?,
                    extract!(p, "texname", String)?,
                    extract!(p, "antitexname", String)?,
                    extract!(p, "charge")?,
                    extract!(p, "propagating")?,
                    extract!(p, "goldstoneboson")?,
                    extract!(p, "propagator", String).ok(),
                );
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_vertices(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> Result<(), UFOError> {
            let all_vertices = self
                .model
                .bind(py)
                .getattr("all_vertices")?
                .cast_into::<PyList>()
                .map_err(|e| PyErr::from(e))?;
            for v in all_vertices.iter() {
                base.push_vertex(
                    extract!(v, "name")?,
                    extract_map!(v, "particles" => "name")?,
                    extract_map!(v, "lorentz" => "name")?,
                    extract!(v, "color")?,
                    v.getattr("couplings")?
                        .cast_into::<PyDict>()
                        .map_err(|e| PyErr::from(e))?
                        .into_iter()
                        .map(|(k, v)| Ok((k.extract::<(usize, usize)>()?, v.getattr("name")?.extract::<String>()?)))
                        .collect::<Result<HashMap<_, _>, PyErr>>()?,
                );
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_couplings(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> PyResult<()> {
            let all_couplings = self.model.bind(py).getattr("all_couplings")?.cast_into::<PyList>()?;
            for c in all_couplings.iter() {
                let value = c.getattr("value")?;
                let value = if value.is_instance_of::<PyDict>() {
                    RawCouplingValue::Expansion(value.extract()?)
                } else {
                    RawCouplingValue::Finite(value.extract()?)
                };
                base.push_coupling(extract!(c, "name")?, value, extract!(c, "order")?);
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_lorentz(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> Result<(), UFOError> {
            let all_lorentz = self
                .model
                .bind(py)
                .getattr("all_lorentz")?
                .cast_into::<PyList>()
                .map_err(|e| PyErr::from(e))?;
            for l in all_lorentz.iter() {
                base.push_lorentz(extract!(l, "name")?, extract!(l, "spins")?, extract!(l, "structure")?);
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_parameters(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> PyResult<()> {
            let all_parameters = self.model.bind(py).getattr("all_parameters")?.cast_into::<PyList>()?;
            for p in all_parameters.iter() {
                let name = extract!(p, "name", String)?;
                let internal = p.getattr("nature")?.extract::<&str>()? == "internal";
                let value = match (internal, p.getattr("type")?.extract::<&str>()? == "real") {
                    (true, true) => RawParameterValue::InternalReal(extract!(p, "value")?),
                    (true, false) => RawParameterValue::InternalComplex(extract!(p, "value")?),
                    (false, true) => RawParameterValue::ExternalReal(extract!(p, "value")?),
                    (false, false) => RawParameterValue::ExternalComplex(extract!(p, "value")?),
                };
                base.push_parameter(
                    name,
                    value,
                    extract!(p, "texname", String)?,
                    if internal { None } else { Some(extract!(p, "lhablock")?) },
                    if internal { None } else { Some(extract!(p, "lhacode")?) },
                );
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_orders(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> PyResult<()> {
            let all_orders = self.model.bind(py).getattr("all_orders")?.cast_into::<PyList>()?;
            for o in all_orders.iter() {
                base.push_coupling_order(
                    extract!(o, "name", String)?,
                    extract!(o, "expansion_order")?,
                    extract!(o, "hierarchy")?,
                    extract!(o, "perturbative_expansion")?,
                );
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_ct_parameters(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> PyResult<()> {
            if let Some(all_ct_parameters) = self.model.bind(py).getattr_opt("all_CTparameters")? {
                let all_ct_parameters = all_ct_parameters.cast_into::<PyList>()?;
                for p in all_ct_parameters.iter() {
                    let r#type = if p.getattr("type")?.extract::<&str>()? == "real" {
                        CTParameterType::Real
                    } else {
                        CTParameterType::Complex
                    };
                    let value = p.getattr("value")?;
                    let value = if value.is_instance_of::<PyDict>() {
                        RawCTParameterValue::Expansion(value.extract()?)
                    } else {
                        RawCTParameterValue::Finite(value.extract()?)
                    };
                    base.push_ct_parameter(
                        extract!(p, "name", String)?,
                        value,
                        r#type,
                        extract!(p, "texname", String)?,
                    );
                }
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn read_ct_vertices(&mut self, base: &mut UFOParser) -> Result<(), UFOError> {
        match Python::attach(|py| -> PyResult<()> {
            if let Some(all_ct_vertices) = self.model.bind(py).getattr_opt("all_CTvertices")? {
                let all_ct_vertices = all_ct_vertices.cast_into::<PyList>()?;
                for v in all_ct_vertices.iter() {
                    let name: String = extract!(v, "name")?;
                    let particles = extract_map!(v, "particles" => "name")?;
                    let lorentz = extract_map!(v, "lorentz" => "name")?;
                    let couplings = v
                        .getattr("couplings")?
                        .cast_into::<PyDict>()?
                        .into_iter()
                        .map(|(k, v)| {
                            Ok((k.extract::<(usize, usize, usize)>()?, v.getattr("name")?.extract::<String>()?))
                        })
                        .collect::<Result<HashMap<_, _>, PyErr>>()?;
                    let r#type = match extract!(v, "type", &str)? {
                        "R2" => CTVertexType::R2,
                        "UV" | "UVloop" => CTVertexType::UV,
                        "UVmass" => CTVertexType::UVmass,
                        x => unreachable!("Unknown CT vertex type {x}"),
                    };
                    let loop_particles = v
                        .getattr("loop_particles")?
                        .cast_into::<PyList>()?
                        .iter()
                        .map(|l| {
                            Ok(l.cast_into::<PyList>()?
                                .iter()
                                .map(|l| {
                                    Ok(l.cast_into::<PyList>()?
                                        .iter()
                                        .map(|p| Ok(p.getattr("name")?.extract::<String>()?))
                                        .collect::<Result<_, PyErr>>()?)
                                })
                                .collect::<Result<_, PyErr>>()?)
                        })
                        .collect::<Result<_, PyErr>>()?;
                    base.push_ct_vertex(
                        name,
                        particles,
                        lorentz,
                        extract!(v, "color")?,
                        couplings,
                        r#type,
                        loop_particles,
                    );
                }
            }
            Ok(())
        }) {
            Ok(()) => Ok(()),
            Err(e) => {
                return Err(UFOError::from(e));
            }
        }
    }

    fn finish(self, _base: &mut UFOParser) {
        return;
    }
}
#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::CPythonDriver;
    use crate::parser::UFOParser;

    #[test]
    fn cpython_ufo_import_test() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/models/UFO_QL_all_operators");
        let model = UFOParser::new().run::<CPythonDriver>(&path);
        match model {
            Err(e) => {
                println!("{:}", e);
                panic!()
            }
            Ok(container) => {
                #[cfg(feature = "emit_test_reports")]
                container.emit().unwrap();
                assert!(container.is_some());
            }
        }
    }

    #[test]
    fn cpython_ufo_qcd_import_test() {
        let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        path.push("../../tests/models/QCD_UFO");
        let model = UFOParser::new().run::<CPythonDriver>(&path);
        match model {
            Err(e) => {
                println!("{:}", e);
                panic!()
            }
            Ok(container) => {
                #[cfg(feature = "emit_test_reports")]
                container.emit().unwrap();
                assert!(container.is_some());
            }
        }
    }
}
