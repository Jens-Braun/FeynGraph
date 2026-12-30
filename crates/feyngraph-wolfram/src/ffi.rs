use std::{
    ffi::{CStr, CString, c_char, c_int},
    ops::Deref,
    panic::{UnwindSafe, catch_unwind},
    path::Path,
    sync::Arc,
};

use feyngraph_amplitude::ToAmplitude;
use feyngraph_core::{DiagramSelector, generate_diagrams, topology::TopologyGenerator};
use feyngraph_drawing::DrawGrid;
use feyngraph_model::{Model, ModelBase, TopologyModel};
use feyngraph_qgraf::QGRAFModel;
use feyngraph_ufo::{ParseMethod, UFOModel};

use crate::{
    ToWolfram,
    feyncalc::{FeynCalcTranslator, to_feyncalc},
};

use super::drawing::WolframBackend;

type CustomFunction = extern "C" fn(*const c_char) -> c_int;

#[derive(Clone, Copy)]
struct SelectorArgs {
    opi: *const usize,
    n_opi: usize,
    self_loops: *const usize,
    n_self_loops: usize,
    tadpoles: *const usize,
    n_tadpoles: usize,
    on_shell: usize,
    coupling_names: *const *const c_char,
    coupling_powers: *const usize,
    n_coupling: usize,
    propagator_names: *const *const c_char,
    propagator_counts: *const usize,
    n_propagator: usize,
    vertex_particles: *const *const c_char,
    n_vertex_particles: usize,
    vertex_lens: *const usize,
    vertex_counts: *const usize,
    n_vertex: usize,
    degree_degrees: *const usize,
    degree_counts: *const usize,
    n_degree: usize,
    custom_function: Option<CustomFunction>,
}

impl SelectorArgs {
    unsafe fn build<M: ModelBase + 'static>(self) -> Result<DiagramSelector<M>, String> {
        let mut selector = DiagramSelector::new();
        for count in unsafe { size_slice(self.opi, self.n_opi) } {
            selector.select_opi_components(*count);
        }
        for count in unsafe { size_slice(self.self_loops, self.n_self_loops) } {
            selector.select_self_loops(*count);
        }
        for count in unsafe { size_slice(self.tadpoles, self.n_tadpoles) } {
            selector.select_tadpoles(*count);
        }
        if self.on_shell != 0 {
            selector.select_on_shell();
        }
        let names = unsafe { str_array(self.coupling_names, self.n_coupling) }?;
        let powers = unsafe { size_slice(self.coupling_powers, self.n_coupling) };
        for (name, power) in names.into_iter().zip(powers) {
            selector.select_coupling_power(name, *power);
        }
        let names = unsafe { str_array(self.propagator_names, self.n_propagator) }?;
        let counts = unsafe { size_slice(self.propagator_counts, self.n_propagator) };
        for (name, count) in names.into_iter().zip(counts) {
            selector.select_propagator_count(name, *count);
        }
        let particles = unsafe { str_array(self.vertex_particles, self.n_vertex_particles) }?;
        let lens = unsafe { size_slice(self.vertex_lens, self.n_vertex) };
        let counts = unsafe { size_slice(self.vertex_counts, self.n_vertex) };
        let mut offset = 0;
        for (len, count) in lens.iter().zip(counts) {
            let group = particles
                .get(offset..offset + len)
                .ok_or_else(|| "Vertex count particle lists are inconsistent".to_owned())?;
            selector.select_vertex_count(group.iter().map(|p| (*p).to_owned()).collect(), *count);
            offset += len;
        }
        let degrees = unsafe { size_slice(self.degree_degrees, self.n_degree) };
        let counts = unsafe { size_slice(self.degree_counts, self.n_degree) };
        for (degree, count) in degrees.iter().zip(counts) {
            selector.select_vertex_degree(*degree, *count);
        }
        if let Some(function) = self.custom_function {
            selector.add_custom_function(Arc::new(move |diagram| {
                let mut buf = String::new();
                diagram.to_wolfram(&mut buf);
                let diagram = CString::new(buf).expect("Diagram contains a null byte");
                match function(diagram.as_ptr()) {
                    0 => false,
                    1 => true,
                    _ => panic!("Custom function did not return `True` or `False`"),
                }
            }));
        }
        Ok(selector)
    }
}

#[unsafe(no_mangle)]
#[expect(clippy::too_many_arguments)]
pub unsafe extern "C" fn feyngraph_wolfram_draw_topologies(
    n_legs: usize,
    n_loops: usize,
    degrees: *const usize,
    n_degrees: usize,
    indices: *const usize,
    n_indices: usize,
    n_cols: usize,
) -> *mut c_char {
    wrap_wolfram(|| {
        let degrees = unsafe { std::slice::from_raw_parts(degrees, n_degrees) };
        let indices = if indices.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(indices, n_indices) })
        };
        let n_cols = (n_cols != 0).then_some(n_cols);
        let topo_gen = TopologyGenerator::new(n_legs, n_loops, TopologyModel::from(degrees), None);
        let topos = topo_gen.generate();
        return Ok(match indices {
            Some(indices) => topos.draw::<WolframBackend>(indices, n_cols),
            None => topos.draw_range::<WolframBackend>(.., n_cols),
        });
    })
}

#[unsafe(no_mangle)]
#[expect(clippy::too_many_arguments)]
pub unsafe extern "C" fn feyngraph_wolfram_draw_diagrams(
    in_particles: *const *const c_char,
    n_in: usize,
    out_particles: *const *const c_char,
    n_out: usize,
    n_loops: usize,
    model: *const c_char,
    indices: *const usize,
    n_indices: usize,
    n_cols: usize,
    opi: *const usize,
    n_opi: usize,
    self_loops: *const usize,
    n_self_loops: usize,
    tadpoles: *const usize,
    n_tadpoles: usize,
    on_shell: usize,
    coupling_names: *const *const c_char,
    coupling_powers: *const usize,
    n_coupling: usize,
    propagator_names: *const *const c_char,
    propagator_counts: *const usize,
    n_propagator: usize,
    vertex_particles: *const *const c_char,
    n_vertex_particles: usize,
    vertex_lens: *const usize,
    vertex_counts: *const usize,
    n_vertex: usize,
    degree_degrees: *const usize,
    degree_counts: *const usize,
    n_degree: usize,
    custom_function: Option<CustomFunction>,
) -> *mut c_char {
    let selector_args = SelectorArgs {
        opi,
        n_opi,
        self_loops,
        n_self_loops,
        tadpoles,
        n_tadpoles,
        on_shell,
        coupling_names,
        coupling_powers,
        n_coupling,
        propagator_names,
        propagator_counts,
        n_propagator,
        vertex_particles,
        n_vertex_particles,
        vertex_lens,
        vertex_counts,
        n_vertex,
        degree_degrees,
        degree_counts,
        n_degree,
        custom_function,
    };
    wrap_wolfram(|| {
        let particles_in = unsafe { str_array(in_particles, n_in) }?;
        let particles_out = unsafe { str_array(out_particles, n_out) }?;
        let model = if model.is_null() {
            None
        } else {
            let path = unsafe { CStr::from_ptr(model) };
            Some(Path::new(
                path.to_str().map_err(|_| "Model path is not valid UTF-8".to_owned())?,
            ))
        };
        let indices = if indices.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(indices, n_indices) })
        };
        let n_cols = (n_cols != 0).then_some(n_cols);
        let Some(path) = model else {
            let selector = unsafe { selector_args.build() }?;
            let diagrams = generate_diagrams(&particles_in, &particles_out, n_loops, Model::sm(), selector)
                .map_err(|e| e.to_string())?;
            return Ok(match indices {
                Some(indices) => diagrams.draw::<WolframBackend>(indices, n_cols),
                None => diagrams.draw_range::<WolframBackend>(.., n_cols),
            });
        };
        if path.is_dir() {
            let container = UFOModel::read(path, ParseMethod::Native).map_err(|e| e.to_string())?;
            if !container.is_some() {
                let _ = container.emit_err();
            }
            let ufo = container
                .get()
                .ok_or_else(|| format!("Failed to read UFO model `{}`", path.display()))?;
            let selector = unsafe { selector_args.build() }?;
            let diagrams = generate_diagrams(&particles_in, &particles_out, n_loops, Model::from_base(ufo), selector)
                .map_err(|e| e.to_string())?;
            Ok(match indices {
                Some(indices) => diagrams.draw::<WolframBackend>(indices, n_cols),
                None => diagrams.draw_range::<WolframBackend>(.., n_cols),
            })
        } else {
            let container =
                QGRAFModel::read(path).map_err(|e| format!("Failed to read QGRAF model `{}`: {e}", path.display()))?;
            if !container.is_some() {
                let _ = container.emit_err();
            }
            let qgraf = container
                .get()
                .ok_or_else(|| format!("Failed to read QGRAF model `{}`", path.display()))?;
            let selector = unsafe { selector_args.build() }?;
            let diagrams = generate_diagrams(&particles_in, &particles_out, n_loops, Model::from_base(qgraf), selector)
                .map_err(|e| e.to_string())?;
            Ok(match indices {
                Some(indices) => diagrams.draw::<WolframBackend>(indices, n_cols),
                None => diagrams.draw_range::<WolframBackend>(.., n_cols),
            })
        }
    })
}

#[unsafe(no_mangle)]
#[expect(clippy::too_many_arguments)]
pub unsafe extern "C" fn feyngraph_wolfram_generate_diagrams(
    in_particles: *const *const c_char,
    n_in: usize,
    out_particles: *const *const c_char,
    n_out: usize,
    n_loops: usize,
    model: *const c_char,
    opi: *const usize,
    n_opi: usize,
    self_loops: *const usize,
    n_self_loops: usize,
    tadpoles: *const usize,
    n_tadpoles: usize,
    on_shell: usize,
    coupling_names: *const *const c_char,
    coupling_powers: *const usize,
    n_coupling: usize,
    propagator_names: *const *const c_char,
    propagator_counts: *const usize,
    n_propagator: usize,
    vertex_particles: *const *const c_char,
    n_vertex_particles: usize,
    vertex_lens: *const usize,
    vertex_counts: *const usize,
    n_vertex: usize,
    degree_degrees: *const usize,
    degree_counts: *const usize,
    n_degree: usize,
    custom_function: Option<CustomFunction>,
) -> *mut c_char {
    let selector_args = SelectorArgs {
        opi,
        n_opi,
        self_loops,
        n_self_loops,
        tadpoles,
        n_tadpoles,
        on_shell,
        coupling_names,
        coupling_powers,
        n_coupling,
        propagator_names,
        propagator_counts,
        n_propagator,
        vertex_particles,
        n_vertex_particles,
        vertex_lens,
        vertex_counts,
        n_vertex,
        degree_degrees,
        degree_counts,
        n_degree,
        custom_function,
    };
    wrap_wolfram(|| {
        let particles_in = unsafe { str_array(in_particles, n_in) }?;
        let particles_out = unsafe { str_array(out_particles, n_out) }?;
        let model = if model.is_null() {
            None
        } else {
            let path = unsafe { CStr::from_ptr(model) };
            Some(Path::new(
                path.to_str().map_err(|_| "Model path is not valid UTF-8".to_owned())?,
            ))
        };
        let mut buf = String::new();
        match model {
            None => {
                let selector = unsafe { selector_args.build() }?;
                let diagrams = generate_diagrams(&particles_in, &particles_out, n_loops, Model::sm(), selector)
                    .map_err(|e| e.to_string())?;
                diagrams.to_wolfram(&mut buf);
            }
            Some(path) if path.is_dir() => {
                let container = UFOModel::read(path, ParseMethod::Native).map_err(|e| e.to_string())?;
                if !container.is_some() {
                    let _ = container.emit_err();
                }
                let ufo = container
                    .get()
                    .ok_or_else(|| format!("Failed to read UFO model `{}`", path.display()))?;
                let selector = unsafe { selector_args.build() }?;
                let diagrams =
                    generate_diagrams(&particles_in, &particles_out, n_loops, Model::from_base(ufo), selector)
                        .map_err(|e| e.to_string())?;
                diagrams.to_wolfram(&mut buf);
            }
            Some(path) => {
                let container = QGRAFModel::read(path)
                    .map_err(|e| format!("Failed to read QGRAF model `{}`: {e}", path.display()))?;
                if !container.is_some() {
                    let _ = container.emit_err();
                }
                let qgraf = container
                    .get()
                    .ok_or_else(|| format!("Failed to read QGRAF model `{}`", path.display()))?;
                let selector = unsafe { selector_args.build() }?;
                let diagrams =
                    generate_diagrams(&particles_in, &particles_out, n_loops, Model::from_base(qgraf), selector)
                        .map_err(|e| e.to_string())?;
                diagrams.to_wolfram(&mut buf);
            }
        }
        Ok(buf)
    })
}

#[unsafe(no_mangle)]
#[expect(clippy::too_many_arguments)]
pub unsafe extern "C" fn feyngraph_feyncalc_amplitude(
    in_particles: *const *const c_char,
    n_in: usize,
    out_particles: *const *const c_char,
    n_out: usize,
    n_loops: usize,
    model: *const c_char,
    opi: *const usize,
    n_opi: usize,
    self_loops: *const usize,
    n_self_loops: usize,
    tadpoles: *const usize,
    n_tadpoles: usize,
    on_shell: usize,
    coupling_names: *const *const c_char,
    coupling_powers: *const usize,
    n_coupling: usize,
    propagator_names: *const *const c_char,
    propagator_counts: *const usize,
    n_propagator: usize,
    vertex_particles: *const *const c_char,
    n_vertex_particles: usize,
    vertex_lens: *const usize,
    vertex_counts: *const usize,
    n_vertex: usize,
    degree_degrees: *const usize,
    degree_counts: *const usize,
    n_degree: usize,
    custom_function: Option<CustomFunction>,
) -> *mut c_char {
    let selector_args = SelectorArgs {
        opi,
        n_opi,
        self_loops,
        n_self_loops,
        tadpoles,
        n_tadpoles,
        on_shell,
        coupling_names,
        coupling_powers,
        n_coupling,
        propagator_names,
        propagator_counts,
        n_propagator,
        vertex_particles,
        n_vertex_particles,
        vertex_lens,
        vertex_counts,
        n_vertex,
        degree_degrees,
        degree_counts,
        n_degree,
        custom_function,
    };
    wrap_wolfram(|| {
        let particles_in = unsafe { str_array(in_particles, n_in) }?;
        let particles_out = unsafe { str_array(out_particles, n_out) }?;
        let model = if model.is_null() {
            return Err("Model path is null".to_owned());
        } else {
            let path = unsafe { CStr::from_ptr(model) };
            Path::new(path.to_str().map_err(|_| "Model path is not valid UTF-8".to_owned())?)
        };
        let container = UFOModel::read(model, ParseMethod::Native).map_err(|e| e.to_string())?;
        if !container.is_some() {
            let _ = container.emit_err();
        }
        let ufo = container
            .get()
            .ok_or_else(|| format!("Failed to read UFO model `{}`", model.display()))?;
        let adjoint_indices = particles_in
            .iter()
            .chain(particles_out.iter())
            .enumerate()
            .filter_map(|(i, p)| {
                ufo.particle_by_name(p)
                    .ok()
                    .and_then(|p| if p.color == 8 { Some(i as i64 + 1) } else { None })
            })
            .collect();
        let selector = unsafe { selector_args.build() }?;
        let diagrams = generate_diagrams(&particles_in, &particles_out, n_loops, Model::from_base(ufo), selector)
            .map_err(|e| e.to_string())?;
        if diagrams.is_empty() {
            return Ok("0".to_owned());
        }
        let mut translator = FeynCalcTranslator::new(diagrams.momentum_labels().deref().clone(), adjoint_indices);
        Ok(diagrams
            .views()
            .map(|d| to_feyncalc(d.to_amplitude(), &mut translator))
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
            .join("+"))
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn feyngraph_wolfram_free_string(s: *mut c_char) {
    if !s.is_null() {
        drop(unsafe { CString::from_raw(s) });
    }
}

unsafe fn size_slice<'a>(ptr: *const usize, len: usize) -> &'a [usize] {
    if len == 0 || ptr.is_null() {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(ptr, len) }
}

unsafe fn str_array<'a>(ptr: *const *const c_char, len: usize) -> Result<Vec<&'a str>, String> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let ptrs = unsafe { std::slice::from_raw_parts(ptr, len) };
    ptrs.iter()
        .map(|&p| {
            let s = unsafe { CStr::from_ptr(p) };
            s.to_str().map_err(|_| "Particle name is not valid UTF-8".to_owned())
        })
        .collect()
}

fn failure(msg: &str) -> String {
    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        r#"Failure["FeynGraph", <|"MessageTemplate" -> "`msg`", "MessageParameters" -> <|"msg" -> "{escaped}"|>|>]"#
    )
}

fn wrap_wolfram(f: impl FnOnce() -> Result<String, String> + UnwindSafe) -> *mut c_char {
    let result = catch_unwind(f);
    let output = match result {
        Ok(Ok(output)) => output,
        Ok(Err(msg)) => failure(&msg),
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .map(|s| (*s).to_owned())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_else(|| "Unknown panic".to_owned());
            failure(&format!("FeynGraph panicked: {msg}"))
        }
    };
    CString::new(output)
        .unwrap_or_else(|_| CString::new(failure("Output contains a null byte")).unwrap())
        .into_raw()
}
