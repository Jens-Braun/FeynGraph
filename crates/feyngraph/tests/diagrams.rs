#![allow(dead_code, non_snake_case)]
use feyngraph::{
    diagram::{DiagramGenerator, DiagramSelector},
    model::{
        Model, ModelBase, ParticleBase,
        ufo::{ParseMethod, Particle as UFOParticle, UFOModel},
    },
    topology::{TopologyGenerator, TopologyModel},
};
use itertools::Itertools;
use paste::paste;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::NamedTempFile;
mod common;
use pretty_assertions::assert_eq;

// Note for QGRAF: 394 vertices seems to be the maximum number of vertices it accepts (with the setup I tested)

macro_rules! test_diagrams {
    (
        $ufo:ident,
        $($particle_in:ident)+ => $($particle_out:ident)+,
        $n_loops:literal
    ) => {
        paste!{
            #[test]
            fn [< test_diag _ $ufo _ $($particle_in)+ _ $($particle_out)+ _loops_ $n_loops >]() {
                let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
                path.push(format!("../../tests/models/{}", stringify!($ufo)));
                let mut model = UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap();
                let _ = model.merge_vertices();
                let qgraf_model = NamedTempFile::with_prefix("qgraf_model_").unwrap();
                common::write_qgraf_model(
                    &qgraf_model,
                    &model
                ).unwrap();
                let in_particles = vec![$(model.particle_by_name(stringify!($particle_in)).unwrap()),+];
                let out_particles = vec![$(model.particle_by_name(stringify!($particle_out)).unwrap()),+];
                let qgraf_config = NamedTempFile::with_prefix("qgraf_config_").unwrap();
                common::write_qgraf_config(
                    &qgraf_config,
                    &qgraf_model.path().to_str().unwrap(),
                    &in_particles.iter().map(
                        |p| if p.id() > 0 {format!("part{}", p.id())} else {format!("anti{}", p.id().abs())}
                    ).collect_vec(),
                    &out_particles.iter().map(
                        |p| if p.id() > 0 {format!("part{}", p.id())} else {format!("anti{}", p.id().abs())}
                    ).collect_vec(),
                    $n_loops,
                    &vec![]
                ).unwrap();
                let in_particles = [$(stringify!($particle_in)),+];
                let out_particles = [$(stringify!($particle_out)),+];
                let n_diags = DiagramGenerator::new(
                    &in_particles,
                    &out_particles,
                    $n_loops,
                    Model::from_base(model),
                    None,
                ).unwrap().par_count();
                let n_qgraf = common::run_qgraf(qgraf_config.path().to_str().unwrap());
                if let Ok(n_qgraf) = n_qgraf {
                    assert_eq!(n_qgraf, n_diags);
                } else if let Err(e) = n_qgraf {
                    println!("{}", std::fs::read_to_string(qgraf_model.path().to_str().unwrap()).unwrap());
                    println!("{}", std::fs::read_to_string(qgraf_config.path().to_str().unwrap()).unwrap());
                    println!("{:#?}", e);
                    panic!("QGRAF terminated due to an error");
                }
            }
        }
    };
    (
        $ufo:ident,
        $name:ident,
        $($particle_in:literal)+ => $($particle_out:literal)+,
        $n_loops:literal
    ) => {
        paste!{
            #[test]
            fn [< test_diag _ $ufo _ $name _loops_ $n_loops >]() {
                let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
                path.push(format!("../../tests/models/{}", stringify!($ufo)));
                let mut model = UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap();
                let _ = model.merge_vertices();

                let qgraf_model = NamedTempFile::with_prefix("qgraf_model_").unwrap();
                common::write_qgraf_model(
                    &qgraf_model,
                    &model
                ).unwrap();
                let in_particles = vec![$(model.particle_by_name($particle_in).unwrap()),+];
                let out_particles = vec![$(model.particle_by_name($particle_out).unwrap()),+];
                let qgraf_config = NamedTempFile::with_prefix("qgraf_config_").unwrap();
                common::write_qgraf_config(
                    &qgraf_config,
                    &qgraf_model.path().to_str().unwrap(),
                    &in_particles.iter().map(
                        |p| if p.id() > 0 {format!("part{}", p.id())} else {format!("anti{}", p.id().abs())}
                    ).collect_vec(),
                    &out_particles.iter().map(
                        |p| if p.id() > 0 {format!("part{}", p.id())} else {format!("anti{}", p.id().abs())}
                    ).collect_vec(),
                    $n_loops,
                    &vec![]
                ).unwrap();
                let in_particles = vec![$($particle_in),+];
                let out_particles = vec![$($particle_out),+];
                let n_diags = DiagramGenerator::new(
                    &in_particles,
                    &out_particles,
                    $n_loops,
                    Model::from_base(model),
                    None,
                ).unwrap().par_count();
                let n_qgraf = common::run_qgraf(qgraf_config.path().to_str().unwrap());
                if let Ok(n_qgraf) = n_qgraf {
                    assert_eq!(n_qgraf, n_diags);
                } else if let Err(e) = n_qgraf {
                    println!("{}", std::fs::read_to_string(qgraf_model.path().to_str().unwrap()).unwrap());
                    println!("{}", std::fs::read_to_string(qgraf_config.path().to_str().unwrap()).unwrap());
                    println!("{:#?}", e);
                    panic!("QGRAF terminated due to an error");
                }
            }
        }
    };
}

test_diagrams!(Standard_Model_UFO, g g => g g, 0);
test_diagrams!(Standard_Model_UFO, g g => g g, 1);
test_diagrams!(Standard_Model_UFO, g g => g g, 2);

test_diagrams!(Standard_Model_UFO, g g => g g g g, 0);
test_diagrams!(Standard_Model_UFO, g g => g g g g, 1);
test_diagrams!(Standard_Model_UFO, g g => g g g g, 2);

test_diagrams!(Standard_Model_UFO, u u => u u, 0);
test_diagrams!(Standard_Model_UFO, u u => u u, 1);
test_diagrams!(Standard_Model_UFO, u u => u u, 2);

test_diagrams!(Standard_Model_UFO, uubar_uubar, "u" "u~" => "u" "u~", 0);
test_diagrams!(Standard_Model_UFO, uubar_uubar, "u" "u~" => "u" "u~", 1);
test_diagrams!(Standard_Model_UFO, uubar_uubar, "u" "u~" => "u" "u~", 2);

test_diagrams!(Standard_Model_UFO, gg_uubar, "g" "g" => "u" "u~", 0);
test_diagrams!(Standard_Model_UFO, gg_uubar, "g" "g" => "u" "u~", 1);
test_diagrams!(Standard_Model_UFO, gg_uubar, "g" "g" => "u" "u~", 2);

test_diagrams!(Standard_Model_UFO, u u => u u g, 0);
test_diagrams!(Standard_Model_UFO, u u => u u g, 1);
test_diagrams!(Standard_Model_UFO, u u => u u g, 2);

test_diagrams!(QCD_UFO, G => G, 3);
test_diagrams!(QCD_UFO, G => G, 4);

test_diagrams!(QCD_UFO, u => u, 3);
test_diagrams!(QCD_UFO, u => u, 4);

#[test]
fn diags_QCD_4F_UFO_uubar_uubar_loops_0() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/QCD_4F_UFO");
    let model = Model::from_base(UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap());
    let in_particles = ["u", "u~"];
    let out_particles = ["u", "u~"];
    let topos = TopologyGenerator::new(4, 0, TopologyModel::from(&model), None).generate();
    let generator = DiagramGenerator::new(&in_particles, &out_particles, 0, model, None).unwrap();
    let diags = generator.assign_topology(&topos[0]).unwrap();
    assert_eq!(2, diags.len());
}

#[test]
fn diags_SMEFT_epem_epem_loops_2() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/SMEFT");
    let model = Model::from_base(UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap());
    let in_particles = ["e+", "e-"];
    let out_particles = ["e+", "e-"];
    let topos = TopologyGenerator::new(4, 2, TopologyModel::from(&model), None).generate();
    let generator = DiagramGenerator::new(&in_particles, &out_particles, 2, model, None).unwrap();
    let diags = generator.assign_topology(&topos[34]).unwrap();
    assert!(diags.len() > 0);
}

#[test]
fn diags_SM_uu_uug_loops_1() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/Standard_Model_UFO");
    let model = Model::from_base(UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap());
    let diag_gen = DiagramGenerator::new(&["u"; 2], &["u", "u", "g"], 1, model, None).unwrap();
    diag_gen.generate();
}

#[test]
fn diags_SM_g_g_loops_0() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/Standard_Model_UFO");
    let model = Model::from_base(UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap());
    let diag_gen = DiagramGenerator::new(&["g"], &["g"], 0, model, None).unwrap();
    assert_eq!(diag_gen.generate().len(), 1);
}

#[test]
fn diags_QCD_gauge_vacuum_diagrams_loops_4() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/Standard_Model_UFO");
    let model = Model::from_base(UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap());
    let mut s = DiagramSelector::new();
    s.select_coupling_power("QED", 0);
    s.add_topology_function(Arc::new(|topo| -> bool {
        !topo
            .edges_iter()
            .any(|e| e.momenta.as_ref().unwrap().iter().all(|x| *x == 0))
    }));
    s.add_custom_function(Arc::new(|d| {
        !d.propagators().any(|p| {
            let p: &UFOParticle = p.particle();
            p.id().abs() <= 6
        })
    }));
    let empty: &[&str] = &[];
    let diag_gen = DiagramGenerator::new(empty, empty, 4, model, Some(s)).unwrap();
    let diags = diag_gen.generate();
    assert_eq!(diags.len(), 65);
}

#[test]
fn diags_SM_bg_hb_loops_1_sign() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/Standard_Model_UFO");
    let model = Model::from_base(UFOModel::read(&path, ParseMethod::default()).unwrap().unwrap());
    let mut s = DiagramSelector::new();
    s.select_on_shell();
    s.select_self_loops(0);
    s.select_coupling_power("QCD", 3);
    for q in ["u", "d", "s", "c", "t", "u~", "d~", "s~", "c~", "t~"] {
        s.select_propagator_count(q, 0);
    }
    let diag_gen = DiagramGenerator::new(&["b", "g"], &["H", "b"], 1, model, Some(s)).unwrap();
    let diags = diag_gen.generate();
    assert_eq!(diags.len(), 13);
    for (i, d) in diags.views().enumerate() {
        if i == 5 || i == 6 {
            assert_eq!(d.sign(), -1);
        } else {
            assert_eq!(d.sign(), 1);
        }
    }
}

// #[test]
// fn diags_QCD_g_gg_loops_1_sign() {
//     let mut m = UFOModel::empty();
//     m.push_particle(21, "g", "g", 3, 8, "ZERO", "ZERO", "g", "g", 0., true, false, None);
//     m.push_particle(2, "u", "u~", 2, 3, "ZERO", "ZERO", "u", "u~", 2. / 3., true, false, None);
//     m.push_vertex(
//         "uug",
//         vec!["u", "u~", "g"],
//         vec![1, 0, 0],
//         FxHashMap::from_iter([("QCD", 1usize)].into_iter()),
//     )
//     .unwrap();
//     let diag_gen = DiagramGenerator::new(&["g"], &["g", "g"], 1, Model::from_base(m), None).unwrap();
//     let diags = diag_gen.generate();
//     assert_eq!(diags.len(), 2);
//     for d in diags.views() {
//         assert_eq!(d.sign(), -1);
//     }
// }
