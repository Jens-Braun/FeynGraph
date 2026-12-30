use std::{error::Error, path::Path, time::Instant};

use feyngraph::{
    drawing::DrawGrid,
    model::ufo::{ParseMethod, UFOModel},
    prelude::*,
    topology::TopologyGenerator,
};

fn main() -> Result<(), Box<dyn Error>> {
    let m = Model::from_base(
        UFOModel::read(&Path::new("tests/models/QCD_UFO"), ParseMethod::default())
            .unwrap()
            .unwrap(),
    );
    dbg!(&m);
    let timer = Instant::now();
    let topos = TopologyGenerator::new(4, 1, (&m).into(), None).generate();
    let time = timer.elapsed();
    println!(
        "Successfully generated {} topologies in {:.3} seconds.",
        topos.len(),
        (time.as_millis() as f64) * 1E-3
    );
    dbg!(&topos[2]);
    let s = DiagramSelector::new();
    let timer = Instant::now();
    let generator = DiagramGenerator::new(&["G", "G"], &["G", "G"], 1, m, Some(s)).unwrap();
    let diags = generator.generate();
    diags.draw_svg("diags.svg").unwrap();
    let time = timer.elapsed();
    println!(
        "Successfully generated {} diagrams in {:.3} seconds.",
        diags.len(),
        (time.as_millis() as f64) * 1E-3
    );
    Ok(())
}
