use std::{error::Error, path::Path, time::Instant};

use feyngraph::{
    model::ufo::{ParseMethod, UFOModel},
    prelude::*,
};

fn main() -> Result<(), Box<dyn Error>> {
    let m = Model::from_base(
        UFOModel::read(&Path::new("tests/models/Standard_Model_UFO"), ParseMethod::default())
            .unwrap()
            .unwrap(),
    );
    let mut s = DiagramSelector::new();
    s.select_on_shell();
    s.select_tadpoles(0);
    let timer = Instant::now();
    let diags = generate_diagrams(&["g", "g"], &["g", "g", "g", "g"], 2, m, s)?;
    let time = timer.elapsed();
    println!(
        "Successfully generated {} diagrams in {:.3} seconds.",
        diags.len(),
        (time.as_millis() as f64) * 1E-3
    );
    Ok(())
}
