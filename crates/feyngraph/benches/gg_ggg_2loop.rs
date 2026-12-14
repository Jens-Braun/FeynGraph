use std::path::Path;

use criterion::{Criterion, criterion_group, criterion_main};
use feyngraph::{
    model::ufo::{ParseMethod, UFOModel},
    prelude::*,
};

fn diag_gen_gg_ggg_2loop(c: &mut Criterion) {
    let model = Model::from_base(
        UFOModel::read(&Path::new("tests/models/Standard_Model_UFO"), ParseMethod::default())
            .unwrap()
            .unwrap(),
    );
    let mut s = DiagramSelector::new();
    s.select_self_loops(2);
    let diag_gen = DiagramGenerator::new(&["g"; 2], &["g"; 3], 2, model, Some(s)).unwrap();
    c.bench_function("gg -> ggg @ 2-loops", |b| b.iter(|| diag_gen.count()));
}

criterion_group!(
    name = benches;
    config = Criterion::default().sample_size(10);
    targets = diag_gen_gg_ggg_2loop
);
criterion_main!(benches);
