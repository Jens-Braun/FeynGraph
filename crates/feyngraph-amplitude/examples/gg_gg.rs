use std::path::PathBuf;

use expression::{Expression, LaTeXTranslator, Translator};
use feyngraph_amplitude::ToAmplitude;
use feyngraph_core::{DiagramSelector, generate_diagrams};
use model::Model;
use ufo::{ParseMethod, UFOAtom, UFOLaTeXDictionary, UFOModel};

fn main() {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    path.push("../../tests/models/QCD_UFO");
    let ufo = UFOModel::read(&path, ParseMethod::CPython).unwrap();
    ufo.emit().unwrap();
    let ufo = ufo.get().unwrap();
    let m = Model::from_base(ufo.clone());
    let diags = generate_diagrams(&["u", "u~"], &["u", "u~"], 0, m, DiagramSelector::new()).unwrap();
    let mut trans = LaTeXTranslator::new(&ufo);
    for d in diags.views() {
        let amp = d.to_amplitude();
        dbg!(&amp);
        let expr = if !amp.denominators.is_empty() {
            amp.numerator
                / amp
                    .denominators
                    .iter()
                    .map(|ip| {
                        Expression::Power(Box::new(ip.momentum.clone()), Box::new(Expression::IConst(2)))
                            - Expression::Power(Box::new(ip.mass.clone()), Box::new(Expression::IConst(2)))
                    })
                    .fold(Expression::IConst(1), |acc, x| acc * x)
        } else {
            amp.numerator
        };
        let amp_str =
            <LaTeXTranslator<UFOModel> as Translator<UFOAtom, UFOLaTeXDictionary>>::translate(&mut trans, &expr)
                .unwrap();
        println!("{}", amp_str);
    }
}
