use std::fmt::Write;

use feyngraph_core::diagram::{
    DiagramContainer,
    view::{DiagramView, LegView, PropagatorView, VertexView},
};
use feyngraph_model::{ModelBase, ParticleBase, VertexBase};

pub(crate) mod drawing;
pub mod feyncalc;
mod ffi;

pub(crate) trait ToWolfram {
    fn to_wolfram(&self, buf: &mut String);
}

impl<M: ModelBase> ToWolfram for DiagramContainer<M> {
    fn to_wolfram(&self, buf: &mut String) {
        buf.push('{');
        iterator(buf, self.views());
        buf.push('}');
    }
}

impl<'a, M: ModelBase> ToWolfram for DiagramView<'a, M> {
    fn to_wolfram(&self, buf: &mut String) {
        write!(
            buf,
            r#"Diagram[<|"Sign"->{},"Symmetry"->{},"In"->{{"#,
            self.sign(),
            self.symmetry_factor()
        )
        .unwrap();
        iterator(buf, self.incoming());
        buf.push_str(r#"},"Out"->{"#);
        iterator(buf, self.outgoing());
        buf.push_str(r#"},"Propagators"->{"#);
        iterator(buf, self.propagators());
        buf.push_str(r#"},"Vertices"->{"#);
        iterator(buf, self.vertices());
        buf.push_str("}|>]");
    }
}

impl<'a, M: ModelBase> ToWolfram for PropagatorView<'a, M> {
    fn to_wolfram(&self, buf: &mut String) {
        write!(
            buf,
            r#"Propagator[<|"Particle"->"{}","Vertices"->{{{},{}}},"Rays"->{{{},{}}},"Momentum"->{}|>]"#,
            self.particle().name(),
            self.vertex(0).id() + 1,
            self.vertex(1).id() + 1,
            self.ray_index_ordered(0) + 1,
            self.ray_index_ordered(1) + 1,
            self.momentum_str()
        )
        .unwrap();
    }
}

impl<'a, M: ModelBase> ToWolfram for LegView<'a, M> {
    fn to_wolfram(&self, buf: &mut String) {
        write!(
            buf,
            r#"Leg[<|"Particle"->"{}","Vertex"->{},"Ray"->{},"Momentum"->{}|>]"#,
            self.particle().name(),
            self.vertex().id() + 1,
            self.ray_index_ordered() + 1,
            self.momentum_str()
        )
        .unwrap();
    }
}

impl<'a, M: ModelBase> ToWolfram for VertexView<'a, M> {
    fn to_wolfram(&self, buf: &mut String) {
        write!(
            buf,
            r#"Vertex[<|"Id"->{},"Interaction"->"{}","Particles"->{{{}}}|>]"#,
            self.id() + 1,
            self.interaction().name(),
            self.interaction()
                .particles()
                .iter()
                .map(|s| format!(r#""{}""#, s.as_ref()))
                .collect::<Vec<_>>()
                .join(",")
        )
        .unwrap();
    }
}

fn iterator(buf: &mut String, iter: impl Iterator<Item = impl ToWolfram>) {
    let mut trail = false;
    for c in iter {
        c.to_wolfram(buf);
        buf.push(',');
        trail = true;
    }
    if trail {
        let _ = buf.pop();
    }
}
