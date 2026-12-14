use model::{LineStyle, ParticleBase, ParticleDraw};

#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Particle {
    pub pdg_code: i64,
    pub name: String,
    pub anti_name: String,
    pub spin: i64,
    pub color: i64,
    pub mass: String,
    pub width: String,
    pub texname: String,
    pub anti_texname: String,
    pub charge: f64,
    pub line: LineStyle,
    pub propagating: bool,
    pub goldstone: bool,
    // counterterm: Option<?> // The `counterterm` field is mentioned in the UFO2 paper, but never properly defined or used
    pub propagator: Option<String>,

    pub self_anti: bool,
    pub fermi: bool,
}

impl Particle {
    pub fn into_anti(self) -> Self {
        Particle {
            pdg_code: -self.pdg_code,
            name: self.anti_name,
            anti_name: self.name,
            spin: self.spin,
            color: -self.color,
            mass: self.mass,
            width: self.width,
            texname: self.anti_texname,
            anti_texname: self.texname,
            charge: -self.charge,
            line: self.line,
            propagating: self.propagating,
            goldstone: self.goldstone,
            propagator: self.propagator,
            self_anti: self.self_anti,
            fermi: self.fermi,
        }
    }
}

impl ParticleBase for Particle {
    fn name(&self) -> &str {
        &self.name
    }

    fn anti_name(&self) -> &str {
        &self.anti_name
    }

    fn id(&self) -> i64 {
        self.pdg_code
    }

    fn is_self_anti(&self) -> bool {
        self.self_anti
    }

    fn is_fermi(&self) -> bool {
        self.fermi
    }
}

impl ParticleDraw for Particle {
    fn display_name(&self) -> &str {
        &self.texname
    }

    fn linestyle(&self) -> model::LineStyle {
        self.line
    }
}
