use crate::{LineStyle, ModelBase, ModelError, ParticleBase, ParticleDraw, VertexBase};
use log::warn;
use util::{HashMap, IndexMap, indexmap, map};

#[derive(Debug, Clone)]
pub struct SimpleModel {
    particles: IndexMap<String, SimpleParticle>,
    vertices: IndexMap<String, SimpleVertex>,
    couplings: Vec<String>,
}

impl SimpleModel {
    pub fn empty() -> Self {
        Self {
            particles: IndexMap::default(),
            vertices: IndexMap::default(),
            couplings: Vec::new(),
        }
    }

    pub fn push_particle(
        &mut self,
        name: impl Into<String>,
        anti_name: impl Into<String>,
        fermi: bool,
        style: LineStyle,
    ) {
        let id = self.particles.values().map(|p| p.id.abs()).max().unwrap_or(0) + 1;
        let name = name.into();
        let anti_name = anti_name.into();
        let particle = SimpleParticle::new(id, name.clone(), anti_name.clone(), fermi, style);
        let anti = (!particle.self_anti).then(|| particle.clone().into_anti());
        let mut replaced = Vec::new();
        replaced.extend(self.particles.insert(name.clone(), particle));
        if let Some(anti) = anti {
            replaced.extend(self.particles.insert(anti_name.clone(), anti));
        }
        for old in replaced {
            warn!("Particle `{}` already present in model, replacing.", old.name);
            if !old.self_anti
                && old.anti_name != name
                && old.anti_name != anti_name
                && self.particles.shift_remove(&old.anti_name).is_some()
            {
                warn!("Particle `{}` orphaned due to replacement, removing.", old.anti_name);
            }
        }
    }

    pub fn push_vertex(
        &mut self,
        name: impl Into<String>,
        particles: Vec<String>,
        couplings: HashMap<String, usize>,
        fermi_map: &[i64],
    ) -> Result<(), ModelError> {
        let name = name.into();
        for p in particles.iter() {
            if !self.particles.contains_key(p) {
                return Err(ModelError::particle_not_found(p));
            }
        }
        for c in couplings.keys() {
            if !self.couplings.contains(c) {
                self.couplings.push(c.clone());
            }
        }
        let v = SimpleVertex::new(name.clone(), particles, couplings, fermi_map);
        match self.vertices.insert(name.clone(), v) {
            None => (),
            Some(_) => log::warn!("Vertex {name} already present in model, replacing."),
        }
        Ok(())
    }
}

impl ModelBase for SimpleModel {
    type Particle = SimpleParticle;
    type Vertex = SimpleVertex;

    fn particle(&self, index: usize) -> &Self::Particle {
        &self.particles[index]
    }

    fn particle_by_name(&self, name: impl AsRef<str>) -> Result<&Self::Particle, ModelError> {
        return self
            .particles
            .get(name.as_ref())
            .ok_or_else(|| ModelError::particle_not_found(name.as_ref()));
    }

    fn particle_index_by_name(&self, name: impl AsRef<str>) -> Result<usize, ModelError> {
        return self
            .particles
            .get_index_of(name.as_ref())
            .ok_or_else(|| ModelError::particle_not_found(name.as_ref()));
    }

    fn vertex(&self, index: usize) -> &Self::Vertex {
        &self.vertices[index]
    }

    fn particles(&self) -> impl ExactSizeIterator<Item = &Self::Particle> {
        self.particles.values()
    }

    fn vertices(&self) -> impl ExactSizeIterator<Item = &Self::Vertex> {
        self.vertices.values()
    }

    fn couplings(&self) -> impl ExactSizeIterator<Item = impl AsRef<str>> {
        self.couplings.iter()
    }

    fn supports_sign(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone)]
pub struct SimpleParticle {
    id: i64,
    name: String,
    anti_name: String,
    self_anti: bool,
    fermi: bool,
    style: LineStyle,
}

impl SimpleParticle {
    fn new(id: i64, name: impl Into<String>, anti_name: impl Into<String>, fermi: bool, style: LineStyle) -> Self {
        let name = name.into();
        let anti_name = anti_name.into();
        let self_anti = name == anti_name;
        Self {
            id,
            name,
            anti_name,
            self_anti,
            fermi,
            style,
        }
    }

    pub fn into_anti(self) -> Self {
        Self {
            id: -self.id,
            name: self.anti_name,
            anti_name: self.name,
            self_anti: self.self_anti,
            fermi: self.fermi,
            style: self.style,
        }
    }
}

impl ParticleBase for SimpleParticle {
    fn name(&self) -> &str {
        &self.name
    }

    fn anti_name(&self) -> &str {
        &self.anti_name
    }

    fn id(&self) -> i64 {
        self.id
    }

    fn is_self_anti(&self) -> bool {
        self.self_anti
    }

    fn is_fermi(&self) -> bool {
        self.fermi
    }
}

impl ParticleDraw for SimpleParticle {
    fn display_name(&self) -> &str {
        &self.name
    }

    fn linestyle(&self) -> LineStyle {
        self.style
    }
}

#[derive(Debug, Clone)]
pub struct SimpleVertex {
    name: String,
    particles: Vec<String>,
    coupling_orders: HashMap<String, usize>,
    fermi_map: Vec<i64>,
}

impl SimpleVertex {
    fn new(
        name: impl Into<String>,
        particles: Vec<impl Into<String>>,
        coupling_orders: HashMap<String, usize>,
        fermi_map: &[i64],
    ) -> Self {
        Self {
            name: name.into(),
            particles: particles.into_iter().map(|p| p.into()).collect(),
            coupling_orders,
            fermi_map: fermi_map.to_owned(),
        }
    }
}

impl VertexBase for SimpleVertex {
    fn name(&self) -> &str {
        &self.name
    }

    fn particles(&self) -> &[impl AsRef<str>] {
        &self.particles
    }

    fn coupling_orders(&self) -> &HashMap<String, usize> {
        &self.coupling_orders
    }

    fn fermi_map(&self, in_ray: usize) -> i64 {
        self.fermi_map[in_ray]
    }
}

impl SimpleModel {
    pub fn qcd() -> Self {
        Self {
            particles: indexmap! {
                "u" .to_owned() => SimpleParticle::new(1,  "u",  "u~", true,  LineStyle::Straight),
                "u~".to_owned() => SimpleParticle::new(-1, "u~", "u",  true,  LineStyle::Straight),
                "c" .to_owned() => SimpleParticle::new(2,  "c",  "c~", true,  LineStyle::Straight),
                "c~".to_owned() => SimpleParticle::new(-2, "c~", "c",  true,  LineStyle::Straight),
                "t" .to_owned() => SimpleParticle::new(3,  "t",  "t~", true,  LineStyle::Straight),
                "t~".to_owned() => SimpleParticle::new(-3, "t~", "t",  true,  LineStyle::Straight),
                "g" .to_owned() => SimpleParticle::new(4,  "g",  "g",  false, LineStyle::Curly),
            },
            vertices: indexmap! {
                "V_1".to_owned() => SimpleVertex::new("V_1", vec!["g", "g", "g"],      map! { "QCD".to_owned() => 1 }, &[-1; 3]),
                "V_2".to_owned() => SimpleVertex::new("V_2", vec!["g", "g", "g", "g"], map! { "QCD".to_owned() => 2 }, &[-1; 4]),
                "V_3".to_owned() => SimpleVertex::new("V_3", vec!["u", "u~", "g"],     map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_4".to_owned() => SimpleVertex::new("V_4", vec!["c", "c~", "g"],     map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_5".to_owned() => SimpleVertex::new("V_5", vec!["t", "t~", "g"],     map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
            },
            couplings: vec!["QCD".to_owned()],
        }
    }

    pub fn sm() -> Self {
        Self {
            particles: indexmap! {
                "a"    .to_owned() => SimpleParticle::new(22,       "a",     "a",     false, LineStyle::Wavy),
                "Z"    .to_owned() => SimpleParticle::new(23,       "Z",     "Z",     false, LineStyle::Wavy),
                "W+"   .to_owned() => SimpleParticle::new(24,       "W+",    "W-",    false, LineStyle::Wavy),
                "W-"   .to_owned() => SimpleParticle::new(-24,      "W-",    "W+",    false, LineStyle::Wavy),
                "g"    .to_owned() => SimpleParticle::new(21,       "g",     "g",     false, LineStyle::Curly),
                "ghA"  .to_owned() => SimpleParticle::new(9000001,  "ghA",   "ghA~",  true,  LineStyle::Dotted),
                "ghA~" .to_owned() => SimpleParticle::new(-9000001, "ghA~",  "ghA",   true,  LineStyle::Dotted),
                "ghZ"  .to_owned() => SimpleParticle::new(9000002,  "ghZ",   "ghZ~",  true,  LineStyle::Dotted),
                "ghZ~" .to_owned() => SimpleParticle::new(-9000002, "ghZ~",  "ghZ",   true,  LineStyle::Dotted),
                "ghWp" .to_owned() => SimpleParticle::new(9000003,  "ghWp",  "ghWp~", true,  LineStyle::Dotted),
                "ghWp~".to_owned() => SimpleParticle::new(-9000003, "ghWp~", "ghWp",  true,  LineStyle::Dotted),
                "ghWm" .to_owned() => SimpleParticle::new(9000004,  "ghWm",  "ghWm~", true,  LineStyle::Dotted),
                "ghWm~".to_owned() => SimpleParticle::new(-9000004, "ghWm~", "ghWm",  true,  LineStyle::Dotted),
                "ghG"  .to_owned() => SimpleParticle::new(82,       "ghG",   "ghG~",  true,  LineStyle::Dotted),
                "ghG~" .to_owned() => SimpleParticle::new(-82,      "ghG~",  "ghG",   true,  LineStyle::Dotted),
                "ve"   .to_owned() => SimpleParticle::new(12,       "ve",    "ve~",   true,  LineStyle::Straight),
                "ve~"  .to_owned() => SimpleParticle::new(-12,      "ve~",   "ve",    true,  LineStyle::Straight),
                "vm"   .to_owned() => SimpleParticle::new(14,       "vm",    "vm~",   true,  LineStyle::Straight),
                "vm~"  .to_owned() => SimpleParticle::new(-14,      "vm~",   "vm",    true,  LineStyle::Straight),
                "vt"   .to_owned() => SimpleParticle::new(16,       "vt",    "vt~",   true,  LineStyle::Straight),
                "vt~"  .to_owned() => SimpleParticle::new(-16,      "vt~",   "vt",    true,  LineStyle::Straight),
                "e-"   .to_owned() => SimpleParticle::new(11,       "e-",    "e+",    true,  LineStyle::Straight),
                "e+"   .to_owned() => SimpleParticle::new(-11,      "e+",    "e-",    true,  LineStyle::Straight),
                "mu-"  .to_owned() => SimpleParticle::new(13,       "mu-",   "mu+",   true,  LineStyle::Straight),
                "mu+"  .to_owned() => SimpleParticle::new(-13,      "mu+",   "mu-",   true,  LineStyle::Straight),
                "ta-"  .to_owned() => SimpleParticle::new(15,       "ta-",   "ta+",   true,  LineStyle::Straight),
                "ta+"  .to_owned() => SimpleParticle::new(-15,      "ta+",   "ta-",   true,  LineStyle::Straight),
                "u"    .to_owned() => SimpleParticle::new(2,        "u",     "u~",    true,  LineStyle::Straight),
                "u~"   .to_owned() => SimpleParticle::new(-2,       "u~",    "u",     true,  LineStyle::Straight),
                "c"    .to_owned() => SimpleParticle::new(4,        "c",     "c~",    true,  LineStyle::Straight),
                "c~"   .to_owned() => SimpleParticle::new(-4,       "c~",    "c",     true,  LineStyle::Straight),
                "t"    .to_owned() => SimpleParticle::new(6,        "t",     "t~",    true,  LineStyle::Straight),
                "t~"   .to_owned() => SimpleParticle::new(-6,       "t~",    "t",     true,  LineStyle::Straight),
                "d"    .to_owned() => SimpleParticle::new(1,        "d",     "d~",    true,  LineStyle::Straight),
                "d~"   .to_owned() => SimpleParticle::new(-1,       "d~",    "d",     true,  LineStyle::Straight),
                "s"    .to_owned() => SimpleParticle::new(3,        "s",     "s~",    true,  LineStyle::Straight),
                "s~"   .to_owned() => SimpleParticle::new(-3,       "s~",    "s",     true,  LineStyle::Straight),
                "b"    .to_owned() => SimpleParticle::new(5,        "b",     "b~",    true,  LineStyle::Straight),
                "b~"   .to_owned() => SimpleParticle::new(-5,       "b~",    "b",     true,  LineStyle::Straight),
                "H"    .to_owned() => SimpleParticle::new(25,       "H",     "H",     false, LineStyle::Dashed),
                "G0"   .to_owned() => SimpleParticle::new(250,      "G0",    "G0",    false, LineStyle::Dashed),
                "G+"   .to_owned() => SimpleParticle::new(251,      "G+",    "G-",    false, LineStyle::Dashed),
                "G-"   .to_owned() => SimpleParticle::new(-251,     "G-",    "G+",    false, LineStyle::Dashed),
            },
            vertices: indexmap! {
                // QCD gauge self-interactions
                "V_1"  .to_owned() => SimpleVertex::new("V_1",   vec!["g", "g", "g"],          map! { "QCD".to_owned() => 1 }, &[-1; 3]),
                "V_2"  .to_owned() => SimpleVertex::new("V_2",   vec!["g", "g", "g", "g"],     map! { "QCD".to_owned() => 2 }, &[-1; 4]),
                // electroweak gauge self-interactions
                "V_3"  .to_owned() => SimpleVertex::new("V_3",   vec!["a", "W+", "W-"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_4"  .to_owned() => SimpleVertex::new("V_4",   vec!["a", "a", "W+", "W-"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_5"  .to_owned() => SimpleVertex::new("V_5",   vec!["W+", "W-", "Z"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_6"  .to_owned() => SimpleVertex::new("V_6",   vec!["W+", "W+", "W-", "W-"], map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_7"  .to_owned() => SimpleVertex::new("V_7",   vec!["a", "W+", "W-", "Z"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_8"  .to_owned() => SimpleVertex::new("V_8",   vec!["W+", "W-", "Z", "Z"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                // scalar self-interactions
                "V_9"  .to_owned() => SimpleVertex::new("V_9",   vec!["G0", "G0", "G0", "G0"], map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_10" .to_owned() => SimpleVertex::new("V_10",  vec!["G0", "G0", "G+", "G-"], map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_11" .to_owned() => SimpleVertex::new("V_11",  vec!["G+", "G+", "G-", "G-"], map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_12" .to_owned() => SimpleVertex::new("V_12",  vec!["G0", "G0", "H", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_13" .to_owned() => SimpleVertex::new("V_13",  vec!["G+", "G-", "H", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_14" .to_owned() => SimpleVertex::new("V_14",  vec!["H", "H", "H", "H"],     map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_15" .to_owned() => SimpleVertex::new("V_15",  vec!["G0", "G0", "H"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_16" .to_owned() => SimpleVertex::new("V_16",  vec!["G+", "G-", "H"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_17" .to_owned() => SimpleVertex::new("V_17",  vec!["H", "H", "H"],          map! { "QED".to_owned() => 1 }, &[-1; 3]),
                // gauge-scalar interactions
                "V_18" .to_owned() => SimpleVertex::new("V_18",  vec!["a", "a", "G+", "G-"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_19" .to_owned() => SimpleVertex::new("V_19",  vec!["a", "G+", "G-"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_20" .to_owned() => SimpleVertex::new("V_20",  vec!["a", "W+", "G0", "G-"],  map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_21" .to_owned() => SimpleVertex::new("V_21",  vec!["a", "W+", "G-", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_22" .to_owned() => SimpleVertex::new("V_22",  vec!["a", "W+", "G-"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_23" .to_owned() => SimpleVertex::new("V_23",  vec!["W+", "G0", "G-"],       map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_24" .to_owned() => SimpleVertex::new("V_24",  vec!["W+", "G-", "H"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_25" .to_owned() => SimpleVertex::new("V_25",  vec!["a", "W-", "G0", "G+"],  map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_26" .to_owned() => SimpleVertex::new("V_26",  vec!["a", "W-", "G+", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_27" .to_owned() => SimpleVertex::new("V_27",  vec!["a", "W-", "G+"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_28" .to_owned() => SimpleVertex::new("V_28",  vec!["W-", "G0", "G+"],       map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_29" .to_owned() => SimpleVertex::new("V_29",  vec!["W-", "G+", "H"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_30" .to_owned() => SimpleVertex::new("V_30",  vec!["W+", "W-", "G0", "G0"], map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_31" .to_owned() => SimpleVertex::new("V_31",  vec!["W+", "W-", "G+", "G-"], map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_32" .to_owned() => SimpleVertex::new("V_32",  vec!["W+", "W-", "H", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_33" .to_owned() => SimpleVertex::new("V_33",  vec!["W+", "W-", "H"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_34" .to_owned() => SimpleVertex::new("V_34",  vec!["a", "Z", "G+", "G-"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_35" .to_owned() => SimpleVertex::new("V_35",  vec!["Z", "G0", "H"],         map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_36" .to_owned() => SimpleVertex::new("V_36",  vec!["Z", "G+", "G-"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_37" .to_owned() => SimpleVertex::new("V_37",  vec!["W+", "Z", "G0", "G-"],  map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_38" .to_owned() => SimpleVertex::new("V_38",  vec!["W+", "Z", "G-", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_39" .to_owned() => SimpleVertex::new("V_39",  vec!["W+", "Z", "G-"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_40" .to_owned() => SimpleVertex::new("V_40",  vec!["W-", "Z", "G0", "G+"],  map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_41" .to_owned() => SimpleVertex::new("V_41",  vec!["W-", "Z", "G+", "H"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_42" .to_owned() => SimpleVertex::new("V_42",  vec!["W-", "Z", "G+"],        map! { "QED".to_owned() => 1 }, &[-1; 3]),
                "V_43" .to_owned() => SimpleVertex::new("V_43",  vec!["Z", "Z", "G0", "G0"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_44" .to_owned() => SimpleVertex::new("V_44",  vec!["Z", "Z", "G+", "G-"],   map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_45" .to_owned() => SimpleVertex::new("V_45",  vec!["Z", "Z", "H", "H"],     map! { "QED".to_owned() => 2 }, &[-1; 4]),
                "V_46" .to_owned() => SimpleVertex::new("V_46",  vec!["Z", "Z", "H"],          map! { "QED".to_owned() => 1 }, &[-1; 3]),
                // fermion-gauge interactions
                "V_47" .to_owned() => SimpleVertex::new("V_47",  vec!["e-", "e+", "a"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_48" .to_owned() => SimpleVertex::new("V_48",  vec!["mu-", "mu+", "a"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_49" .to_owned() => SimpleVertex::new("V_49",  vec!["ta-", "ta+", "a"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_50" .to_owned() => SimpleVertex::new("V_50",  vec!["u", "u~", "a"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_51" .to_owned() => SimpleVertex::new("V_51",  vec!["c", "c~", "a"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_52" .to_owned() => SimpleVertex::new("V_52",  vec!["t", "t~", "a"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_53" .to_owned() => SimpleVertex::new("V_53",  vec!["d", "d~", "a"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_54" .to_owned() => SimpleVertex::new("V_54",  vec!["s", "s~", "a"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_55" .to_owned() => SimpleVertex::new("V_55",  vec!["b", "b~", "a"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_56" .to_owned() => SimpleVertex::new("V_56",  vec!["u", "u~", "g"],         map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_57" .to_owned() => SimpleVertex::new("V_57",  vec!["c", "c~", "g"],         map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_58" .to_owned() => SimpleVertex::new("V_58",  vec!["t", "t~", "g"],         map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_59" .to_owned() => SimpleVertex::new("V_59",  vec!["d", "d~", "g"],         map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_60" .to_owned() => SimpleVertex::new("V_60",  vec!["s", "s~", "g"],         map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_61" .to_owned() => SimpleVertex::new("V_61",  vec!["b", "b~", "g"],         map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
                "V_62" .to_owned() => SimpleVertex::new("V_62",  vec!["d", "u~", "W+"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_63" .to_owned() => SimpleVertex::new("V_63",  vec!["s", "c~", "W+"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_64" .to_owned() => SimpleVertex::new("V_64",  vec!["b", "t~", "W+"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_65" .to_owned() => SimpleVertex::new("V_65",  vec!["u", "d~", "W-"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_66" .to_owned() => SimpleVertex::new("V_66",  vec!["c", "s~", "W-"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_67" .to_owned() => SimpleVertex::new("V_67",  vec!["t", "b~", "W-"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_68" .to_owned() => SimpleVertex::new("V_68",  vec!["e-", "ve~", "W+"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_69" .to_owned() => SimpleVertex::new("V_69",  vec!["mu-", "vm~", "W+"],     map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_70" .to_owned() => SimpleVertex::new("V_70",  vec!["ta-", "vt~", "W+"],     map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_71" .to_owned() => SimpleVertex::new("V_71",  vec!["ve", "e+", "W-"],       map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_72" .to_owned() => SimpleVertex::new("V_72",  vec!["vm", "mu+", "W-"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_73" .to_owned() => SimpleVertex::new("V_73",  vec!["vt", "ta+", "W-"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_74" .to_owned() => SimpleVertex::new("V_74",  vec!["u", "u~", "Z"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_75" .to_owned() => SimpleVertex::new("V_75",  vec!["c", "c~", "Z"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_76" .to_owned() => SimpleVertex::new("V_76",  vec!["t", "t~", "Z"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_77" .to_owned() => SimpleVertex::new("V_77",  vec!["d", "d~", "Z"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_78" .to_owned() => SimpleVertex::new("V_78",  vec!["s", "s~", "Z"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_79" .to_owned() => SimpleVertex::new("V_79",  vec!["b", "b~", "Z"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_80" .to_owned() => SimpleVertex::new("V_80",  vec!["ve", "ve~", "Z"],       map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_81" .to_owned() => SimpleVertex::new("V_81",  vec!["vm", "vm~", "Z"],       map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_82" .to_owned() => SimpleVertex::new("V_82",  vec!["vt", "vt~", "Z"],       map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_83" .to_owned() => SimpleVertex::new("V_83",  vec!["e-", "e+", "Z"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_84" .to_owned() => SimpleVertex::new("V_84",  vec!["mu-", "mu+", "Z"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_85" .to_owned() => SimpleVertex::new("V_85",  vec!["ta-", "ta+", "Z"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                // fermion-scalar (Yukawa) interactions
                "V_86" .to_owned() => SimpleVertex::new("V_86",  vec!["t", "b~", "G-"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_87" .to_owned() => SimpleVertex::new("V_87",  vec!["b", "b~", "G0"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_88" .to_owned() => SimpleVertex::new("V_88",  vec!["b", "b~", "H"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_89" .to_owned() => SimpleVertex::new("V_89",  vec!["vt", "ta+", "G-"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_90" .to_owned() => SimpleVertex::new("V_90",  vec!["ta-", "ta+", "G0"],     map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_91" .to_owned() => SimpleVertex::new("V_91",  vec!["ta-", "ta+", "H"],      map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_92" .to_owned() => SimpleVertex::new("V_92",  vec!["b", "t~", "G+"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_93" .to_owned() => SimpleVertex::new("V_93",  vec!["t", "t~", "G0"],        map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_94" .to_owned() => SimpleVertex::new("V_94",  vec!["t", "t~", "H"],         map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_95" .to_owned() => SimpleVertex::new("V_95",  vec!["ta-", "vt~", "G+"],     map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                // ghost interactions
                "V_96" .to_owned() => SimpleVertex::new("V_96",  vec!["ghA~", "ghWm", "W+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_97" .to_owned() => SimpleVertex::new("V_97",  vec!["ghA~", "ghWp", "W-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_98" .to_owned() => SimpleVertex::new("V_98",  vec!["ghWm~", "ghA", "G-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_99" .to_owned() => SimpleVertex::new("V_99",  vec!["ghWm~", "ghA", "W-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_100".to_owned() => SimpleVertex::new("V_100", vec!["ghWm~", "ghWm", "G0"],  map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_101".to_owned() => SimpleVertex::new("V_101", vec!["ghWm~", "ghWm", "H"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_102".to_owned() => SimpleVertex::new("V_102", vec!["ghWm~", "ghWm", "a"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_103".to_owned() => SimpleVertex::new("V_103", vec!["ghWm~", "ghWm", "Z"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_104".to_owned() => SimpleVertex::new("V_104", vec!["ghWm~", "ghZ", "G-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_105".to_owned() => SimpleVertex::new("V_105", vec!["ghWm~", "ghZ", "W-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_106".to_owned() => SimpleVertex::new("V_106", vec!["ghWp~", "ghA", "G+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_107".to_owned() => SimpleVertex::new("V_107", vec!["ghWp~", "ghA", "W+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_108".to_owned() => SimpleVertex::new("V_108", vec!["ghWp~", "ghWp", "G0"],  map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_109".to_owned() => SimpleVertex::new("V_109", vec!["ghWp~", "ghWp", "H"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_110".to_owned() => SimpleVertex::new("V_110", vec!["ghWp~", "ghWp", "a"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_111".to_owned() => SimpleVertex::new("V_111", vec!["ghWp~", "ghWp", "Z"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_112".to_owned() => SimpleVertex::new("V_112", vec!["ghWp~", "ghZ", "G+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_113".to_owned() => SimpleVertex::new("V_113", vec!["ghWp~", "ghZ", "W+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_114".to_owned() => SimpleVertex::new("V_114", vec!["ghZ~", "ghWm", "G+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_115".to_owned() => SimpleVertex::new("V_115", vec!["ghZ~", "ghWm", "W+"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_116".to_owned() => SimpleVertex::new("V_116", vec!["ghZ~", "ghWp", "G-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_117".to_owned() => SimpleVertex::new("V_117", vec!["ghZ~", "ghWp", "W-"],   map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_118".to_owned() => SimpleVertex::new("V_118", vec!["ghZ~", "ghZ", "H"],     map! { "QED".to_owned() => 1 }, &[1, 0, -1]),
                "V_119".to_owned() => SimpleVertex::new("V_119", vec!["ghG~", "ghG", "g"],     map! { "QCD".to_owned() => 1 }, &[1, 0, -1]),
            },
            couplings: vec!["QCD".to_owned(), "QED".to_owned()],
        }
    }
}
