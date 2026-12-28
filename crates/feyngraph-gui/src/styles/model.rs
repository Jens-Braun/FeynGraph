use model::{LineStyle, ModelBase, ParticleBase, ParticleDraw, VertexBase};

pub struct Particle {
    pub name: String,
    pub line: LineStyle,
    pub is_anti: bool,
    pub anti_particle: Option<usize>,
}

pub struct Vertex {
    pub name: String,
    pub particles: Vec<usize>,
}

pub struct Components {
    pub particles: Vec<Particle>,
    pub vertices: Vec<Vertex>,
}

impl Components {
    pub fn new<M: ModelBase>(model: &M) -> Self
    where
        M::Particle: ParticleDraw,
    {
        let index = |name: &str| {
            model
                .particle_index_by_name(name)
                .expect("The model contains all of its particles")
        };
        Self {
            particles: model
                .particles()
                .map(|particle| Particle {
                    name: particle.name().to_owned(),
                    line: particle.linestyle(),
                    is_anti: particle.is_anti(),
                    anti_particle: (!particle.is_self_anti()).then(|| index(particle.anti_name())),
                })
                .collect(),
            vertices: model
                .vertices()
                .map(|vertex| Vertex {
                    name: vertex.name().to_owned(),
                    particles: vertex
                        .particles()
                        .iter()
                        .map(|particle| index(particle.as_ref()))
                        .collect(),
                })
                .collect(),
        }
    }
}
