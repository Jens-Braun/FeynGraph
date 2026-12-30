use std::fmt::Display;

use expression::Expression;
use feyngraph_core::diagram::view::{DiagramView, PropagatorView};
use model::{
    ParticleBase, VertexBase,
    analytic::{AmplitudeAtom, AnalyticModel, AnalyticParticle, AnalyticVertex, Direction},
};

mod sort_chains;

pub trait ToAmplitude<M: AnalyticModel> {
    fn to_amplitude(&self) -> Amplitude<M>;
}

#[derive(Debug)]
pub struct Amplitude<M: AnalyticModel> {
    pub numerator: Expression<M::Atom>,
    pub denominators: Vec<InvProp<M>>,
}
impl<M: AnalyticModel> Display for Amplitude<M>
where
    M::Atom: Display,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Scattering Amplitude {{
    numerator: {},
    denominators: {}
}}",
            self.numerator,
            format!(
                "[{}]",
                self.denominators
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        )
    }
}

#[derive(Debug)]
pub struct InvProp<M: AnalyticModel> {
    pub momentum: Expression<M::Atom>,
    pub mass: Expression<M::Atom>,
}
impl<M: AnalyticModel> Display for InvProp<M>
where
    M::Atom: Display,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} - {}", self.momentum, self.mass)
    }
}

impl<'d, M: AnalyticModel> ToAmplitude<M> for DiagramView<'d, M> {
    fn to_amplitude(&self) -> Amplitude<M> {
        let mut internal_offset: i64 = -1;
        let mut numerator = Expression::IConst(self.sign() as i64) / Expression::IConst(self.symmetry_factor() as i64);
        for l in self.incoming() {
            numerator *= l
                .particle()
                .external_spinor(l.id() + 1, Direction::Incoming, &mut internal_offset);
        }
        for l in self.outgoing() {
            numerator *= l
                .particle()
                .external_spinor(l.id() + 1, Direction::Outgoing, &mut internal_offset);
        }
        let mut ray_map = Vec::new();
        for v in self.vertices() {
            let mut rays = vec![-1; v.interaction().degree()];
            v.propagators_ordered().for_each(|p| {
                if let Some(l) = p.left() {
                    rays[l.ray_index_ordered()] = l.id() as i64 + 1;
                }
            });
            let mut ray_momenta = Vec::new();
            for (e, p) in rays.iter_mut().zip(v.propagators_ordered()) {
                if *e < 0 {
                    *e = internal_offset;
                    internal_offset -= 1;
                }
                ray_momenta.push((*e, p.either(|l| l.momentum(), |p| p.momentum())));
            }
            let mut structure = v.interaction().structure(&rays, &mut internal_offset, self.model());
            substitute_ray_momenta(&mut structure, &ray_momenta);
            numerator *= structure;
            ray_map.push(rays);
        }
        for p in self.propagators() {
            let mut rays = [
                ray_map[p.vertex(0).id()][p.ray_index_ordered(0)],
                ray_map[p.vertex(1).id()][p.ray_index_ordered(1)],
            ];
            let momentum = if p.particle().is_anti() {
                p.invert().momentum_expr(internal_offset)
            } else {
                rays = [rays[1], rays[0]];
                p.momentum_expr(internal_offset)
            };
            numerator *= p.particle().propagator_numerator(rays, momentum, &mut internal_offset)
        }
        let denominators = self
            .propagators()
            .map(|p| {
                let p = InvProp {
                    momentum: p.momentum_expr(internal_offset),
                    mass: p.particle().mass(),
                };
                internal_offset -= 1;
                p
            })
            .collect();
        Amplitude { numerator, denominators }
    }
}

trait MomentumExpr<M: AnalyticModel> {
    fn momentum_expr(&self, lorentz_index: i64) -> Expression<M::Atom>;
}
impl<M: AnalyticModel> MomentumExpr<M> for PropagatorView<'_, M> {
    fn momentum_expr(&self, lorentz_index: i64) -> Expression<<M as AnalyticModel>::Atom> {
        momentum_sum::<M::Atom>(&self.momentum(), lorentz_index)
    }
}

fn momentum_sum<A: AmplitudeAtom>(momentum: &[i8], lorentz_index: i64) -> Expression<A> {
    let mut exprs = momentum
        .iter()
        .enumerate()
        .filter_map(|(i, x)| match *x {
            0 => None,
            1 => Some(A::momentum(lorentz_index, i as i64 + 1)),
            x => Some(Expression::IConst(x as i64) * A::momentum(lorentz_index, i as i64 + 1)),
        })
        .collect::<Vec<_>>();
    match exprs.len() {
        0 => Expression::IConst(0),
        1 => exprs.pop().unwrap(),
        _ => Expression::Sum(exprs),
    }
}

fn substitute_ray_momenta<A: AmplitudeAtom>(expr: &mut Expression<A>, ray_momenta: &[(i64, Vec<i8>)]) {
    match expr {
        Expression::IConst(_) | Expression::FConst(_) => (),
        Expression::Atom(a) => {
            if let Some((lorentz_index, ray)) = a.ray_momentum()
                && let Some((_, momentum)) = ray_momenta.iter().find(|(r, _)| *r == ray)
            {
                *expr = momentum_sum(momentum, lorentz_index);
            }
        }
        Expression::Inverse(e) => substitute_ray_momenta(e, ray_momenta),
        Expression::Power(x, e) => {
            substitute_ray_momenta(x, ray_momenta);
            substitute_ray_momenta(e, ray_momenta);
        }
        Expression::Sum(exprs) | Expression::Product(exprs) | Expression::Function { exprs, .. } => {
            exprs.iter_mut().for_each(|e| substitute_ray_momenta(e, ray_momenta));
        }
    }
}
