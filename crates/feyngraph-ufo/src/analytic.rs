use std::fmt::{Display, Write};

use expression::{Dictionary, Expression, ExpressionAtom, LaTeXTranslator, ReplaceIndices};
use model::{
    ParticleBase,
    analytic::{AmplitudeAtom, AnalyticModel, AnalyticParticle, AnalyticVertex, ChainIndices, Direction},
};
use util::unicode::{index_sub, index_super};

use crate::{
    UFOModel,
    components::{ColorAtom, CouplingValue, LorentzAtom, ParameterAtom, Particle, Vertex},
};

impl AnalyticModel for UFOModel {
    type Atom = UFOAtom;
}

#[derive(PartialEq, PartialOrd, Clone, Debug)]
pub enum ExternalAtom {
    U(i64, i64, String),
    Ubar(i64, i64, String),
    V(i64, i64, String),
    Vbar(i64, i64, String),
    Epsilon(i64, i64),
    EpsilonConj(i64, i64),
}

impl ReplaceIndices for ExternalAtom {
    fn replace_indices(&mut self, queries: &[i64], targets: &[i64]) {
        let rep = |x: &mut i64, q: &[i64], t: &[i64]| -> Option<i64> {
            for (i, j) in q.iter().zip(t) {
                if *x == *i {
                    return Some(*j);
                }
            }
            None
        };
        match self {
            Self::U(i, j, _)
            | Self::Ubar(i, j, _)
            | Self::V(i, j, _)
            | Self::Vbar(i, j, _)
            | Self::Epsilon(i, j)
            | Self::EpsilonConj(i, j) => {
                let i_n = rep(i, queries, targets);
                let j_n = rep(j, queries, targets);
                if let Some(i_n) = i_n {
                    *i = i_n
                }
                if let Some(j_n) = j_n {
                    *j = j_n
                }
            }
        }
    }
}

impl std::fmt::Display for ExternalAtom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::U(s, i, _) => write!(f, "u{}(p{})", index_sub(*s), index_sub(*i)),
            Self::Ubar(s, i, _) => write!(f, "u\u{0305}{}(p{})", index_sub(*s), index_sub(*i)),
            Self::V(s, i, _) => write!(f, "v{}(p{})", index_sub(*s), index_sub(*i)),
            Self::Vbar(s, i, _) => write!(f, "v\u{0305}{}(p{})", index_sub(*s), index_sub(*i)),
            Self::Epsilon(mu, i) => write!(f, "ε{}(p{})", index_super(*mu), index_sub(*i)),
            Self::EpsilonConj(mu, i) => write!(f, "ε⁺{}(p{})", index_super(*mu), index_sub(*i)),
        }
    }
}

impl ExpressionAtom for ExternalAtom {}

#[derive(Debug, Clone, PartialEq, PartialOrd)]
pub enum UFOAtom {
    Parameter(ParameterAtom),
    Color(ColorAtom),
    Lorentz(LorentzAtom),
    External(ExternalAtom),
}

impl Display for UFOAtom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lorentz(expr) => write!(f, "{}", expr),
            Self::Color(expr) => write!(f, "{}", expr),
            Self::Parameter(expr) => write!(f, "{}", expr),
            Self::External(expr) => write!(f, "{}", expr),
        }
    }
}

impl UFOAtom {
    fn wrap_parameter(expr: Expression<ParameterAtom>) -> Expression<Self> {
        match expr {
            Expression::IConst(i) => Expression::IConst(i),
            Expression::FConst(f) => Expression::FConst(f),
            Expression::Atom(a) => Expression::Atom(Self::Parameter(a)),
            Expression::Inverse(expr) => Expression::Inverse(Box::new(Self::wrap_parameter(*expr))),
            Expression::Power(x, e) => {
                Expression::Power(Box::new(Self::wrap_parameter(*x)), Box::new(Self::wrap_parameter(*e)))
            }
            Expression::Function { module, name, exprs } => Expression::Function {
                module,
                name,
                exprs: exprs.into_iter().map(|e| Self::wrap_parameter(e)).collect(),
            },
            Expression::Sum(exprs) => Expression::Sum(exprs.into_iter().map(|e| Self::wrap_parameter(e)).collect()),
            Expression::Product(exprs) => {
                Expression::Product(exprs.into_iter().map(|e| Self::wrap_parameter(e)).collect())
            }
        }
    }

    fn wrap_color(expr: Expression<ColorAtom>) -> Expression<Self> {
        match expr {
            Expression::IConst(i) => Expression::IConst(i),
            Expression::FConst(f) => Expression::FConst(f),
            Expression::Atom(a) => Expression::Atom(Self::Color(a)),
            Expression::Inverse(expr) => Expression::Inverse(Box::new(Self::wrap_color(*expr))),
            Expression::Power(x, e) => {
                Expression::Power(Box::new(Self::wrap_color(*x)), Box::new(Self::wrap_color(*e)))
            }
            Expression::Function { module, name, exprs } => Expression::Function {
                module,
                name,
                exprs: exprs.into_iter().map(|e| Self::wrap_color(e)).collect(),
            },
            Expression::Sum(exprs) => Expression::Sum(exprs.into_iter().map(|e| Self::wrap_color(e)).collect()),
            Expression::Product(exprs) => Expression::Product(exprs.into_iter().map(|e| Self::wrap_color(e)).collect()),
        }
    }

    fn wrap_lorentz(expr: Expression<LorentzAtom>) -> Expression<Self> {
        match expr {
            Expression::IConst(i) => Expression::IConst(i),
            Expression::FConst(f) => Expression::FConst(f),
            Expression::Atom(a) => Expression::Atom(Self::Lorentz(a)),
            Expression::Inverse(expr) => Expression::Inverse(Box::new(Self::wrap_lorentz(*expr))),
            Expression::Power(x, e) => {
                Expression::Power(Box::new(Self::wrap_lorentz(*x)), Box::new(Self::wrap_lorentz(*e)))
            }
            Expression::Function { module, name, exprs } => Expression::Function {
                module,
                name,
                exprs: exprs.into_iter().map(|e| Self::wrap_lorentz(e)).collect(),
            },
            Expression::Sum(exprs) => Expression::Sum(exprs.into_iter().map(|e| Self::wrap_lorentz(e)).collect()),
            Expression::Product(exprs) => {
                Expression::Product(exprs.into_iter().map(|e| Self::wrap_lorentz(e)).collect())
            }
        }
    }

    pub fn color_delta(&self) -> Option<(i64, i64)> {
        match self {
            Self::Color(ColorAtom::Identity(i, j)) => Some((*i, *j)),
            _ => None,
        }
    }

    pub fn lorentz_delta(&self) -> Option<(i64, i64)> {
        match self {
            Self::Lorentz(LorentzAtom::Identity(i, j) | LorentzAtom::IdentityL(i, j) | LorentzAtom::Metric(i, j)) => {
                Some((*i, *j))
            }
            _ => None,
        }
    }
}

impl ExpressionAtom for UFOAtom {}

impl ReplaceIndices for UFOAtom {
    fn replace_indices(&mut self, queries: &[i64], targets: &[i64]) {
        match self {
            Self::Parameter(_) => (),
            Self::Lorentz(l) => l.replace_indices(queries, targets),
            Self::Color(c) => c.replace_indices(queries, targets),
            Self::External(e) => e.replace_indices(queries, targets),
        }
    }
}

impl ChainIndices for UFOAtom {
    fn chain_indices(&self) -> Option<(i64, i64)> {
        match self {
            Self::Color(_) | Self::Parameter(_) => None,
            Self::External(a) => match a {
                ExternalAtom::Ubar(s, _, _) | ExternalAtom::Vbar(s, _, _) => Some((0, *s)),
                ExternalAtom::U(s, _, _) | ExternalAtom::V(s, _, _) => Some((*s, 0)),
                _ => None,
            },
            Self::Lorentz(a) => match a {
                LorentzAtom::IdentityL(..)
                | LorentzAtom::Metric(..)
                | LorentzAtom::P(..)
                | LorentzAtom::Epsilon(..) => return None,
                LorentzAtom::Identity(i, j)
                | LorentzAtom::Gamma(_, i, j)
                | LorentzAtom::Gamma5(i, j)
                | LorentzAtom::ProjM(i, j)
                | LorentzAtom::ProjP(i, j)
                | LorentzAtom::Sigma(.., i, j)
                | LorentzAtom::C(i, j) => return Some((*i, *j)),
            },
        }
    }
}

impl AmplitudeAtom for UFOAtom {
    fn momentum(lorentz_index: i64, momentum_index: i64) -> Expression<Self> {
        Expression::Atom(Self::Lorentz(LorentzAtom::P(lorentz_index, momentum_index)))
    }

    fn ray_momentum(&self) -> Option<(i64, i64)> {
        match self {
            Self::Lorentz(LorentzAtom::P(mu, ray)) => Some((*mu, *ray)),
            _ => None,
        }
    }
}

impl AnalyticVertex<UFOAtom, UFOModel> for Vertex {
    fn structure(
        &self,
        global_ray_indices: &[i64],
        internal_offset: &mut i64,
        model: &UFOModel,
    ) -> Expression<UFOAtom> {
        let mut exprs = self
            .couplings
            .iter()
            .map(|((c, l), gc)| {
                Expression::Product(vec![
                    match &model.couplings.get(gc).unwrap().value {
                        CouplingValue::Finite(expr) => UFOAtom::wrap_parameter(expr.clone()),
                        _ => todo!(),
                    },
                    {
                        let mut expr = self.color[*c].clone();
                        *internal_offset -= expr.shift_negative(-*internal_offset - 1);
                        expr.replace_indices(
                            (1i64..=global_ray_indices.len() as i64).collect::<Vec<_>>().as_slice(),
                            global_ray_indices,
                            &|_| true,
                        );
                        UFOAtom::wrap_color(expr)
                    },
                    {
                        let l = model.lorentz.get(&self.lorentz[*l]).unwrap();
                        let mut expr = l.structure.clone();
                        *internal_offset -= expr.shift_negative(-*internal_offset - 1);
                        expr.replace_indices(
                            (1i64..=global_ray_indices.len() as i64).collect::<Vec<_>>().as_slice(),
                            global_ray_indices,
                            &|_| true,
                        );
                        UFOAtom::wrap_lorentz(expr)
                    },
                ])
            })
            .collect::<Vec<_>>();
        match exprs.len() {
            0 => Expression::IConst(0),
            1 => exprs.pop().unwrap(),
            _ => Expression::Sum(exprs),
        }
    }
}

impl AnalyticParticle<UFOAtom> for Particle {
    fn propagator_numerator(
        &self,
        global_ray_indices: [i64; 2],
        momentum: Expression<UFOAtom>,
        internal_offset: &mut i64,
    ) -> Expression<UFOAtom> {
        let ri = [global_ray_indices[0], global_ray_indices[1]];
        match (self.spin.abs(), self.color.abs()) {
            (1, 1) => Expression::Atom(UFOAtom::Parameter(ParameterAtom::I)),
            (1, 8) => Expression::Product(vec![
                Expression::Atom(UFOAtom::Parameter(ParameterAtom::I)),
                Expression::Atom(UFOAtom::Color(ColorAtom::Identity(ri[0], ri[1]))),
            ]),
            (2, 3) => {
                let tmp = Expression::Product(vec![
                    Expression::Atom(UFOAtom::Parameter(ParameterAtom::I)),
                    Expression::Atom(UFOAtom::Color(ColorAtom::Identity(ri[0], ri[1]))),
                    Expression::Sum(vec![
                        Expression::Product(vec![
                            Expression::Atom(UFOAtom::Lorentz(LorentzAtom::Gamma(*internal_offset, ri[0], ri[1]))),
                            momentum,
                        ]),
                        Expression::Product(vec![
                            Expression::Atom(UFOAtom::Lorentz(LorentzAtom::Identity(ri[0], ri[1]))),
                            Expression::Atom(UFOAtom::Parameter(ParameterAtom::Parameter(self.mass.clone()))),
                        ]),
                    ]),
                ]);
                *internal_offset -= 1;
                tmp
            }
            (2, _) => {
                let tmp = Expression::Product(vec![
                    Expression::Atom(UFOAtom::Parameter(ParameterAtom::I)),
                    Expression::Sum(vec![
                        Expression::Product(vec![
                            Expression::Atom(UFOAtom::Lorentz(LorentzAtom::Gamma(*internal_offset, ri[0], ri[1]))),
                            momentum,
                        ]),
                        Expression::Product(vec![
                            Expression::Atom(UFOAtom::Lorentz(LorentzAtom::Identity(ri[0], ri[1]))),
                            Expression::Atom(UFOAtom::Parameter(ParameterAtom::Parameter(self.mass.clone()))),
                        ]),
                    ]),
                ]);
                *internal_offset -= 1;
                tmp
            }
            (3, 1) => Expression::Product(vec![
                Expression::IConst(-1),
                Expression::Atom(UFOAtom::Parameter(ParameterAtom::I)),
                Expression::Atom(UFOAtom::Lorentz(LorentzAtom::Metric(ri[0], ri[1]))),
            ]),
            (3, 8) => Expression::Product(vec![
                Expression::IConst(-1),
                Expression::Atom(UFOAtom::Parameter(ParameterAtom::I)),
                Expression::Atom(UFOAtom::Color(ColorAtom::Identity(ri[0], ri[1]))),
                Expression::Atom(UFOAtom::Lorentz(LorentzAtom::Metric(ri[0], ri[1]))),
            ]),
            _ => unimplemented!(),
        }
    }

    fn mass(&self) -> Expression<UFOAtom> {
        Expression::Atom(UFOAtom::Parameter(ParameterAtom::Parameter(self.mass.clone())))
    }

    fn external_spinor(
        &self,
        leg_index: usize,
        direction: Direction,
        _internal_offset: &mut i64,
    ) -> Expression<UFOAtom> {
        let id = leg_index as i64;
        match (self.spin.abs(), direction, self.is_anti()) {
            (1, ..) => Expression::IConst(1),
            (2, Direction::Incoming, false) => {
                Expression::Atom(UFOAtom::External(ExternalAtom::U(id, id, self.mass.clone())))
            }
            (2, Direction::Incoming, true) => {
                Expression::Atom(UFOAtom::External(ExternalAtom::Vbar(id, id, self.mass.clone())))
            }
            (2, Direction::Outgoing, false) => {
                Expression::Atom(UFOAtom::External(ExternalAtom::Ubar(id, id, self.mass.clone())))
            }
            (2, Direction::Outgoing, true) => {
                Expression::Atom(UFOAtom::External(ExternalAtom::V(id, id, self.mass.clone())))
            }
            (3, Direction::Incoming, _) => Expression::Atom(UFOAtom::External(ExternalAtom::Epsilon(id, id))),
            (3, Direction::Outgoing, _) => Expression::Atom(UFOAtom::External(ExternalAtom::EpsilonConj(id, id))),
            _ => unimplemented!(),
        }
    }
}

pub struct UFOLaTeXDictionary {}

impl<'m> Dictionary<UFOAtom, String, LaTeXTranslator<'m, UFOModel>> for UFOLaTeXDictionary {
    fn atom(buf: &mut String, atom: &UFOAtom, ctx: &mut LaTeXTranslator<UFOModel>) -> Result<(), std::fmt::Error> {
        match atom {
            UFOAtom::Parameter(p) => match p {
                ParameterAtom::I => write!(buf, "i"),
                ParameterAtom::Constant(c) => write!(buf, "{c}"),
                ParameterAtom::Parameter(p) => {
                    let gc = &ctx.model().parameters.get(p).unwrap().texname;
                    write!(buf, "{gc}")
                }
            },
            UFOAtom::External(a) => match a {
                ExternalAtom::U(s, i, m) => {
                    let m = &ctx.model().parameters.get(m).unwrap().texname;
                    write!(buf, "u_{{s_{s}}}(p_{{{i}}}, {m})")
                }
                ExternalAtom::Ubar(s, i, m) => {
                    let m = &ctx.model().parameters.get(m).unwrap().texname;
                    write!(buf, "\\overline{{u}}_{{s_{s}}}(p_{{{i}}}, {m})")
                }
                ExternalAtom::V(s, i, m) => {
                    let m = &ctx.model().parameters.get(m).unwrap().texname;
                    write!(buf, "v_{{s_{s}}}(p_{{{i}}}, {m})")
                }
                ExternalAtom::Vbar(s, i, m) => {
                    let m = &ctx.model().parameters.get(m).unwrap().texname;

                    write!(buf, "\\overline{{v}}_{{s_{s}}}(p_{{{i}}}, {m})")
                }
                ExternalAtom::Epsilon(mu, i) => write!(buf, "\\varepsilon_{{\\mu_{mu}}}(p_{{{i}}})"),
                ExternalAtom::EpsilonConj(mu, i) => write!(buf, "\\varepsilon^{{*}}_{{\\mu_{mu}}}(p_{{{i}}})"),
            },
            UFOAtom::Color(a) => match a {
                ColorAtom::Identity(i, j) => write!(buf, "\\delta_{{c_{{{i}}},c_{{{j}}}}}"),
                ColorAtom::T(a, i, j) => write!(buf, "T^{{a_{{{a}}}}}_{{i_{{{i}}},i_{{{j}}}}}"),
                ColorAtom::f(a, b, c) => write!(buf, "f^{{a_{{{a}}},a_{{{b}}},a_{{{c}}}}}"),
                ColorAtom::d(a, b, c) => write!(buf, "d^{{a_{{{a}}},a_{{{b}}},a_{{{c}}}}}"),
                ColorAtom::Epsilon(i, j, k) => write!(buf, "\\varepsilon_{{i_{{{i}}},i_{{{j}}},i_{{{k}}}}}"),
                ColorAtom::EpsilonBar(i, j, k) => {
                    write!(buf, "\\varepsilon^{{\\bar{{i}}_{{{i}}},\\bar{{i}}_{{{j}}},\\bar{{i}}_{{{k}}}}}")
                }
                ColorAtom::T6(a, a2, a3) => {
                    write!(buf, "(T_6^{{a_{{{a}}}}})^{{\\bar{{\\alpha}}_{{{a3}}}}}_{{\\alpha_{{{a2}}}}}")
                }
                ColorAtom::K6(a, a2, a3) => {
                    write!(buf, "(K_6)^{{\\bar{{i}}_{{{a2}}} \\bar{{i}}_{{{a3}}}}}_{{\\alpha_{{{a}}}}}")
                }
                ColorAtom::K6Bar(a, a2, a3) => {
                    write!(
                        buf,
                        "(\\overline{{K}}_6)^{{\\bar{{\\alpha}}_{{{a}}}}}_{{i_{{{a2}}} i_{{{a3}}}}}"
                    )
                }
            },
            UFOAtom::Lorentz(a) => match a {
                LorentzAtom::Identity(i, j) => write!(buf, "\\delta_{{s_{{{i}}}s_{{{j}}}}}"),
                LorentzAtom::IdentityL(mu, nu) => write!(buf, "\\delta^{{\\mu_{{{mu}}}}}_{{\\mu_{{{nu}}}}}"),
                LorentzAtom::Gamma(mu, i, j) => write!(buf, "(\\gamma^{{\\mu_{{{mu}}}}})_{{s_{{{i}}}s_{{{j}}}}}"),
                LorentzAtom::Gamma5(i, j) => write!(buf, "(\\gamma^5)_{{s_{{{i}}}s_{{{j}}}}}"),
                LorentzAtom::ProjM(i, j) => write!(buf, "\\Pi^-_{{s_{{{i}}}s_{{{j}}}}}"),
                LorentzAtom::ProjP(i, j) => write!(buf, "(\\Pi^+_{{s_{{{i}}}s_{{{j}}}}}"),
                LorentzAtom::Sigma(mu, nu, i, j) => {
                    write!(buf, "(\\sigma^{{\\mu_{{{mu}}}}}_{{\\mu_{{{nu}}}}})_{{s_{{{i}}}s_{{{j}}}}}")
                }
                LorentzAtom::C(i, j) => write!(buf, "C_{{s_{{{i}}}s_{{{j}}}}}"),
                LorentzAtom::Metric(mu, nu) => write!(buf, "\\eta^{{\\mu_{{{mu}}}\\mu_{{{nu}}}}}"),
                LorentzAtom::P(mu, i) => {
                    if ctx.denominator() {
                        write!(buf, "p_{{{i}}}")
                    } else {
                        write!(buf, "p^{{\\mu_{{{mu}}}}}_{{{i}}}")
                    }
                }
                LorentzAtom::Epsilon(mu, nu, rho, sigma) => write!(
                    buf,
                    "\\varepsilon^{{\\mu_{{{mu}}}}}_{{\\mu_{{{nu}}}\\mu_{{{rho}}}}}_{{\\mu_{{{sigma}}}}}"
                ),
            },
        }
    }
}
