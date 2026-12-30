use std::{fmt::Display, panic};

use expression::{Expression, ExpressionAtom, ReplaceIndices, ShiftNegative};
use util::unicode::{digit_super, index_sub, index_super, indices_sub, indices_super};

use crate::parser::diagnostic::UncontractedSpinIndex;

pub type LorentzExpression = Expression<LorentzAtom>;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LorentzAtom {
    Identity(i64, i64),
    IdentityL(i64, i64),
    Gamma(i64, i64, i64),
    Gamma5(i64, i64),
    ProjM(i64, i64),
    ProjP(i64, i64),
    Sigma(i64, i64, i64, i64),
    C(i64, i64),
    Metric(i64, i64),
    P(i64, i64),
    Epsilon(i64, i64, i64, i64),
}
impl ExpressionAtom for LorentzAtom {}

pub(crate) trait InvertMomenta {
    fn invert_momenta(&mut self);
}

impl InvertMomenta for LorentzExpression {
    fn invert_momenta(&mut self) {
        match self {
            Self::Atom(LorentzAtom::P(_, i)) => {
                if *i > 0 {
                    *self *= Self::IConst(-1)
                }
            }
            Self::IConst(_) | Self::FConst(_) => (),
            Self::Atom(_) => (),
            Self::Inverse(expr) => expr.invert_momenta(),
            Self::Power(x, e) => {
                x.invert_momenta();
                e.invert_momenta();
            }
            Self::Sum(exprs) | Self::Product(exprs) | Self::Function { exprs, .. } => {
                exprs.iter_mut().for_each(|expr| expr.invert_momenta());
            }
        }
    }
}

impl ReplaceIndices for LorentzAtom {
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
            Self::Identity(i, j)
            | Self::IdentityL(i, j)
            | Self::Gamma5(i, j)
            | Self::ProjM(i, j)
            | Self::ProjP(i, j)
            | Self::C(i, j)
            | Self::Metric(i, j)
            | Self::P(i, j) => {
                let i_n = rep(i, queries, targets);
                let j_n = rep(j, queries, targets);
                if let Some(i_n) = i_n {
                    *i = i_n
                }
                if let Some(j_n) = j_n {
                    *j = j_n
                }
            }
            Self::Gamma(i, j, k) => {
                let i_n = rep(i, queries, targets);
                let j_n = rep(j, queries, targets);
                let k_n = rep(k, queries, targets);
                if let Some(i_n) = i_n {
                    *i = i_n
                }
                if let Some(j_n) = j_n {
                    *j = j_n
                }
                if let Some(k_n) = k_n {
                    *k = k_n
                }
            }
            Self::Sigma(i, j, k, l) | Self::Epsilon(i, j, k, l) => {
                let i_n = rep(i, queries, targets);
                let j_n = rep(j, queries, targets);
                let k_n = rep(k, queries, targets);
                let l_n = rep(l, queries, targets);
                if let Some(i_n) = i_n {
                    *i = i_n
                }
                if let Some(j_n) = j_n {
                    *j = j_n
                }
                if let Some(k_n) = k_n {
                    *k = k_n
                }
                if let Some(l_n) = l_n {
                    *l = l_n
                }
            }
        }
    }
}

impl ShiftNegative for LorentzAtom {
    fn shift_negative(&mut self, offset: i64) -> i64 {
        let mut shift = 0;
        match self {
            Self::Identity(i, j)
            | Self::IdentityL(i, j)
            | Self::Gamma5(i, j)
            | Self::ProjM(i, j)
            | Self::ProjP(i, j)
            | Self::C(i, j)
            | Self::Metric(i, j)
            | Self::P(i, j) => {
                if *i < 0 {
                    *i -= offset;
                    shift += 1;
                }
                if *j < 0 {
                    *j -= offset;
                    shift += 1;
                }
            }
            Self::Gamma(i, j, k) => {
                if *i < 0 {
                    *i -= offset;
                    shift += 1;
                }
                if *j < 0 {
                    *j -= offset;
                    shift += 1;
                }
                if *k < 0 {
                    *k -= offset;
                    shift += 1;
                }
            }
            Self::Sigma(i, j, k, l) | Self::Epsilon(i, j, k, l) => {
                if *i < 0 {
                    *i -= offset;
                    shift += 1;
                }
                if *j < 0 {
                    *j -= offset;
                    shift += 1;
                }
                if *k < 0 {
                    *k -= offset;
                    shift += 1;
                }
                if *l < 0 {
                    *l -= offset;
                    shift += 1;
                }
            }
        }
        shift
    }
}

impl Display for LorentzAtom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Identity(i, j) => write!(f, "δ{}", indices_sub(&[*i, *j])),
            Self::IdentityL(i, j) => write!(f, "δ{}", indices_super(&[*i, *j])),
            Self::Gamma(mu, i, j) => write!(f, "ɣ{}{}", indices_super(&[*mu]), indices_sub(&[*i, *j])),
            Self::Gamma5(i, j) => write!(f, "ɣ{}{}", digit_super(&'5'), indices_sub(&[*i, *j])),
            Self::ProjM(i, j) => write!(f, "Pᴸ{}", indices_sub(&[*i, *j])),
            Self::ProjP(i, j) => write!(f, "Pᴿ{}", indices_sub(&[*i, *j])),
            Self::Sigma(mu, nu, i, j) => write!(f, "σ{}{}", indices_super(&[*mu, *nu]), indices_sub(&[*i, *j])),
            Self::C(i, j) => write!(f, "C{}", indices_sub(&[*i, *j])),
            Self::Metric(i, j) => write!(f, "η{}", indices_super(&[*i, *j])),
            Self::P(i, j) => write!(f, "p{}{}", index_super(*i), index_sub(*j)),
            Self::Epsilon(mu, nu, rho, sigma) => write!(f, "ϵ{}", indices_super(&[*mu, *nu, *rho, *sigma])),
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Lorentz {
    pub name: String,
    pub spins: Vec<i64>,
    pub structure: Expression<LorentzAtom>,
    pub rank: i64,
    pub spin_map: Vec<i64>,
}

pub trait Rank {
    fn rank(&self) -> Option<i64>;
    fn ranks(&self) -> Vec<i64>;
}

impl Rank for LorentzExpression {
    fn rank(&self) -> Option<i64> {
        return match self {
            Self::FConst(_) | Self::IConst(_) => Some(0),
            Self::Atom(a) => Some(match a {
                LorentzAtom::P(..) => 1,
                _ => 0,
            }),
            Self::Product(exprs) => exprs.iter().map(|e| e.rank()).sum::<Option<i64>>(),
            Expression::Sum(exprs) => {
                let ranks = exprs.iter().map(|e| e.rank()).collect::<Option<Vec<i64>>>();
                if let Some(mut ranks) = ranks {
                    ranks.sort_unstable();
                    ranks.dedup();
                    if ranks.len() != 1 { None } else { ranks.pop() }
                } else {
                    None
                }
            }
            Self::Inverse(expr) => expr.rank().map(|r| -r),
            Self::Power(x, e) => match **e {
                Self::IConst(i) => x.rank().map(|r| i * r),
                _ => None,
            },
            Self::Function { .. } => unreachable!(),
        };
    }

    fn ranks(&self) -> Vec<i64> {
        return match self {
            Self::Product(exprs) => vec![
                exprs
                    .iter()
                    .map(|e| e.rank())
                    .sum::<Option<i64>>()
                    .expect("Expression is not normalized"),
            ],
            Expression::Sum(exprs) => exprs
                .iter()
                .map(|e| e.rank())
                .collect::<Option<Vec<i64>>>()
                .expect("Expression is not normalized"),
            x @ (Expression::IConst(_) | Expression::FConst(_) | Expression::Atom(_)) => {
                vec![x.rank().expect("Expression is not normalized")]
            }
            _ => panic!("Expression is not normalized"),
        };
    }
}

pub trait SpinMap {
    fn spin_pairs(&self) -> Result<Vec<Vec<(i64, i64)>>, UncontractedSpinIndex>;
    fn spin_map(&self) -> Result<Option<Vec<i64>>, UncontractedSpinIndex>;
    fn spin_maps(&self) -> Result<Vec<Vec<i64>>, UncontractedSpinIndex>;
}

impl SpinMap for LorentzExpression {
    fn spin_pairs(&self) -> Result<Vec<Vec<(i64, i64)>>, UncontractedSpinIndex> {
        match self {
            Self::IConst(..) | Self::FConst(..) | Self::Power(..) => return Ok(vec![Vec::new()]),
            Self::Atom(a) => match a {
                LorentzAtom::IdentityL(..)
                | LorentzAtom::Metric(..)
                | LorentzAtom::P(..)
                | LorentzAtom::Epsilon(..) => return Ok(vec![Vec::new()]),
                LorentzAtom::Identity(i, j)
                | LorentzAtom::Gamma(_, i, j)
                | LorentzAtom::Gamma5(i, j)
                | LorentzAtom::ProjM(i, j)
                | LorentzAtom::ProjP(i, j)
                | LorentzAtom::Sigma(.., i, j)
                | LorentzAtom::C(i, j) => return Ok(vec![vec![(*i, *j)]]),
            },
            Self::Inverse(expr) => return expr.spin_pairs(),
            Self::Product(exprs) => {
                let mut pairs = {
                    let pairs = exprs
                        .iter()
                        .map(|e| e.spin_pairs())
                        .collect::<Result<Vec<Vec<_>>, _>>()?;
                    if pairs.iter().any(|v| v.len() > 1) {
                        panic!("Expression is not normalized");
                    }
                    pairs.into_iter().flatten().flatten().collect::<Vec<_>>()
                };

                let mut contracted = Vec::new();
                while let Some((i, j)) = pairs.pop() {
                    if i > 0 && j > 0 {
                        contracted.push((i, j));
                    } else {
                        let contract = if i < 0 { i } else { j };
                        let fin = if i < 0 { j } else { i };
                        if let Some(l) = pairs.iter().position(|(i2, j2)| *i2 == contract || *j2 == contract) {
                            let (i2, j2) = pairs.swap_remove(l);
                            if i2 == contract {
                                if j2 < 0 || fin < 0 {
                                    pairs.push((fin, j2));
                                } else {
                                    contracted.push((fin, j2));
                                }
                            } else if j2 == contract {
                                if i2 < 0 || fin < 0 {
                                    pairs.push((i2, fin));
                                } else {
                                    contracted.push((i2, fin));
                                }
                            }
                        } else {
                            let s = self.to_string();
                            let span = UncontractedSpinIndex::locate_span(&s, contract);
                            return Err(UncontractedSpinIndex::new(contract, span));
                        }
                    }
                }
                return Ok(vec![contracted]);
            }
            Self::Sum(exprs) => Ok(exprs
                .iter()
                .map(|e| {
                    let pairs = e.spin_pairs();
                    pairs.map(|mut v| {
                        if v.len() > 1 {
                            panic!("Expression is not normalized");
                        } else {
                            v.pop().unwrap()
                        }
                    })
                })
                .collect::<Result<Vec<_>, _>>()?),
            Self::Function { .. } => unreachable!(),
        }
    }

    fn spin_maps(&self) -> Result<Vec<Vec<i64>>, UncontractedSpinIndex> {
        let expr_pairs = self.spin_pairs()?;
        expr_pairs
            .into_iter()
            .map(|pairs| {
                let mut res = vec![0; pairs.iter().map(|(i, j)| (*i).max(*j)).max().unwrap_or(0) as usize];
                for (i, j) in pairs {
                    if i <= 0 || j <= 0 {
                        let contract = if i <= 0 { i } else { j };
                        let s = self.to_string();
                        let span = UncontractedSpinIndex::locate_span(&s, contract);
                        return Err(UncontractedSpinIndex::new(contract, span));
                    }
                    res[(i - 1) as usize] = j - 1;
                    res[(j - 1) as usize] = i - 1;
                }
                Ok(res)
            })
            .collect()
    }

    fn spin_map(&self) -> Result<Option<Vec<i64>>, UncontractedSpinIndex> {
        let mut spin_maps = self.spin_maps()?;
        spin_maps.sort_unstable();
        spin_maps.dedup();
        if spin_maps.len() > 1 {
            return Ok(None);
        } else {
            return Ok(spin_maps.pop());
        }
    }
}

#[cfg(test)]
mod tests {
    use expression::Expression;

    use crate::components::{
        LorentzAtom,
        lorentz::{LorentzExpression, Rank},
    };

    #[test]
    fn rank_test() {
        let expr = Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::Gamma5(2, -1));
        assert_eq!(expr.rank(), Some(2));
        let expr = Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::Gamma5(2, -1))
            + Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::Gamma5(2, -1));
        assert_eq!(expr.rank(), Some(2));
        let expr = Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::Gamma5(2, -1))
            + Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::Gamma5(2, -1));
        assert_eq!(expr.rank(), None);
        assert_eq!(expr.ranks(), vec![2, 3]);
    }

    #[test]
    fn split_rank_test() {
        let expr = (Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::Gamma5(2, -1))
            + Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::Gamma5(2, -1)))
        .normalize();
        let exprs = expr.split_by(LorentzExpression::ranks).into_expressions();
        assert_eq!(
            exprs[0],
            (Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::Gamma5(2, -1)))
            .normalize(),
        );
        assert_eq!(
            exprs[1],
            (Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::Gamma5(2, -1)))
            .normalize(),
        );
    }

    #[test]
    fn display_lorentz() {
        let expr = (Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::P(1, 1))
            * Expression::Atom(LorentzAtom::Gamma5(2, -1))
            + Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::P(1, 1))
                * Expression::Atom(LorentzAtom::Gamma5(2, -1)))
        .normalize();
        println!("{}", expr);
    }
}
