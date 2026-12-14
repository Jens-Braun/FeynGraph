use std::fmt::Display;

use expression::{Expression, ExpressionAtom, ReplaceIndices, ShiftNegative};

use model::VertexBase;
use util::{
    HashMap,
    unicode::{index_sub, index_super, indices_sub, indices_super},
};

pub type ColorExpression = Expression<ColorAtom>;

#[allow(non_camel_case_types)]
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ColorAtom {
    Identity(i64, i64),
    T(i64, i64, i64),
    f(i64, i64, i64),
    d(i64, i64, i64),
    Epsilon(i64, i64, i64),
    EpsilonBar(i64, i64, i64),
    T6(i64, i64, i64),
    K6(i64, i64, i64),
    K6Bar(i64, i64, i64),
}
impl ExpressionAtom for ColorAtom {}

impl ReplaceIndices for ColorAtom {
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
            Self::Identity(i, j) => {
                let i_n = rep(i, queries, targets);
                let j_n = rep(j, queries, targets);
                if let Some(i_n) = i_n {
                    *i = i_n
                }
                if let Some(j_n) = j_n {
                    *j = j_n
                }
            }
            Self::T(i, j, k)
            | Self::f(i, j, k)
            | Self::d(i, j, k)
            | Self::Epsilon(i, j, k)
            | Self::EpsilonBar(i, j, k)
            | Self::T6(i, j, k)
            | Self::K6(i, j, k)
            | Self::K6Bar(i, j, k) => {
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
        }
    }
}

impl ShiftNegative for ColorAtom {
    fn shift_negative(&mut self, offset: i64) -> i64 {
        let mut shift = 0;
        match self {
            Self::Identity(i, j) => {
                if *i < 0 {
                    *i -= offset;
                    shift += 1;
                }
                if *j < 0 {
                    *j -= offset;
                    shift += 1;
                }
            }
            Self::T(i, j, k)
            | Self::f(i, j, k)
            | Self::d(i, j, k)
            | Self::Epsilon(i, j, k)
            | Self::EpsilonBar(i, j, k)
            | Self::T6(i, j, k)
            | Self::K6(i, j, k)
            | Self::K6Bar(i, j, k) => {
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
        }
        shift
    }
}

impl Display for ColorAtom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Identity(a, b) => write!(f, "δ{}", indices_super(&[*a, *b])),
            Self::T(a, i, j) => write!(f, "T{}{}", index_super(*a), indices_sub(&[*i, *j])),
            Self::f(a, b, c) => write!(f, "f{}", indices_super(&[*a, *b, *c])),
            Self::d(a, b, c) => write!(f, "d{}", indices_super(&[*a, *b, *c])),
            Self::Epsilon(i, j, k) => write!(f, "ϵ{}", indices_sub(&[*i, *j, *k])),
            Self::EpsilonBar(i, j, k) => write!(f, "ϵ\u{0305}{}", indices_super(&[*i, *j, *k])),
            Self::T6(a, i, j) => write!(f, "T₆{}{}", index_super(*a), indices_sub(&[*i, *j])),
            Self::K6(a, i, j) => write!(f, "K₆{}{}", indices_super(&[*i, *j]), index_sub(*a)),
            Self::K6Bar(a, i, j) => write!(f, "K\u{0305}₆{}{}", index_super(*a), indices_sub(&[*i, *j])),
        }
    }
}

#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Vertex {
    pub name: String,
    pub particles: Vec<String>,
    pub color: Vec<Expression<ColorAtom>>,
    pub lorentz: Vec<String>,
    #[cfg_attr(
        feature = "serde",
        serde(serialize_with = "crate::serde_util::serialize_coupling_map")
    )]
    #[cfg_attr(
        feature = "serde",
        serde(deserialize_with = "crate::serde_util::deserialize_coupling_map")
    )]
    pub couplings: HashMap<(usize, usize), String>,

    pub coupling_orders: HashMap<String, usize>,
    pub fermi_map: Vec<i64>,
}

impl VertexBase for Vertex {
    fn name(&self) -> &str {
        &self.name
    }

    fn particles(&self) -> &[impl AsRef<str>] {
        &self.particles
    }

    fn coupling_orders(&self) -> &util::HashMap<String, usize> {
        &self.coupling_orders
    }

    fn fermi_map(&self, in_ray: usize) -> i64 {
        self.fermi_map[in_ray]
    }
}
