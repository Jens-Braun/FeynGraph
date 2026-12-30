use std::mem::discriminant;

use crate::{Expression, ExpressionAtom};

impl<A: ExpressionAtom> Expression<A> {
    pub fn replace(&mut self, query: Self, replacement: Self) {
        let norm_query = query.normalize();
        self.replace_impl(&norm_query, &replacement);
    }

    fn replace_impl(&mut self, query: &Self, replacement: &Self) {
        match (query, &self) {
            // Product can become a sum after normalization, so this has to be considered explicitly
            (Self::Sum(q_exprs), Self::Product(_) | Self::Sum(_)) => {
                let norm_self = self.clone().normalize();
                match norm_self {
                    Self::Product(_) => (),
                    Self::Sum(mut s_exprs) => {
                        if *q_exprs == s_exprs {
                            *self = replacement.clone();
                            return;
                        } else if s_exprs.len() > q_exprs.len() {
                            // Full expression did not match, but a sub expression still might
                            let matches = s_exprs
                                .windows(q_exprs.len())
                                .into_iter()
                                .enumerate()
                                .filter_map(|(i, s)| if s == q_exprs.as_slice() { Some(i) } else { None })
                                .collect::<Vec<_>>();
                            if !matches.is_empty() {
                                for i in matches.into_iter().rev() {
                                    s_exprs.splice(i..(i + q_exprs.len()), [replacement.clone()]);
                                }
                                *self = Self::Sum(s_exprs);
                                return;
                            }
                        }
                    }
                    _ => unreachable!(),
                };
            }
            (Self::Product(q_exprs), Self::Product(_)) => {
                let norm_self = self.clone().normalize();
                match norm_self {
                    Self::Product(mut s_exprs) => {
                        if *q_exprs == s_exprs {
                            *self = replacement.clone();
                            return;
                        } else if s_exprs.len() > q_exprs.len() {
                            // Full expression did not match, but a sub expression still might
                            let matches = s_exprs
                                .windows(q_exprs.len())
                                .into_iter()
                                .enumerate()
                                .filter_map(|(i, s)| if s == q_exprs.as_slice() { Some(i) } else { None })
                                .collect::<Vec<_>>();
                            if !matches.is_empty() {
                                for i in matches.into_iter().rev() {
                                    s_exprs.splice(i..(i + q_exprs.len()), [replacement.clone()]);
                                }
                                *self = Self::Product(s_exprs);
                                return;
                            }
                        }
                    }
                    _ => unreachable!(),
                };
            }
            _ => {
                if discriminant(self) == discriminant(query) {
                    let norm_self = self.clone().normalize();
                    if norm_self == *query {
                        *self = replacement.clone();
                        return;
                    }
                }
            }
        }
        match self {
            // Atomic expressions would have already been processed if they matched
            Self::Atom(_) | Self::IConst(_) | Self::FConst(_) => (),
            Self::Sum(exprs) | Self::Product(exprs) | Self::Function { exprs, .. } => {
                exprs.iter_mut().for_each(|e| e.replace_impl(query, replacement));
            }
            Self::Inverse(expr) => {
                expr.replace_impl(query, replacement);
            }
            Self::Power(x, e) => {
                x.replace_impl(query, replacement);
                e.replace_impl(query, replacement);
            }
        }
    }
}

pub trait ReplaceIndices: ExpressionAtom {
    fn replace_indices(&mut self, queries: &[i64], targets: &[i64]);
}

impl<A: ReplaceIndices> Expression<A> {
    pub fn replace_indices(&mut self, queries: &[i64], targets: &[i64], apply: &impl Fn(&A) -> bool) {
        match self {
            Self::IConst(_) | Self::FConst(_) => (),
            Self::Atom(a) => {
                if apply(a) {
                    a.replace_indices(queries, targets)
                }
            }
            Self::Inverse(expr) => expr.replace_indices(queries, targets, apply),
            Self::Power(x, e) => {
                x.replace_indices(queries, targets, apply);
                e.replace_indices(queries, targets, apply);
            }
            Self::Sum(exprs) | Self::Product(exprs) | Self::Function { exprs, .. } => {
                exprs
                    .iter_mut()
                    .for_each(|e| e.replace_indices(queries, targets, apply));
            }
        }
    }

    pub fn resolve_negative_deltas(
        &mut self,
        index_delta: &impl Fn(&A) -> Option<(i64, i64)>,
        apply: &impl Fn(&A) -> bool,
    ) {
        match self {
            Self::Atom(_) | Self::IConst(_) | Self::FConst(_) => (),
            Self::Inverse(expr) => expr.resolve_negative_deltas(index_delta, apply),
            Self::Power(x, e) => {
                x.resolve_negative_deltas(index_delta, apply);
                e.resolve_negative_deltas(index_delta, apply);
            }
            Self::Sum(exprs) | Self::Function { exprs, .. } => {
                exprs
                    .iter_mut()
                    .for_each(|e| e.resolve_negative_deltas(index_delta, apply));
            }
            Self::Product(exprs) => {
                let pairs = exprs
                    .iter()
                    .enumerate()
                    .filter_map(|(pos, expr)| match expr {
                        Expression::Atom(a) => index_delta(a).filter(|(i, j)| *i < 0 || *j < 0).map(|ij| (pos, ij)),
                        _ => None,
                    })
                    .collect::<Vec<_>>();
                let chains = util::resolve_negative_to_chains(pairs.iter().map(|(_, ij)| *ij).collect());
                let mut used = vec![false; pairs.len()];
                let mut remove = vec![false; exprs.len()];
                let mut queries = Vec::new();
                let mut targets = Vec::new();
                for chain in chains {
                    let (Some(&first), Some(&last)) = (chain.first(), chain.last()) else {
                        continue;
                    };
                    let positions = chain
                        .windows(2)
                        .filter_map(|w| {
                            let k = (0..pairs.len()).find(|k| {
                                let (i, j) = pairs[*k].1;
                                !used[*k] && ((i == w[0] && j == w[1]) || (i == w[1] && j == w[0]))
                            })?;
                            used[k] = true;
                            Some(pairs[k].0)
                        })
                        .collect::<Vec<_>>();
                    match (first < 0, last < 0) {
                        (true, _) if first != last => {
                            queries.push(first);
                            targets.push(last);
                            positions.iter().for_each(|p| remove[*p] = true);
                        }
                        (false, true) => {
                            queries.push(last);
                            targets.push(first);
                            positions.iter().for_each(|p| remove[*p] = true);
                        }
                        _ => {
                            if let Some((&keep, rest)) = positions.split_first()
                                && !rest.is_empty()
                            {
                                if let Expression::Atom(a) = &mut exprs[keep]
                                    && apply(a)
                                {
                                    a.replace_indices(&[chain[1]], &[last]);
                                }
                                rest.iter().for_each(|p| remove[*p] = true);
                            }
                        }
                    }
                }
                let mut position = 0;
                exprs.retain(|_| {
                    let keep = !remove[position];
                    position += 1;
                    keep
                });
                if !queries.is_empty() {
                    exprs
                        .iter_mut()
                        .for_each(|e| e.replace_indices(&queries, &targets, apply));
                }
            }
        }
    }
}

pub trait ShiftNegative: ExpressionAtom {
    fn shift_negative(&mut self, offset: i64) -> i64;
}

impl<A: ShiftNegative> Expression<A> {
    pub fn shift_negative(&mut self, offset: i64) -> i64 {
        let mut shift = 0;
        match self {
            Self::IConst(_) | Self::FConst(_) => (),
            Self::Atom(a) => shift += a.shift_negative(offset),
            Self::Inverse(expr) => shift += expr.shift_negative(offset),
            Self::Power(x, e) => {
                shift += x.shift_negative(offset);
                shift += e.shift_negative(offset);
            }
            Self::Sum(exprs) | Self::Product(exprs) | Self::Function { exprs, .. } => {
                shift += exprs.iter_mut().map(|e| e.shift_negative(offset)).sum::<i64>();
            }
        }
        shift
    }
}
