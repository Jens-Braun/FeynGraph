pub mod parsing;
pub mod unicode;

use indexmap::IndexMap as OriginalIndexMap;
#[doc(hidden)]
pub use rustc_hash::FxBuildHasher;
use rustc_hash::FxHashMap;

pub type IndexMap<K, V> = OriginalIndexMap<K, V, FxBuildHasher>;
pub type HashMap<K, V> = FxHashMap<K, V>;

#[macro_export]
macro_rules! indexmap {
    () => { $crate::IndexMap::default() };
    ($($key:expr => $value:expr),+ $(,)?) => {{
        let mut map = $crate::IndexMap::with_capacity_and_hasher(
            const { <[()]>::len(&[$({ stringify!($key); }),*]) },
            $crate::FxBuildHasher
        );
        $(
            map.insert($key, $value);
        )+
        map
    }};
}

#[macro_export]
macro_rules! map {
    () => { $crate::HashMap::default() };
    ($($key:expr => $value:expr),+ $(,)?) => {{
        let mut map = $crate::HashMap::with_capacity_and_hasher(
            const { <[()]>::len(&[$({ stringify!($key); }),*]) },
            $crate::FxBuildHasher
        );
        $(
            map.insert($key, $value);
        )+
        map
    }};
}

/// Contract all internal (negative) indices in a list of connected indices and build a connection map.
/// The `i`-th entry of the connection map contains the index `j` to which index `i` is connected. For indices
/// for which no information is available, the map contains the entry `-1`.
pub fn contract_index_map(mut connections: Vec<(i64, i64)>) -> Vec<i64> {
    if connections.is_empty() {
        return vec![];
    }
    let mut res = vec![
        -1;
        *connections
            .iter()
            .map(|(x, y)| if x > y { x } else { y })
            .max()
            .unwrap() as usize
            + 1
    ];
    while !connections.is_empty() {
        let (start, mut current) = connections.swap_remove(connections.iter().position(|(i, _)| *i >= 0).unwrap());
        while current < 0 {
            let index = connections.iter().position(|(i, _)| *i == current).unwrap();
            current = connections.swap_remove(index).1;
        }
        res[start as usize] = current;
        res[current as usize] = start;
    }
    return res;
}

/// Contract all internal (negative) indices in a list of connected indices.
pub fn resolve_negative(connections: &mut Vec<(i64, i64)>) {
    'outer: while let Some(i) = connections.iter().position(|(i, j)| *i < 0 || *j < 0) {
        let (mut start, mut current) = connections.swap_remove(i);
        if current >= 0 {
            std::mem::swap(&mut start, &mut current);
        }
        while current < 0 {
            match connections.iter().position(|(k, l)| *k == current || *l == current) {
                Some(i) => {
                    let (k, l) = connections.swap_remove(i);
                    if current == k {
                        current = l;
                    } else {
                        current = k;
                    }
                }
                None => continue 'outer,
            }
        }
        connections.push((start, current));
    }
}

pub fn resolve_negative_to_chains(mut connections: Vec<(i64, i64)>) -> Vec<Vec<i64>> {
    let mut chains: Vec<Vec<i64>> = connections
        .extract_if(.., |(i, j)| *i > 0 && *j > 0)
        .map(|(i, j)| vec![i, j])
        .collect();
    let mut single_occurrences = Vec::new();
    for i in connections.iter().flat_map(|(i, j)| [*i, *j]) {
        if let Some(k) = single_occurrences.iter().position(|j| *j == i) {
            single_occurrences.swap_remove(k);
        } else {
            single_occurrences.push(i);
        }
    }
    while !connections.is_empty() {
        let (i, first) = match single_occurrences.pop() {
            Some(end) => {
                let position = connections.iter().position(|&(k, l)| k == end || l == end);
                (position.expect("Unused ends are still in `connections`"), end)
            }
            None => (connections.len() - 1, connections[connections.len() - 1].0),
        };
        let (k, l) = connections.swap_remove(i);
        let (start, mut current) = if k == first { (k, l) } else { (l, k) };
        let mut chain = vec![start, current];
        while let Some(i) = connections.iter().position(|(k, l)| *k == current || *l == current) {
            let (k, l) = connections.swap_remove(i);
            current = if current == k { l } else { k };
            chain.push(current)
        }
        single_occurrences.retain(|&end| end != current);
        chains.push(chain)
    }
    chains
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn contract_test() {
        let connections = vec![(0, -1), (1, -3), (-1, -4), (-4, 2), (-3, -5), (-5, 3)];
        assert_eq!(contract_index_map(connections), vec![2, 3, 0, 1]);
    }
}
