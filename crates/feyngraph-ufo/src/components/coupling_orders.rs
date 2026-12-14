#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CouplingOrder {
    pub(crate) name: String,
    pub(crate) expansion_order: i64,
    pub(crate) hierarchy: i64,
    pub(crate) perturbative_expansion: i64,
}
