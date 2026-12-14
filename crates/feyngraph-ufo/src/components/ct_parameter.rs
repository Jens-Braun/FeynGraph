use util::HashMap;

use crate::components::ParameterExpression;

#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CTParameterType {
    Real,
    Complex,
}

#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CTParameterValue {
    Finite(ParameterExpression),
    Expansion(HashMap<i64, ParameterExpression>),
}

#[derive(Debug, PartialEq, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CTParameter {
    pub(crate) name: String,
    pub(crate) r#type: CTParameterType,
    pub(crate) value: CTParameterValue,
    pub(crate) texname: String,
}
