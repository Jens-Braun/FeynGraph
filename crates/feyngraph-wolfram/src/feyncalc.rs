use std::fmt::{Display, Error, Write};

use feyngraph_amplitude::Amplitude;
use feyngraph_expression::{Dictionary, Expression, Translator};
use feyngraph_model::analytic::ChainIndices;
use feyngraph_ufo::{
    ExternalAtom, UFOAtom, UFOModel,
    components::{ColorAtom, LorentzAtom, ParameterAtom},
};

pub fn to_feyncalc(mut amp: Amplitude<UFOModel>, translator: &mut FeynCalcTranslator) -> Result<String, Error> {
    amp.numerator = amp.numerator.normalize();
    amp.numerator
        .resolve_negative_deltas(&UFOAtom::color_delta, &|a| matches!(a, UFOAtom::Color(_)));
    amp.numerator
        .resolve_negative_deltas(&UFOAtom::lorentz_delta, &|a| matches!(a, UFOAtom::Lorentz(_)));
    amp.sort_chains();
    let mut buf = "(".to_owned();
    translator.expr(&mut buf, &amp.numerator)?;
    buf.push(')');
    if !amp.denominators.is_empty() {
        buf.push_str("FeynAmpDenominator[");
        for (i, d) in amp.denominators.iter().enumerate() {
            buf.push_str("PropagatorDenominator[");
            translator.denominator(&mut buf, &d.momentum)?;
            buf.push(',');
            translator.expr(&mut buf, &d.mass)?;
            buf.push(']');
            if i + 1 != amp.denominators.len() {
                buf.push(',');
            }
        }
        buf.push(']');
    }
    Ok(buf)
}

pub struct FeynCalcTranslator {
    momentum_labels: Vec<String>,
    adjoint_indices: Vec<i64>,
    numerator: bool,
}

impl FeynCalcTranslator {
    pub fn new(momentum_labels: Vec<String>, adjoint_indices: Vec<i64>) -> Self {
        Self { momentum_labels, adjoint_indices, numerator: true }
    }

    fn momentum(&self, i: i64) -> &str {
        let index = usize::try_from(i).expect("Momentum indices are expected to be positive");
        &self.momentum_labels[index - 1]
    }

    fn denominator(&mut self, buf: &mut String, expr: &Expression<UFOAtom>) -> Result<(), Error> {
        self.numerator = false;
        let res = self.expr(buf, expr);
        self.numerator = true;
        res
    }
}

impl Translator<UFOAtom, FeynCalcDictionary> for FeynCalcTranslator {
    type Output = String;

    fn translate(&mut self, expr: &Expression<UFOAtom>) -> Result<Self::Output, Error> {
        let mut buf = String::new();
        self.expr(&mut buf, expr)?;
        Ok(buf)
    }

    fn inverse(&mut self, buf: &mut Self::Output, expr: &Expression<UFOAtom>) -> Result<(), Error> {
        buf.push_str("1/(");
        self.expr(buf, expr)?;
        buf.push(')');
        Ok(())
    }

    fn product(&mut self, buf: &mut Self::Output, exprs: &[Expression<UFOAtom>]) -> Result<(), Error> {
        buf.push('(');
        let mut chain_start = None;
        for (i, expr) in exprs.iter().enumerate() {
            if chain_start.is_some() {
                buf.push_str(" . ");
            } else if i != 0 {
                buf.push('*');
            }
            match expr {
                Expression::Atom(a) if a.chain_indices().is_some() => {
                    let (s, r) = a.chain_indices().unwrap();
                    match chain_start {
                        None => {
                            if s != 0 {
                                buf.push_str("DiracTrace[");
                            }
                            self.expr(buf, expr)?;
                            if s == r {
                                buf.push(']');
                            } else {
                                chain_start = Some(s);
                            }
                        }
                        Some(chain) => {
                            self.expr(buf, expr)?;
                            if chain == r {
                                if r != 0 {
                                    buf.push(']');
                                }
                                chain_start = None;
                            }
                        }
                    }
                }
                _ => self.expr(buf, expr)?,
            }
        }
        buf.push(')');
        Ok(())
    }

    fn function(
        &mut self,
        buf: &mut Self::Output,
        _module: &Option<String>,
        name: &str,
        exprs: &[Expression<UFOAtom>],
    ) -> Result<(), Error> {
        if name == "complex" && exprs.len() == 2 {
            buf.push('(');
            self.expr(buf, &exprs[0])?;
            buf.push_str("+I*");
            self.expr(buf, &exprs[1])?;
            buf.push(')');
            return Ok(());
        }
        match name {
            "complexconjugate" => buf.push_str("Conjugate"),
            "re" => buf.push_str("Re"),
            "im" => buf.push_str("Im"),
            "reglog" => buf.push_str("Log"),
            "acos" | "asin" | "atan" | "acsc" | "asec" | "acot" | "acosh" | "asinh" | "atanh" => {
                write!(buf, "Arc{}", capitalize(&name[1..]))?;
            }
            _ => buf.push_str(&capitalize(name)),
        }
        buf.push('[');
        for (i, expr) in exprs.iter().enumerate() {
            if i != 0 {
                buf.push(',');
            }
            self.expr(buf, expr)?;
        }
        buf.push(']');
        Ok(())
    }
}

pub struct FeynCalcDictionary {}

impl Dictionary<UFOAtom, String, FeynCalcTranslator> for FeynCalcDictionary {
    fn atom(buf: &mut String, atom: &UFOAtom, ctx: &mut FeynCalcTranslator) -> Result<(), Error> {
        match atom {
            UFOAtom::Parameter(p) => match p {
                ParameterAtom::I => buf.push('I'),
                ParameterAtom::Constant(c) => buf.push_str(&capitalize(c)),
                ParameterAtom::Parameter(p) => write!(buf, "{}", Parameter(p))?,
            },
            UFOAtom::External(e) => match e {
                ExternalAtom::U(_, i, m) => write!(buf, "SpinorU[{},{}]", ctx.momentum(*i), Parameter(m))?,
                ExternalAtom::Ubar(_, i, m) => write!(buf, "SpinorUBar[{},{}]", ctx.momentum(*i), Parameter(m))?,
                ExternalAtom::V(_, i, m) => write!(buf, "SpinorV[{},{}]", ctx.momentum(*i), Parameter(m))?,
                ExternalAtom::Vbar(_, i, m) => write!(buf, "SpinorVBar[{},{}]", ctx.momentum(*i), Parameter(m))?,
                ExternalAtom::Epsilon(mu, i) => {
                    write!(buf, "PolarizationVector[{},{}]", ctx.momentum(*i), Index::lorentz(*mu))?;
                }
                ExternalAtom::EpsilonConj(mu, i) => write!(
                    buf,
                    "ComplexConjugate[PolarizationVector[{},{}]]",
                    ctx.momentum(*i),
                    Index::lorentz(*mu)
                )?,
            },
            UFOAtom::Color(c) => match c {
                ColorAtom::Identity(a, b) if ctx.adjoint_indices.contains(a) => {
                    write!(buf, "SD[{},{}]", Index::adjoint(*a), Index::adjoint(*b))?;
                }
                ColorAtom::Identity(i, j) => write!(buf, "SDF[{},{}]", Index::fundamental(*i), Index::fundamental(*j))?,
                ColorAtom::T(a, i, j) => write!(
                    buf,
                    "SUNTF[{{{}}},{},{}]",
                    Index::adjoint(*a),
                    Index::fundamental(*i),
                    Index::fundamental(*j)
                )?,
                ColorAtom::f(a, b, c) => write!(
                    buf,
                    "SUNF[{},{},{}]",
                    Index::adjoint(*a),
                    Index::adjoint(*b),
                    Index::adjoint(*c)
                )?,
                ColorAtom::d(a, b, c) => write!(
                    buf,
                    "SUND[{},{},{}]",
                    Index::adjoint(*a),
                    Index::adjoint(*b),
                    Index::adjoint(*c)
                )?,
                ColorAtom::Epsilon(..)
                | ColorAtom::EpsilonBar(..)
                | ColorAtom::T6(..)
                | ColorAtom::K6(..)
                | ColorAtom::K6Bar(..) => unimplemented!(),
            },
            UFOAtom::Lorentz(l) => match l {
                LorentzAtom::Identity(..) => buf.push('1'),
                LorentzAtom::Gamma(mu, ..) => write!(buf, "GA[{}]", Index::lorentz(*mu))?,
                LorentzAtom::Gamma5(..) => buf.push_str("GA5"),
                LorentzAtom::ProjM(..) => buf.push_str("GA[7]"),
                LorentzAtom::ProjP(..) => buf.push_str("GA[6]"),
                LorentzAtom::Sigma(mu, nu, ..) => {
                    write!(buf, "DiracSigma[GA[{}],GA[{}]]", Index::lorentz(*mu), Index::lorentz(*nu))?;
                }
                LorentzAtom::Metric(mu, nu) => write!(buf, "MT[{},{}]", Index::lorentz(*mu), Index::lorentz(*nu))?,
                LorentzAtom::P(_, i) if !ctx.numerator => write!(buf, "Momentum[{}]", ctx.momentum(*i))?,
                LorentzAtom::P(mu, i) => write!(buf, "FV[{},{}]", ctx.momentum(*i), Index::lorentz(*mu))?,
                LorentzAtom::Epsilon(mu, nu, rho, sigma) => write!(
                    buf,
                    "LC[{},{},{},{}]",
                    Index::lorentz(*mu),
                    Index::lorentz(*nu),
                    Index::lorentz(*rho),
                    Index::lorentz(*sigma)
                )?,
                LorentzAtom::IdentityL(..) | LorentzAtom::C(..) => {
                    unimplemented!()
                }
            },
        }
        Ok(())
    }
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    chars
        .next()
        .map(|c| c.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

struct Parameter<'a>(&'a str);

impl Display for Parameter<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0 == "ZERO" {
            return f.write_str("0");
        }
        write!(f, "Parameter[\"{}\"]", self.0)
    }
}

struct Index {
    index: i64,
    kind: IndexType,
}

enum IndexType {
    Lorentz,
    Fundamental,
    Adjoint,
}

impl Index {
    fn lorentz(index: i64) -> Self {
        Self { index, kind: IndexType::Lorentz }
    }

    fn fundamental(index: i64) -> Self {
        Self { index, kind: IndexType::Fundamental }
    }

    fn adjoint(index: i64) -> Self {
        Self { index, kind: IndexType::Adjoint }
    }
}

impl Display for IndexType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lorentz => write!(f, "Lor"),
            Self::Fundamental => write!(f, "Col"),
            Self::Adjoint => write!(f, "Glu"),
        }
    }
}

impl Display for Index {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.index < 0 {
            write!(f, "{}I{}", self.kind, -self.index)
        } else {
            write!(f, "{}{}", self.kind, self.index)
        }
    }
}
