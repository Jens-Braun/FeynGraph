use std::ops::Range;

use ariadne::{Color, Fmt, Label, Report, ReportKind};
use util::{HashMap, parsing::diagnostic::Diagnostic, unicode::index_sub};

// -------------------- Errors --------------------

#[derive(Debug)]
pub struct InvalidIdent {
    span: Range<usize>,
}

impl InvalidIdent {
    pub fn new(span: Range<usize>) -> Self {
        return Self { span };
    }
}

impl Diagnostic for InvalidIdent {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(3)
            .with_message("Expected identifier")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message("This expression is not a valid identifier")
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "The allowed characters for an identifier are {}",
                "[a-zA-Z0-9_]".fg(Color::Cyan)
            ))
            .finish()
    }

    fn try_merge_expected(&mut self, _span: &Range<usize>, _expected: &[String]) -> bool {
        false
    }
    fn expected(&self) -> Option<(&Range<usize>, &[String])> {
        None
    }
}

#[derive(Debug)]
pub struct InvalidBool {
    span: Range<usize>,
}

impl InvalidBool {
    pub fn new(span: Range<usize>) -> Self {
        return Self { span };
    }
}

impl Diagnostic for InvalidBool {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(3)
            .with_message("Invalid bool")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message("Expected this input to be a boolean")
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "The allowed boolean literals are {} and {}",
                "True".fg(Color::Cyan),
                "False".fg(Color::Cyan)
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct InvalidImaginary {
    span: Range<usize>,
}

impl InvalidImaginary {
    pub fn new(span: Range<usize>) -> Self {
        return Self { span };
    }
}

impl Diagnostic for InvalidImaginary {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(3)
            .with_message("Invalid imaginary")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message("Expected this input to be an imaginary number")
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "The expected format is an {}, followed by {}",
                "integer or float".fg(Color::Cyan),
                "j or J".fg(Color::Cyan)
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct NegativeInt {
    span: Range<usize>,
}

impl NegativeInt {
    pub fn new(span: Range<usize>) -> Self {
        return Self { span };
    }
}

impl Diagnostic for NegativeInt {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(3)
            .with_message("Unexpected negative int")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message("Expected this integer to be non-negative")
                    .with_color(Color::Red),
            )
            .finish()
    }
}

#[derive(Debug)]
pub(crate) struct UnclosedList {
    start: Range<usize>,
    end: Range<usize>,
}

impl UnclosedList {
    pub fn new(start: Range<usize>, end: Range<usize>) -> Self {
        return Self { start, end };
    }
}

impl Diagnostic for UnclosedList {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.end.clone()))
            .with_code(11)
            .with_message("Unclosed list")
            .with_label(
                Label::new((name, self.start.clone()))
                    .with_message("List begins here")
                    .with_color(Color::Cyan),
            )
            .with_label(
                Label::new((name, self.end.clone()))
                    .with_message(format!("Expected list to end before statement ends here"))
                    .with_color(Color::Red),
            )
            .finish()
    }
}

#[derive(Debug)]
pub(crate) struct InvalidTupleLength {
    span: Range<usize>,
    len: usize,
}

impl InvalidTupleLength {
    pub fn new(span: Range<usize>, len: usize) -> Self {
        return Self { span, len };
    }
}

impl Diagnostic for InvalidTupleLength {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(12)
            .with_message("Invalid tuple length")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Expected this tuple to have exactly {} entries", self.len))
                    .with_color(Color::Red),
            )
            .finish()
    }
}

#[derive(Debug)]
pub(crate) struct InvalidArgumentType {
    span: Range<usize>,
    expected: String,
    name: String,
}

impl InvalidArgumentType {
    pub fn new(name: impl Into<String>, expected: impl Into<String>, span: Range<usize>) -> Self {
        return Self {
            name: name.into(),
            expected: expected.into(),
            span,
        };
    }
}

impl Diagnostic for InvalidArgumentType {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(14)
            .with_message("Invalid argument type")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!(
                        "Expected {} to be of type {}",
                        (&self.name).fg(Color::Red),
                        (&self.expected).fg(Color::Red)
                    ))
                    .with_color(Color::Red),
            )
            .finish()
    }
}

#[derive(Debug)]
pub(crate) struct MissingArgument {
    span: Range<usize>,
    name: String,
    argument: String,
}

impl MissingArgument {
    pub fn new(name: impl Into<String>, argument: impl Into<String>, span: Range<usize>) -> Self {
        return Self {
            name: name.into(),
            argument: argument.into(),
            span,
        };
    }
}

impl Diagnostic for MissingArgument {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(15)
            .with_message("Missing argument")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!(
                        "Argument {} is required for objects of type {}",
                        (&self.argument).fg(Color::Red),
                        (&self.name).fg(Color::Red)
                    ))
                    .with_color(Color::Red),
            )
            .finish()
    }
}

#[derive(Debug)]
pub(crate) struct UnresolvedReference {
    span: Range<usize>,
    name: String,
}

impl UnresolvedReference {
    pub fn new(name: impl Into<String>, span: Range<usize>) -> Self {
        return Self { name: name.into(), span };
    }
}

impl Diagnostic for UnresolvedReference {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(16)
            .with_message("Unresolved reference")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Symbol {} is not defined at this point", (&self.name).fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .finish()
    }
}

#[derive(Debug)]
pub struct InvalidAtomArgumentNumber {
    atom: String,
    found: usize,
    expected: usize,
    span: Range<usize>,
}

impl InvalidAtomArgumentNumber {
    pub(crate) fn new(atom: impl Into<String>, expected: usize, found: usize, span: Range<usize>) -> Self {
        return Self {
            atom: atom.into(),
            expected,
            found,
            span,
        };
    }
}

impl Diagnostic for InvalidAtomArgumentNumber {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(21)
            .with_message("Unexpected number of atom arguments")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Unexpected number of arguments: {}", self.found.fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "Atom {} expects exactly {} integer arguments",
                (&self.atom).fg(Color::Cyan),
                self.expected.fg(Color::Cyan)
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct UnknownLorentzAtom {
    found: String,
    span: Range<usize>,
}

impl UnknownLorentzAtom {
    pub(crate) fn new(found: impl Into<String>, span: Range<usize>) -> Self {
        return Self { found: found.into(), span };
    }
}

impl Diagnostic for UnknownLorentzAtom {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(22)
            .with_message("Unexpected Lorentz atom")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Unknown Lorentz atom {}", self.found.clone().fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "Known Lorentz atoms are {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {} and {}",
                "1".fg(Color::Cyan),
                "Identity".fg(Color::Cyan),
                "IdentityL".fg(Color::Cyan),
                "Gamma".fg(Color::Cyan),
                "Gamma5".fg(Color::Cyan),
                "ProjM".fg(Color::Cyan),
                "ProjP".fg(Color::Cyan),
                "Sigma".fg(Color::Cyan),
                "C".fg(Color::Cyan),
                "Metric".fg(Color::Cyan),
                "P".fg(Color::Cyan),
                "Psq".fg(Color::Cyan),
                "Epsilon".fg(Color::Cyan),
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct UnknownColorAtom {
    found: String,
    span: Range<usize>,
}

impl UnknownColorAtom {
    pub(crate) fn new(found: impl Into<String>, span: Range<usize>) -> Self {
        return Self { found: found.into(), span };
    }
}

impl Diagnostic for UnknownColorAtom {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(23)
            .with_message("Unexpected color atom")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Unknown color atom {}", self.found.clone().fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "Known color atoms are {}, {}, {}, {}, {}, {}, {}, {}, {} and {}",
                "1".fg(Color::Cyan),
                "Identity".fg(Color::Cyan),
                "T".fg(Color::Cyan),
                "f".fg(Color::Cyan),
                "d".fg(Color::Cyan),
                "Epsilon".fg(Color::Cyan),
                "EpsilonBar".fg(Color::Cyan),
                "T6".fg(Color::Cyan),
                "K6".fg(Color::Cyan),
                "K6Bar".fg(Color::Cyan),
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct AmbiguousLorentzRank {
    ranks: Vec<i64>,
    spans: Vec<Range<usize>>,
}

impl AmbiguousLorentzRank {
    pub(crate) fn new(ranks: Vec<i64>, spans: Vec<Range<usize>>) -> Self {
        return Self { ranks, spans };
    }
}

impl Diagnostic for AmbiguousLorentzRank {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        let mut report = Report::build(ReportKind::Error, (name, self.spans[0].clone()))
            .with_code(24)
            .with_message("Ambiguous rank in Lorentz expression");
        for (r, span) in self.ranks.iter().zip(self.spans.iter()) {
            report.add_label(
                Label::new((name, span.clone()))
                    .with_message(format!("This expression has rank {}", r.fg(Color::Red)))
                    .with_color(Color::Red),
            );
        }
        return report.finish();
    }
}

#[derive(Debug)]
pub struct AmbiguousLorentzSpinMap {
    maps: Vec<Vec<i64>>,
    spans: Vec<Range<usize>>,
}

impl AmbiguousLorentzSpinMap {
    pub(crate) fn new(maps: Vec<Vec<i64>>, spans: Vec<Range<usize>>) -> Self {
        return Self { maps, spans };
    }
}

impl Diagnostic for AmbiguousLorentzSpinMap {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        let mut report = Report::build(ReportKind::Error, (name, self.spans[0].clone()))
            .with_code(25)
            .with_message("Ambiguous spin map in Lorentz expression");
        for (m, span) in self.maps.iter().zip(self.spans.iter()) {
            let mut mappings = Vec::new();
            for (i, j) in m.iter().enumerate() {
                if (i as i64) < *j {
                    mappings.push(format!("{} ⟷ {}", i + 1, j + 1));
                }
            }
            report.add_label(
                Label::new((name, span.clone()))
                    .with_message(format!(
                        "This expression connects the legs as {}",
                        (mappings.join(", ")).fg(Color::Red)
                    ))
                    .with_color(Color::Red),
            );
        }
        return report.finish();
    }
}

#[derive(Debug)]
pub struct UncontractedSpinIndex {
    index: i64,
    span: Range<usize>,
}

impl UncontractedSpinIndex {
    pub(crate) fn new(index: i64, span: Range<usize>) -> Self {
        return Self { index, span };
    }

    pub(crate) fn locate_span(s: &str, index: i64) -> Range<usize> {
        let index_str = index_sub(index).chars().collect::<Vec<_>>();
        let mut k = 0;
        let mut span = 0..0;
        for (i, c) in s.chars().enumerate() {
            if c == index_str[k] {
                k += 1;
            }
            if k == index_str.len() {
                span = (i - k)..(i + 2);
                break;
            }
        }
        return span.into();
    }
}

impl Diagnostic for UncontractedSpinIndex {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(26)
            .with_message(format!("Uncontracted spin index {}", self.index.fg(Color::Red)))
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Uncontracted spin index {}", self.index.fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help("Negative spin indices are internal and must appear exactly twice per product")
            .finish()
    }
}

#[derive(Debug)]
pub struct UnknownCTVertexType {
    found: String,
    span: Range<usize>,
}

impl UnknownCTVertexType {
    pub(crate) fn new(found: impl Into<String>, span: Range<usize>) -> Self {
        return Self { found: found.into(), span };
    }
}

impl Diagnostic for UnknownCTVertexType {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(27)
            .with_message("Unexpected CT vertex type")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Unknown CT vertex type {}", self.found.clone().fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "Known CT vertex types are {}, {}, {} and {}",
                "UV".fg(Color::Cyan),
                "UVloop".fg(Color::Cyan),
                "UVmass".fg(Color::Cyan),
                "R2".fg(Color::Cyan),
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct UnknownParameterNature {
    found: String,
    span: Range<usize>,
}

impl UnknownParameterNature {
    pub(crate) fn new(found: impl Into<String>, span: Range<usize>) -> Self {
        return Self { found: found.into(), span };
    }
}

impl Diagnostic for UnknownParameterNature {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(28)
            .with_message("Unexpected parameter nature")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Unknown parameter nature {}", self.found.clone().fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "Known parameter natures are {} and {}",
                "internal".fg(Color::Cyan),
                "external".fg(Color::Cyan),
            ))
            .finish()
    }
}

#[derive(Debug)]
pub struct UnknownParameterType {
    found: String,
    span: Range<usize>,
}

impl UnknownParameterType {
    pub(crate) fn new(found: impl Into<String>, span: Range<usize>) -> Self {
        return Self { found: found.into(), span };
    }
}

impl Diagnostic for UnknownParameterType {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Error, (name, self.span.clone()))
            .with_code(29)
            .with_message("Unexpected parameter type")
            .with_label(
                Label::new((name, self.span.clone()))
                    .with_message(format!("Unknown parameter type {}", self.found.clone().fg(Color::Red)))
                    .with_color(Color::Red),
            )
            .with_help(format!(
                "Known parameter types are {} and {}",
                "real".fg(Color::Cyan),
                "complex".fg(Color::Cyan),
            ))
            .finish()
    }
}

// --------------------------------- Warnings ---------------------------------

#[derive(Debug)]
pub struct AmbiguousVertexRank {
    ranks: Vec<i64>,
    spans: Vec<Range<usize>>,
}

impl AmbiguousVertexRank {
    pub(crate) fn new(ranks: Vec<i64>, spans: Vec<Range<usize>>) -> Self {
        return Self { ranks, spans };
    }
}

impl Diagnostic for AmbiguousVertexRank {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        let mut report = Report::build(ReportKind::Warning, (name, self.spans[0].clone()))
            .with_code(11)
            .with_message("Ambiguous rank in Lorentz expressions of the vertex");
        for (r, span) in self.ranks.iter().zip(self.spans.iter()) {
            report.add_label(
                Label::new((name, span.clone()))
                    .with_message(format!("This expression has rank {}", r.fg(Color::Yellow)))
                    .with_color(Color::Yellow),
            );
        }
        return report.finish();
    }
    fn kind(&self) -> util::parsing::diagnostic::Kind {
        util::parsing::diagnostic::Kind::Warning
    }
}

#[derive(Debug)]
pub struct AmbiguousVertexSpinMap {
    maps: Vec<Vec<i64>>,
    spans: Vec<Range<usize>>,
}

impl AmbiguousVertexSpinMap {
    pub(crate) fn new(maps: Vec<Vec<i64>>, spans: Vec<Range<usize>>) -> Self {
        return Self { maps, spans };
    }
}

impl Diagnostic for AmbiguousVertexSpinMap {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        let mut report = Report::build(ReportKind::Warning, (name, self.spans[0].clone()))
            .with_code(12)
            .with_message("Ambiguous spin map in Lorentz expressions of the vertex");
        for (m, span) in self.maps.iter().zip(self.spans.iter()) {
            let mut mappings = Vec::new();
            for (i, j) in m.iter().enumerate() {
                if (i as i64) < *j {
                    mappings.push(format!("{} ⟷ {}", i + 1, j + 1));
                }
            }
            report.add_label(
                Label::new((name, span.clone()))
                    .with_message(format!(
                        "This expression connects the legs as {}",
                        (mappings.join(", ")).fg(Color::Yellow)
                    ))
                    .with_color(Color::Yellow),
            );
        }
        return report.finish();
    }
    fn kind(&self) -> util::parsing::diagnostic::Kind {
        util::parsing::diagnostic::Kind::Warning
    }
}

#[derive(Debug)]
pub struct AmbiguousCouplingOrder {
    coupling_orders: Vec<HashMap<String, usize>>,
    spans: Vec<Range<usize>>,
}

impl AmbiguousCouplingOrder {
    pub(crate) fn new(coupling_orders: Vec<HashMap<String, usize>>, spans: Vec<Range<usize>>) -> Self {
        return Self { coupling_orders, spans };
    }
}

impl Diagnostic for AmbiguousCouplingOrder {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        let mut report = Report::build(ReportKind::Warning, (name, self.spans[0].clone()))
            .with_code(13)
            .with_message("Ambiguous coupling order in vertex");
        for (map, span) in self.coupling_orders.iter().zip(self.spans.iter()) {
            report.add_label(
                Label::new((name, span.clone()))
                    .with_message(format!(
                        "This expression has coupling orders {}",
                        format!("{:?}", map).fg(Color::Yellow)
                    ))
                    .with_color(Color::Yellow),
            );
        }
        return report.finish();
    }
    fn kind(&self) -> util::parsing::diagnostic::Kind {
        util::parsing::diagnostic::Kind::Warning
    }
}

#[derive(Debug)]
pub struct ShadowedImport {
    symbol: String,
    first: Range<usize>,
    second: Range<usize>,
}

impl ShadowedImport {
    pub(crate) fn new(symbol: impl Into<String>, first: Range<usize>, second: Range<usize>) -> Self {
        return Self {
            symbol: symbol.into(),
            first,
            second,
        };
    }
}

impl Diagnostic for ShadowedImport {
    fn build<'a>(&self, name: &'a str) -> Report<'static, (&'a str, Range<usize>)> {
        Report::build(ReportKind::Warning, (name, self.second.clone()))
            .with_code(20)
            .with_message(format!("Shadowed import of symbol {}", self.symbol.as_str().fg(Color::Yellow)))
            .with_label(
                Label::new((name, self.second.clone()))
                    .with_message(format!(
                        "This import of the symbol {} shadows a previous import",
                        self.symbol.as_str().fg(Color::Yellow)
                    ))
                    .with_color(Color::Yellow),
            )
            .with_label(
                Label::new((name, self.first.clone()))
                    .with_message(format!(
                        "Symbol {} is previously imported here",
                        self.symbol.as_str().fg(Color::Yellow)
                    ))
                    .with_color(Color::Yellow),
            )
            .finish()
    }
    fn kind(&self) -> util::parsing::diagnostic::Kind {
        util::parsing::diagnostic::Kind::Warning
    }
}
