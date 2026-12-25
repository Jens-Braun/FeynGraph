use super::{
    components::{Label, LabelText, Segment},
    math::Vec2D,
    style::{Anchor, Decoration, PathStyle, Stroke, Theme},
};

pub(crate) mod svg;
pub(crate) mod tikz;
pub(crate) mod typst;

pub trait Backend {
    const BASE_SIZE: f64;
    const BASE_SIZE_X: f64;
    const BASE_SIZE_Y: f64;
    type Output;

    fn label_text(text: &LabelText) -> &str;

    fn init(size_x: f64, size_y: f64, theme: &Theme) -> Self;
    fn finish(self) -> Self::Output;

    fn draw_label(&mut self, pos: Vec2D, label: &Label);
    fn draw_segment(&mut self, start: Vec2D, segment: &Segment, style: PathStyle);
    fn draw_path(&mut self, start: Vec2D, segments: impl Iterator<Item = Segment>, style: PathStyle);
    fn draw_decoration(&mut self, pos: Vec2D, decoration: Decoration);
}
