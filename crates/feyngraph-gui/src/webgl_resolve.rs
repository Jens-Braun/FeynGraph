use wasm_bindgen::prelude::wasm_bindgen;

// Workaround: in WebGL2, `wgpu` leaves the scissor test enabled when it resolves multisampled targets, which
// cuts off icons and diagrams. The test is switched off before every `blitFramebuffer`.
#[wasm_bindgen(inline_js = r#"
export function disable_resolve_clipping() {
    const context = window.WebGL2RenderingContext?.prototype;
    if (!context) {
        return;
    }
    const blitFramebuffer = context.blitFramebuffer;
    context.blitFramebuffer = function (...args) {
        this.disable(this.SCISSOR_TEST);
        blitFramebuffer.apply(this, args);
    };
}
"#)]
extern "C" {
    pub fn disable_resolve_clipping();
}
