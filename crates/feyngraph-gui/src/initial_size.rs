use wasm_bindgen::prelude::wasm_bindgen;

// Workaround: `winit` learns the canvas size only from the first `ResizeObserver` event. If the renderer is
// created earlier, `wgpu` panics on the empty surface. The first event is therefore sent immediately.
#[wasm_bindgen(inline_js = r#"
export function report_initial_size() {
    const Native = window.ResizeObserver;
    window.ResizeObserver = class extends Native {
        constructor(callback) {
            super(callback);
            this.callback = callback;
        }

        observe(target, options) {
            super.observe(target, options);
            window.ResizeObserver = Native;
            queueMicrotask(() => {
                const contentRect = target.getBoundingClientRect();
                const pixels = (length) => Math.max(1, Math.round(length * window.devicePixelRatio));
                const size = { inlineSize: pixels(contentRect.width), blockSize: pixels(contentRect.height) };
                this.callback([{ contentRect, devicePixelContentBoxSize: [size] }], this);
            });
        }
    };
}
"#)]
extern "C" {
    pub fn report_initial_size();
}
