# Architecture of `feyngraph-gui`

This document is for whoever maintains the GUI, human or agent. It explains how the parts work together, why they
are built this way and what to watch out for when changing them. It names files and types instead of line numbers, so
that it stays correct for longer. **When you change something described here, update this file in the same change.**

Contents:

1. [Overview](#1-overview)
2. [Building, running, checking](#2-building-running-checking)
3. [Module map](#3-module-map)
4. [State and messages](#4-state-and-messages)
5. [Components](#5-components)
6. [Coordinates and rendering](#6-coordinates-and-rendering)
7. [Pointer input](#7-pointer-input)
8. [Edits and undo](#8-edits-and-undo)
9. [Themes and styles](#9-themes-and-styles)
10. [Background work](#10-background-work)
11. [Platform differences](#11-platform-differences)
12. [Workarounds](#12-workarounds)
13. [Decisions to keep](#13-decisions-to-keep)
14. [Known limitations](#14-known-limitations)
15. [Recipes](#15-recipes)

## 1. Overview

The application generates Feynman diagrams and lets the user edit and export them. It runs natively on the desktop
and as a WASM application in the browser, from the same code. It has two screens:

- **Gallery:** a side panel with the model, process, selector and theme settings, next to a grid of thumbnails.
- **Editor:** one diagram on an interactive canvas, with an export and theme menu on the left and the settings of the
  selected element on the right.

A *style editor* for particles and vertices can cover either screen.

It is built with [`iced`](https://github.com/iced-rs/iced), which follows the Elm architecture: the state is changed
only in `update`, in response to a message, and `view` builds the widgets from the state.

The GUI contains no physics and hardly any drawing logic. It uses the other crates of the workspace:

| Crate (name in the code) | Used for |
|---|---|
| `feyngraph-core` (`feyngraph_core`) | `DiagramGenerator`, `DiagramSelector` |
| `feyngraph-model` (`model`) | model traits, `SimpleModel::sm()`, `LineStyle` |
| `feyngraph-ufo` (`ufo`), `feyngraph-qgraf` (`qgraf`) | reading model files |
| `feyngraph-drawing` (`drawing`) | layout, the editable `Canvas`, TeX outlines, export backends |
| `feyngraph-util` (`util`) | diagnostics of the parsers |

Three types are called `Canvas`:

- `drawing::Canvas` is **the diagram**: nodes, paths, labels and decorations.
- `canvas::Canvas` is the editor component that shows a diagram.
- `iced::widget::Canvas` is the widget both are painted on.

## 2. Building, running, checking

From the root of the repository:

```bash
cargo run --release -p feyngraph-gui
cargo clippy -p feyngraph-gui --all-targets -- -A clippy::match_str_case_mismatch
cargo +nightly fmt -p feyngraph-gui
```

The `-A` is needed because Clippy otherwise stops with an error in `feyngraph-model`, before it reaches the GUI.

For the browser, install the `wasm32-unknown-unknown` target and [`trunk`](https://trunkrs.dev), then run in
`crates/feyngraph-gui`:

```bash
trunk build --release   # output in target/trunk
trunk serve --release   # local server, rebuilds on changes
```

`Trunk.toml` sets a relative `public_url`, so the output can be hosted in any subdirectory. It has to be served over
HTTP, opening `index.html` as a file does not work.

**Always check both targets.** Code behind `cfg(target_arch = "wasm32")` is not compiled by the desktop build.

**Logging:** the desktop version reads `RUST_LOG`, for example `RUST_LOG=feyngraph_gui=info`, and prints to stderr.
The browser version always logs warnings and errors to the console. The default level is `warn` in both.

**Tests:** `cargo test -p feyngraph-gui` runs the tests in `tests/gui` without opening a window. The application is a library
(`src/lib.rs`), so that the tests can use it, and `src/main.rs` only starts it. A module has to be `pub` in `lib.rs` if
the tests or `main.rs` need it.

`Gui` in `tests/gui/main.rs` contains a real `App` and does the work of the `iced` runtime: it passes simulated mouse, touch and
keyboard input to the widgets and the subscription, sends the resulting messages to `App::update` and runs the tasks.

- Find widgets by their text (`click_text`, `shows`) and elements of the diagram with `node`, `path` and `label`. Do
  not use fixed pixel positions for widgets, they break with every change of the layout.
- `Gui::send` runs the task of a message immediately. To test what happens while a task is running, call `App::update`
  and pass the task to `Gui::run` later, as in `operations.rs`.
- Nothing is painted, so the tests do not notice changed colors or panics while painting. File dialogs are not covered
  either.

## 3. Module map

```text
src/
├── main.rs               binary: entry point, starts the iced application
├── lib.rs                library: all modules
├── app.rs                App: owns everything, routes messages, chooses the screen
├── window.rs             window controls, dragging, resize edges
├── closing.rs            question before unsaved edits are discarded on closing
├── theme.rs              Themes (light and dark drawing theme), Caches
├── history.rs            undo and redo of one diagram
├── editor.rs             Editor: one opened diagram
├── canvas/               the interactive canvas of the editor
│   ├── mod.rs            Canvas: layout, zoom, selection, moving elements
│   ├── program.rs        pointer input, hit testing, painting
│   ├── backend.rs        ShapeBackend: draws a diagram with iced
│   └── zoom_control.rs   zoom buttons, slider and text field
├── settings/             panel for the selected element
│   ├── mod.rs            Settings, the `field` and `number` rows
│   ├── path.rs, label.rs settings of paths and labels
│   ├── style.rs          color, width, amplitude, pattern count
│   ├── decoration.rs     decoration of a node or path
│   └── color_picker.rs   color field with a saturation/value and a hue area
├── menu/                 left menu of the editor
│   ├── mod.rs            Menu
│   ├── export.rs         Export and Format (SVG, TikZ, Typst)
│   └── theme.rs          ThemeSettings, also used by the side panel
├── gallery/
│   ├── mod.rs            Gallery: thumbnails and edited diagrams
│   ├── thumbnail.rs      drawing one thumbnail
│   └── export.rs         writing all diagrams to a folder
├── generator/            side panel of the gallery
│   ├── mod.rs            Generator: loading, generating, footer
│   ├── model.rs          Model and Diagrams traits, reading models
│   ├── process.rs        incoming and outgoing particles, loops
│   ├── picker.rs         particle text field with a searchable popup
│   └── selectors.rs      selector rows, Selection, Options
├── styles/               style editor for particles and vertices
│   ├── mod.rs            StyleEditor
│   ├── model.rs          Components: particles and vertices of a model
│   └── sample.rs         sample line or vertex in a tile
├── ui/                   styled versions of iced widgets
├── files/                file dialogs, reading and writing     (native, web)
├── clipboard/            copying text                          (native, web)
├── logging/              logging, diagnostics, panics          (native, web)
├── initial_size.rs       browser workaround, see section 12
└── webgl_resolve.rs      browser workaround, see section 12

tests/gui/                tests with simulated input, see section 2
├── main.rs               Gui: runs the App without a window
├── canvas_input.rs       panning, zooming, selecting, dragging, grid
├── undo.rs               undo and redo
├── operations.rs         loading, generating and exporting interrupt each other
└── gallery_view.rs       from the process to an edited diagram
```

## 4. State and messages

### Ownership

```text
App
├── Window              is the window maximized, is it being dragged
├── Themes              light and dark drawing::Theme, the only copy
├── Generator           current model, process, selectors, running tasks
│   └── ThemeSettings   theme section of the side panel
├── Gallery             generated diagrams, thumbnails, edits
├── Option<Editor>      Some: the editor is shown, None: the gallery
│   ├── drawing::Canvas the diagram being edited
│   ├── History
│   ├── Canvas          view state: layout, zoom, selection
│   └── Settings        view state of the settings panel
├── Menu                menu of the editor
│   └── ThemeSettings   theme section of the menu
├── StyleEditor         open if its `set` is Some
└── is_closing          the closing question is shown
```

`Themes` belongs to `App` and is passed down as `&Themes`, or as `&mut Themes` to the two places that edit it. The two
`ThemeSettings` only store the state of their input fields.

### Message flow

Every component has its own `Message` enum. Its parent wraps it, both in `view` with `.map(Message::Child)` and in
`update` when routing it back down:

```text
app::Message::Editor(editor::Message::Settings(settings::Message::Path(path::Message::Line(…))))
```

A component does not know its parent. **It handles all of its own messages**, and if its parent has to do something,
`update` returns it:

| Component | Returns |
|---|---|
| `Generator`, `Menu`, `ThemeSettings`, `Gallery`, `StyleEditor` | their own `Action` |
| `Editor` | whether the diagram changed |
| `settings::label` | a `canvas::Message` to run |

`Action::Run` contains a task for the parent to run. The other variants say what happened or what is needed, for
example `ModelReplaced`, `Open` or `Restyle`. `Generator` and `Menu` both contain a `ThemeSettings` and pass on its
action, which `App::apply_theme_action` handles for both.

Do not match on the messages of a component in its parent. It would act before the component has decided whether the
message is valid. The only exceptions are in `App::update`, for decisions that depend on several components: closing
the window with unsaved edits, and undo while an overlay is open.

### Methods with the same meaning everywhere

| Method | Meaning |
|---|---|
| `update` | handle one message |
| `view` | build the widgets |
| `reset` | forget typed text or old status messages because the values changed elsewhere |
| `redraw` | clear drawing caches |
| `restyle` | apply the current theme to diagrams that already exist |

## 5. Components

### `App`

It routes messages and holds the logic that involves several components:

- `edited` counts the diagrams with edits, including the opened one. If there are any, closing the window sets
  `is_closing`, which shows the dialog of `closing.rs`.
- `apply_theme_action` redraws everything after a change of the theme. An imported theme also restyles the existing
  diagrams.
- `apply_style_action` restyles the diagrams if the style editor was closed after changing anything.
- When a model was replaced while the gallery is shown, the style editor is closed, because it refers to particles by
  index. A failed or outdated load does not close it.
- While the style editor or the closing question is open, undo and redo are ignored. `Commit` still gets through,
  since it only ends the current undo step.

### `Generator`

The side panel. Its parts:

- **Model:** `Source` says where a model comes from, `Loaded::read` reads it. `Loaded` contains the name, an
  `Arc<dyn Model>` and the number of diagnostics. The SM is built in.
- **Process:** two `ParticleField`s and the number of loops. A field is plain text; `names` splits it at spaces and
  commas and returns `None` if a particle is unknown.
- **Selectors:** `Selectors` is the state of the input fields, `Selection` the parsed and validated result. It is
  converted to a `DiagramSelector` right before generating.
- **Options:** the particles, couplings and vertex degrees that can be chosen for the current model. It is created
  again whenever a model is loaded, and rows that no longer fit are removed (`Selectors::retain`).
- **Operation:** the `Operation` enum says what the generator is doing. There is only one operation at a time, and
  `controls` shows the footer that belongs to it.

| `Operation` | Footer | Ends with |
|---|---|---|
| `Idle` | "Export all" and "Generate" | |
| `Loading` | the same, disabled | `Loaded` |
| `ConfirmingGeneration` | question whether to discard the edits | the answer |
| `Generating` | "Generating…" | `Generated` or "Cancel" |
| `SelectingExportFormat` | choice of the format | the answer |
| `Exporting` | "Exporting…" | `Exported`, also after "Cancel" |

Buttons that would start another operation are disabled while one is running. A file dialog can still be open at that
time, though. If a file or folder is then selected, **the new operation cancels the running one** (`start_run`).

`Generator::request` validates everything. Its error is the hint shown next to the disabled "Generate" button.

**Why `dyn Model` and `dyn Diagrams`:** the generators are generic over the model type, which is only known once the
user picks a file. `TypedModel<M>` and `TypedDiagrams<M>` hide that type, so that the rest of the GUI is not generic.
All code that depends on `M` is in `generator/model.rs`.

### `Gallery`

- `diagrams` are the generated diagrams. They are only drawn when they are needed.
- `thumbnails` holds diagrams that have been drawn and not edited.
- `edits` holds diagrams that were opened and have an undo history. They take precedence over `thumbnails`.

There can be many thousands of diagrams, so the gallery avoids work:

- `grid` creates only the rows that are visible, plus `EXTRA_ROWS`. The others are replaced by empty space of the same
  height, so the scrollbar is correct.
- Every tile is in a `sensor`, which sends `Show` when it becomes visible. Its key contains `revision`, so that it
  fires again after all thumbnails were discarded.
- `draw_pending` draws the requested thumbnails in batches of `BATCH_SIZE`, one batch at a time, the most recently
  requested ones first. Beyond `MAX_PENDING`, the oldest requests are dropped.
- `revision` changes whenever thumbnails become invalid. Results of an older revision are ignored.

Opening a diagram moves its edit from `edits` into the `Editor`, closing the editor moves it back. The opened diagram
is therefore *not* in `edits`, and code that handles all edits has to handle the editor separately, as
`Gallery::restyle` does.

### `Editor`

It connects the diagram, the canvas, the settings and the history. `update` copies the diagram before every message
and compares it afterwards. A difference is recorded as an edit, so **no component has to report its changes**.

### `Canvas`

View state of the editor: `layout`, zoom, translation, selection, grid, snapping. `attaching` means that the next
click chooses what the selected label is attached to. Decorations cannot be selected; they are edited in the settings
of their node or path. The controls in the corner are part of it.

### `Settings`

The panel for the selected element. It opens by itself at the first selection, unless the user already opened or
closed it. Changing the selection resets the state of the input fields. `StyleSettings` and `DecorationSettings` are
also used by the style editor.

`settings::field` and `settings::number` are the rows with a name and a control. The side panel and the menu use
`field` too.

### `Menu`

Export and theme of the opened diagram. Exporting always uses the light theme. `Format` provides the file extension
and the output for both the single export and "Export all".

### `StyleEditor`

It edits the default styles in `Themes` by particle or vertex name. In the editor it shows the particles of the model
that generated the diagrams, in the gallery those of the currently loaded model, which can be different.

### `ui`

One function per styled widget. **All styling belongs here.** Other modules set only sizes, spacing and alignment. If
you need another built-in widget, add a function here instead of styling it on the spot. Colors come from the `iced`
theme, `outline` and `overlay` are the shared helpers.

`tile`, `list_item` and `icon` are canvas programs, because no built-in widget does what they need.

## 6. Coordinates and rendering

### Coordinate systems

| System | Used by | To the next one |
|---|---|---|
| **Diagram** | nodes and paths in `drawing::Canvas`, grid | `Canvas::layout` |
| **Page**, 300 × 300 (`PAGE`) | hit testing, `Message::Move`, label positions | `Canvas::screen(…)` |
| **Widget**, logical pixels | events, painting | |

Both steps are a `drawing::Transform` with `apply` and `invert`. In `program.rs`, `pos` in an `Interaction` is in
widget coordinates; everything passed to `element_at` or `Message::Move` is in page coordinates.

`layout` is computed only for `Message::Fit`, which currently happens once, when the editor is opened. The diagram
must not move by itself while it is edited. There is deliberately no button for it.

Line widths, amplitudes and font sizes in the theme are fractions of the page size (`BASE_SIZE`).

### Drawing a diagram

`drawing::Canvas::draw` calls a `drawing::Backend`. The export uses the backends for SVG, TikZ and Typst, the GUI its
own `ShapeBackend`. Editor, thumbnails and samples all use `draw_diagram`, so they look the same.

`Backend::init` takes no `iced` frame. `ShapeBackend` therefore collects `Shape`s first, and `draw_diagram` paints
them afterwards.

Labels are typeset by `drawing::tex::Formula`, which returns outlines. If the TeX code is invalid, `Formula::new`
returns `None` and the code itself is shown as text. `label_bounds` must match `draw_label`, since it is used for
selecting labels.

### Layers

The editor canvas returns two geometries:

1. The background with the highlight of the hovered and selected elements, the grid and the control lines. It is
   painted every time.
2. The diagram. It is kept in `Caches`, one cache for the light and one for the dark theme.

**The cached drawing does not notice changes.** After changing a diagram or theme, `redraw` has to be called.
`Canvas::update` does that for every message; other changes need an explicit call.

### Renderers

The desktop version renders on the CPU with `vello-cpu`. The browser version uses `wgpu`, with WebGPU or WebGL, and
falls back to `vello-cpu`. This is set by the features of `iced` in `Cargo.toml`: the second `iced` entry adds the
browser features to those of the first.

The two renderers differ in details, see section 12. Check changes to `backend.rs` with both.

## 7. Pointer input

Everything works with a mouse, a trackpad and a touch screen. `canvas/program.rs` handles this with the `Interaction`
state, which exists only in the widget and not in `Canvas`:

```text
Hovering ──press on canvas──▶ Pressing ──moved far enough──▶ Dragging   (movable element)
    ▲                            │    └──────────────────────▶ Panning    (anything else)
    │                            │ release: Message::Select
    └────────────────────────────┘

Hovering ──right button──▶ Panning
one finger down ──second finger──▶ Pinching ──one finger lifted──▶ Panning
```

- `Pointer` identifies the mouse button or finger that started the interaction. Others are ignored, except for the
  second finger of a pinch.
- Touch input has larger tolerances (`TOUCH_REACH`, `TOUCH_CLICK_DISTANCE`).
- `element_at` decides what is hit: the nearest node or control point first, then labels, then paths.
- While dragging, the position is read with `cursor.observe()`. The drag then continues when the pointer is above a
  panel, where the cursor would otherwise count as unavailable.
- The canvas only sends messages. Moving, snapping and zooming happen in `canvas/mod.rs`.

`Interaction` refers to elements by index and is not part of the diagram, so it has to be reset when the diagram
changes in another way, for example by undo. The widget state cannot be accessed from outside. Instead,
`Canvas::reset_interaction` increases `Canvas::revision`, and `Program::update` starts over with the element under the
pointer when it sees a new revision. This also ends a running drag. `Editor` calls it after undo, redo and every
message of the settings. A widget can be painted before it gets the next event, so painting must not rely on this:
use `control_point`, which returns `None` if the control point no longer exists.

`ui/tile.rs` and `settings/color_picker.rs` have their own, smaller pointer handling.

## 8. Edits and undo

`History` stores whole copies of the diagram, which are small. One user action should be one undo step, although
dragging or moving a slider sends many messages:

1. `record` stores the diagram *before* the first change and sets `is_recording`. Further changes do not add a step.
2. `Commit` ends the step. `History::subscription` sends it whenever the left mouse button is released or a finger is
   lifted, anywhere in the window.
3. If the diagram is the same as before the step, `Commit` removes the step again.

Text input is not separated by mouse clicks, so everything typed until the next click is one step.

A diagram counts as edited if there is something to undo. Edits are kept while the application runs and are discarded
by generating again, after a confirmation.

## 9. Themes and styles

There are two unrelated kinds of theme:

- `iced::Theme` styles the widgets. It follows the light or dark setting of the system.
- `drawing::Theme` styles the diagrams. `Themes` contains one for light and one for dark mode, and `Themes::active`
  returns the one that fits the current `iced::Theme`.

The two drawing themes differ only in the foreground and background colors. Everything else is changed through
`Themes::edit`, which **must be used to keep them equal**; code that needs a size or style reads it from `light`.

Styles of particles and vertices are copied into the diagram when it is drawn by `Diagrams::draw`. Changing them later
therefore has no effect on existing diagrams, until they are restyled:

- `Gallery::restyle` draws every edited diagram again and copies the styles, line types and decorations from the new
  drawing, keeping the positions. **This replaces styles that the user had set for single elements.** It is one undo
  step.
- Thumbnails without edits are simply discarded and drawn again.

Sizes such as the font size or the amplitudes are read from the theme while drawing and take effect immediately.

A theme file is `Themes` as JSON, with `light` and `dark`. Missing values inside them get the defaults of
`drawing::Theme`.

## 10. Background work

Loading, generating, drawing thumbnails and exporting all follow the same pattern: `Task::future` with an async block
that does blocking work. On the desktop, `iced` runs it on a `tokio` thread pool. No threads are created by hand, and
the generators use `rayon` internally.

```rust
Task::future(async move {
    let result = catch_unwind(AssertUnwindSafe(|| work())).unwrap_or_else(|_| Err(…));
    Message::Finished(run, result)
})
```

- **`catch_unwind` is required**, see section 12.
- **Results can be outdated.** Loading, generating and exporting get a new number from `Generator::start_run`, which
  is stored in the `Operation` and sent along with the result. A result with a different number than the current
  operation is ignored. `Gallery::revision` does the same for thumbnails.
- **Cancelling** uses an `Arc<AtomicBool>`, which is also stored in the `Operation`. The export checks it before every
  file and then reports how many were written. The generation checks it in selector functions, see section 12.

In the browser there is only one thread. Work blocks the page, and "Cancel" has no effect.

## 11. Platform differences

`files`, `clipboard` and `logging` each have a `native.rs` and a `web.rs` with **the same public functions and
types**, and `mod.rs` exports one of them. The rest of the code does not need `cfg`. Smaller differences are constants:

| Constant | Desktop | Browser | Used for |
|---|---|---|---|
| `window::HAS_CONTROLS` | `true` | `false` | window bar, resize edges |
| `files::HAS_SAVE_DIALOG` | `true` | `false` | choice of the file, "Saved to…", "Export all" |
| `logging::OUTPUT` | terminal | browser console | text of messages |

| | Desktop | Browser |
|---|---|---|
| UFO model | folder | all `.py` files, read with `UFOModel::read_files` |
| Export | save dialog | download |
| Clipboard | `iced::clipboard` | `navigator.clipboard`, only over HTTPS or on `localhost` |
| Diagnostics | stderr, by the parsers | console, errors and warnings separately |
| Panic | `color_eyre` report | overlay with a "Reload" button |

`UFOSource` and `QGRAFSource` are paths on the desktop and the contents of the files in the browser.

The libraries of the workspace log through `log`, only the GUI uses `tracing`, which also receives the messages of
`log`.

## 12. Workarounds

Each of these has a comment starting with `Workaround:` in the code, so `grep -rn "Workaround:"` in this crate lists
them all. **Keep the comments and this section in sync**, and remove both together with the workaround.

They were checked with `iced` at `ff681e59`, the `winit` fork it uses (0.30.13), `wgpu` 30.0.2 and `rfd` 0.18.0. After an update, check
whether they are still needed.

### Browser

**Canvas size at startup** (`initial_size.rs`)
- *Problem:* `winit` learns the size of the canvas from the first `ResizeObserver` event. The renderer can be created
  before that event, and `wgpu` then panics because the surface has no size. Without the workaround, the application
  crashed at startup in Firefox.
- *Solution:* the first `ResizeObserver` that is created calls its callback right away with the current size.
  Afterwards the original class is restored.
- *Remove when:* the application starts reliably without it.

**Missing icons and diagrams with WebGL** (`webgl_resolve.rs`)
- *Problem:* `wgpu` leaves the scissor test enabled when it resolves a multisampled target. WebGL2 applies it to
  `blitFramebuffer`, so parts of the drawing are cut off. In Firefox, icons and whole thumbnails were missing.
- *Solution:* `blitFramebuffer` is replaced by a version that disables the test first. `wgpu` enables it again by
  itself when it is needed.
- *Remove when:* `wgpu-hal` disables the test in `ResolveAttachment`.
- WebGPU is not affected. To reproduce it, the browser has to use WebGL.

**No clipboard** (`clipboard/web.rs`)
- *Problem:* the clipboard of `iced` always returns an error on WASM.
- *Solution:* `navigator.clipboard.writeText` is called directly. This is the reason for the dependency on
  `wasm-bindgen-futures`.

**No folder dialog** (`files/web.rs`, `open_ufo`)
- *Problem:* `rfd` cannot pick folders on WASM.
- *Solution:* the user selects all `.py` files of the model. `read_ufo` reports a missing `__init__.py`.
  `open_folder` does nothing, since "Export all" is not available in the browser.

**Extra dialog when saving** (`files/web.rs`, `write`)
- *Problem:* `rfd` saves by showing its own dialog with a download link.
- *Solution:* a link is created and clicked by the code. Its URL is released after a minute, because the browser does
  not report when the download is finished.

**Diagnostics of the parsers** (`logging/web.rs`, `report` and `strip_colors`)
- *Problem:* `DiagnosticContainer::emit` prints to stderr, which does not exist in the browser. The rendered text also
  contains ANSI color codes, which the console would show as text.
- *Solution:* the diagnostics are rendered into a string and the codes are removed.

**Panics** (`logging/web.rs`, `init`)
- *Problem:* a panic aborts the WASM module, and the page just stops reacting.
- *Solution:* the panic hook shows an overlay made of plain HTML, which works without the application.

### Drawing

**Line widths** (`canvas/backend.rs`, `Shape::draw`)
- *Problem:* `Frame::scale` changes the size of a path but not the width of its stroke, in both renderers.
- *Solution:* every width is multiplied by `scale`. This also applies to new kinds of strokes.

**Dashed and dotted lines** (`canvas/backend.rs`, `Polyline`)
- *Problem:* `iced::LineDash` depends on the renderer: `wgpu` splits the path before the frame is transformed,
  `vello-cpu` afterwards. Dashes have different lengths when the frame is scaled, and `wgpu` replaces curved dashes by
  straight lines.
- *Solution:* dashes are built as separate pieces of the path, dots as filled circles.
- `draw_control_lines` in `canvas/program.rs` does use `LineDash`. This is fine because its frame is not transformed
  and its lines are straight.

**Hovering over tiles** (`ui/tile.rs`, end of `update`)
- *Problem:* a canvas is only painted again by itself when the mouse cursor changes its shape.
- *Solution:* tiles request it for every pointer event they handle.

### Input

**Tiles are not buttons** (`ui/tile.rs`)
- *Problem:* a button of `iced` captures the touch that presses it. The surrounding scrollable then never sees it, and
  scrolling by dragging a tile is impossible.
- *Solution:* a transparent canvas on top of the content detects clicks without capturing anything. If the finger
  moves too far, it is not a click.

**Panels above the canvas** (`canvas/program.rs`, `update_touch`)
- *Problem:* the position in a touch event does not say whether a panel covers the canvas there. The cursor does, but
  it is not tied to one finger.
- *Solution:* a new touch has to pass both checks.

**Keyboard shortcuts** (`app.rs`, `is_blocked`)
- *Problem:* the shortcuts are received by a global subscription, even while an overlay covers the editor.
- *Solution:* `App` ignores undo and redo in that case. New shortcuts need the same check.

**Gray colors** (`settings/color_picker.rs`, `hsv`)
- *Problem:* gray, black and white have no hue in RGB. Converting the color back would make the hue jump to red while
  dragging.
- *Solution:* the picked HSV color is stored and used as long as it matches the actual color.

**Black means "Automatic"** (`settings/color_picker.rs`, `is_automatic`)
- *Problem:* `drawing::Color` has no value for "use the foreground color". `feyngraph-drawing` uses `Color::default()`
  for that, which is black.
- *Solution:* the picker shows this value as "Automatic". Pure black can therefore not be set for a single element;
  in dark mode it is drawn in the light text color.

### Window

**Dragging the window** (`window.rs`, `Grab`)
- *Problem:* once the window is dragged, the system handles the pointer. Starting at the press would swallow the
  release and the double click for maximizing.
- *Solution:* the drag starts after `DRAG_THRESHOLD`, or when the pointer leaves the bar. The press event has no
  position, so the first movement sets the start.

**Resizing the window** (`window.rs`, `edges`)
- *Problem:* the window has no system decorations, and therefore no edges to resize it with.
- *Solution:* invisible areas along the edges start the resizing.

### Tasks

**Panics in tasks** (`generator/mod.rs`, `gallery/mod.rs`)
- *Problem:* `tokio` catches a panic in a task, and `iced` drops the handle. No message would arrive, and the GUI would
  show "Generating…" forever. This does happen, for example with UFO files the parser cannot handle.
- *Solution:* `catch_unwind` turns it into an error message. In the browser it has no effect, there the overlay is
  shown instead.

**Cancelling a generation** (`generator/model.rs`, `cancel_with`)
- *Problem:* `feyngraph-core` cannot cancel a running generation.
- *Solution:* a topology function and a diagram function are added to the selector. They accept everything, but unwind
  when the generation was cancelled. `resume_unwind` does not call the panic hook, so nothing is printed.
- *Limits:* cancelling takes effect at the next topology or diagram. Topology functions are combined with *or*, so if
  the GUI ever offers its own topology functions, this one would make them useless.

### Build

**Branch of `iced`** (`Cargo.toml`)
- *Problem:* the desktop version depends on the `vello-cpu` renderer, which is still being developed in `iced`.
- *Solution:* `iced` is taken from the development branch `vello-cpu-reloaded`. `Cargo.lock` fixes the revision, but
  `cargo update` moves it and can bring in breaking changes. Update `iced` separately and on purpose.
- *Remove when:* a release of `iced` contains the renderer. In December 2026, `master` had it too, but with the older
  `vello_cpu` 0.4 instead of 0.5. Whether the GUI works with `master` has not been tried.

**`float_roundtrip`** (`Cargo.toml`)
- By default, `serde_json` can change the last digit of a number while parsing. Importing an exported theme would then
  count as a change.

### Not a workaround, but easy to break

`drag_handle` in `window.rs` has only one caller, but cannot be inlined: the compiler then no longer knows the message
type of the `mouse_area`.

## 13. Decisions to keep

These were made on purpose. Ask the maintainer before changing them.

- The desktop version renders on the CPU only.
- `fira-sans` is the only font, without further font dependencies.
- The canvas is opaque, the panels above it are slightly transparent. The window itself is never transparent.
- The diagram is only fitted to the page on request, never automatically.
- Decorations cannot be selected.
- Names in the GUI match those in the code, for example the variants of `LineStyle`.
- Labels are always typeset as TeX, even if a model has no TeX names and the result looks odd.
- The GUI shows single `drawing::Canvas`es and does not use `CanvasGrid`.
- "Export all" replaces existing files without asking and exists only on the desktop.
- Exports always use the light theme.
- `SimpleModel` has no display names on purpose. Do not add them for the GUI.

## 14. Known limitations

- Diagrams and edits cannot be saved and opened again, only exported.
- Elements can be moved and changed, but not added or removed.
- In the browser, long generations freeze the page and cannot be cancelled.
- Restyling replaces the styles of single elements, see section 9.
- Pure black cannot be chosen for a single element, see section 12.
- Not tried by hand so far: Chrome, Safari, a real touch screen and the native file dialogs.

## 15. Recipes

**Add a setting for the theme:** add a variant to `menu::theme::Message`, change the value with `themes.edit` in
`update` and add a `size` or `number` row in `view`. It then appears in both the side panel and the menu, and in the
theme files. If the value is stored in the diagram instead of being read while drawing, existing diagrams also have to
be restyled.

**Add a setting for paths, labels or nodes:** add a variant to the `Message` in the matching file in `settings` and
change the diagram in `update`. Undo and redrawing work without further code. A setting in `style.rs` or
`decoration.rs` also appears in the style editor.

**Add a selector:** extend `Selection` and `Selection::selector`, then `Selectors` with its input fields, `selection`,
`len` (the number in the title) and, if it depends on the model, `retain` and `Options`.

**Add an export format:** implement `drawing::Backend` in `feyngraph-drawing` and add a variant to
`menu::export::Format`, including `ALL`. The format question of "Export all" in `Generator::controls` lists the
formats one by one and needs a new button.

**Add a model format:** add a variant to `generator::model::Source`, read it in `Loaded::read` and implement reading
the file in both `files/native.rs` and `files/web.rs`. The model type needs `ModelBase` with particles that implement
`ParticleDraw`.

**Add a platform-dependent function:** implement it with the same signature in `native.rs` and `web.rs`. If it cannot
work on one platform, add a constant like `HAS_SAVE_DIALOG` and hide the button there.

**Add a widget:** put the styled version in its own file in `ui` and export it in `ui/mod.rs`.

**Add an operation to the generator:** add a variant to `Operation`. The compiler then points to the places that need
it. If it runs in the background, it needs a `run` from `start_run` and an arm in `Operation::run`.

**Add background work:** follow the pattern in section 10, including `catch_unwind`. Decide what happens if the result
arrives when it is no longer wanted.
