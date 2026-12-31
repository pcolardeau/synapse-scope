//! The brain: its animation, turning it, and picking a neuron.

use std::cell::RefCell;
use std::rc::Rc;

use leptos::html::{Canvas, Div};
use leptos::prelude::*;
use synapse_core::Area;
use web_sys::{HtmlElement, KeyboardEvent, PointerEvent};

use crate::browser::{Shared, every_frame, listen, on_resize, pixel_ratio, prefers_less_motion};
use crate::geometry;
use crate::geometry::{FIRST_LAYER_LABEL, LAST_LAYER_LABEL, Layout, Pose, Shape, View, area_label};
use crate::renderer::Renderer;
use crate::theme::area_color;

/// How long the picture keeps moving after the last change, in milliseconds.
const SETTLING: f64 = 2500.0;
/// How far one arrow key turns the brain, in radians.
const KEY_TURN: f64 = 0.15;

/// What the brain shows, and what it tells the page.
pub trait Source: Copy + Send + Sync + 'static {
    /// Follows every change, in an effect.
    fn track(self);
    fn clock(self) -> Clock;
    /// The current token has been shown for long enough.
    fn advance(self);
    /// Sets how bright each point should get, units first and then heads. Returns whether it shows
    /// pushes on the next word, and then marks those that push away.
    fn aim(self, light: &mut [f32], away: &mut [bool]) -> bool;
    fn chosen(self) -> Option<usize>;
    fn choose(self, unit: usize);
    fn warn(self, message: &'static str);
}

#[derive(Debug, Clone, Copy)]
pub struct Clock {
    /// Changes with the current token, and when playing starts or stops.
    pub beat: u64,
    pub playing: bool,
    /// Playing, with somewhere to go.
    pub due: bool,
}

/// The words in the corner.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Now {
    pub what: String,
    pub token: String,
}

/// How bright a unit gets, given its strength as a multiple of its usual one.
pub fn unit_light(times: f32) -> f32 {
    if times < 1.5 {
        0.0
    } else {
        (0.16 + (times - 1.5) / 7.0).min(1.0)
    }
}

/// How bright a head gets, given its strength as a multiple of its usual one.
pub fn head_light(times: f32) -> f32 {
    ((times - 0.8) / 1.6).clamp(0.0, 1.0)
}

struct Stage {
    shape: Shape,
    places: Vec<[f32; 3]>,
    renderer: Option<Renderer>,
    calm: bool,
    /// How bright each point should get for the current token.
    target: Vec<f32>,
    /// How bright each point is now.
    glow: Vec<f32>,
    /// The points that push away from the word, while the brain shows pushes.
    away: Vec<bool>,
    showing_pushes: bool,
    /// What is sent to the graphics card: `glow`, negative where `away`.
    light: Vec<f32>,
    pose: Pose,
    drag: Option<Drag>,
    width: f64,
    height: f64,
    /// The viewer's beat that `target` belongs to, and when it began.
    beat: Option<u64>,
    since: f64,
    previous: f64,
    /// Nothing changes after this time, so nothing is drawn.
    settled: f64,
}

struct Drag {
    x: f64,
    y: f64,
    pose: Pose,
    moved: f64,
}

impl Stage {
    /// Finds out how bright each point should get.
    fn aim(&mut self, source: impl Source) {
        self.away.fill(false);
        let pushes = source.aim(&mut self.target, &mut self.away);
        if pushes != self.showing_pushes {
            self.showing_pushes = pushes;
            self.glow.fill(0.0); // the two views mean different things, so they must not mix
        }
    }

    /// Each token sweeps through the layers in order, as it does in the model, then fades.
    fn animate(&mut self, now: f64, pace: f64, playing: bool) {
        let passed = (now - self.previous).min(60.0);
        let wave = if self.calm || !playing {
            f64::INFINITY
        } else {
            (now - self.since) / (pace * 0.75) * (self.shape.layers as f64 + 3.0)
        };
        let fade = (-passed / (pace.max(260.0) * 0.55)).exp() as f32;
        let hold: f32 = if playing { 0.3 } else { 0.85 };
        let Shape {
            layers,
            units,
            heads: per_layer,
        } = self.shape;
        let first_head = self.shape.all_units();
        for layer in 0..layers {
            let distance = (wave - layer as f64).abs() as f32;
            let near = if self.calm {
                1.0
            } else {
                (1.0 - distance / 2.5).max(0.0)
            };
            let lift = if wave > layer as f64 {
                near.max(hold)
            } else {
                near
            };
            let neurons = layer * units..(layer + 1) * units;
            let heads = first_head + layer * per_layer..first_head + (layer + 1) * per_layer;
            for range in [neurons, heads] {
                for (glow, target) in self.glow[range.clone()].iter_mut().zip(&self.target[range]) {
                    *glow = (*glow * fade).max(target * lift);
                }
            }
        }
        if playing && !self.calm && self.drag.is_none() {
            self.pose = self.pose.turned(0.0, passed * 0.000_12);
        }
    }

    fn draw(&mut self, view: &View) {
        let points = self.light.iter_mut().zip(&self.glow).zip(&self.away);
        for ((light, &glow), &away) in points {
            *light = if away { -glow } else { glow };
        }
        if let Some(renderer) = &self.renderer {
            renderer.draw(view, &self.light, self.showing_pushes);
        }
    }

    fn view(&self) -> View {
        View::new(self.pose, self.width, self.height)
    }

    /// Draw again for a while.
    fn wake(&mut self) {
        self.settled = f64::INFINITY;
    }
}

fn set_style(element: &HtmlElement, name: &str, value: &str) {
    // Only fails for a read-only style, which these are not.
    let _ = element.style().set_property(name, value);
}

/// Centers a label on a point, inside the stage.
fn place(element: &HtmlElement, view: &View, point: [f32; 3], fades: bool) {
    let at = view.project(point);
    let width = f64::from(element.offset_width());
    let x = (at.x - width / 2.0).min(view.width - width - 4.0).max(4.0);
    let y = (at.y - 11.0).min(view.height - 24.0).max(2.0);
    set_style(
        element,
        "transform",
        &format!("translate({x:.1}px,{y:.1}px)"),
    );
    if fades {
        let opacity = (at.depth * 3.0 + 0.55).clamp(0.0, 1.0);
        set_style(element, "opacity", &format!("{opacity:.2}"));
    }
}

#[component]
pub fn Brain<S: Source>(
    source: S,
    layout: Layout,
    /// Says what the picture shows.
    #[prop(into)]
    label: Signal<String>,
    #[prop(into)] now: Signal<Now>,
    /// Milliseconds for each token.
    pace: RwSignal<f64>,
) -> impl IntoView {
    let map = Rc::new(layout);
    let points = map.shape.points();
    let stage: Shared<Stage> = Rc::new(RefCell::new(Stage {
        shape: map.shape,
        places: geometry::layout(&map),
        renderer: None,
        calm: prefers_less_motion(),
        target: vec![0.0; points],
        glow: vec![0.0; points],
        away: vec![false; points],
        showing_pushes: false,
        light: vec![0.0; points],
        pose: Pose::default(),
        drag: None,
        width: 1.0,
        height: 1.0,
        beat: None,
        since: 0.0,
        previous: 0.0,
        settled: f64::INFINITY,
    }));

    let frame_ref = NodeRef::<Div>::new();
    let canvas_ref = NodeRef::<Canvas>::new();
    let ring_ref = NodeRef::<Div>::new();
    let area_refs: [NodeRef<Div>; 6] = std::array::from_fn(|_| NodeRef::new());
    let first_ref = NodeRef::<Div>::new();
    let last_ref = NodeRef::<Div>::new();
    let blank = RwSignal::new(false);

    // Anything the drawing depends on wakes it up.
    let sleeper = stage.clone();
    Effect::new(move || {
        source.track();
        sleeper.borrow_mut().wake();
    });

    let setup = stage.clone();
    Effect::new(move || {
        let (Some(frame), Some(canvas)) = (frame_ref.get(), canvas_ref.get()) else {
            return;
        };
        let renderer = Renderer::new(&canvas, &map, &setup.borrow().places);
        if renderer.is_none() {
            blank.set(true);
            source.warn("This browser has WebGL2 turned off, so the neuron view is blank. The other panels still work.");
        }
        setup.borrow_mut().renderer = renderer;

        // The browser can take the graphics away, for example after sleep.
        let (lost, restored) = (setup.clone(), setup.clone());
        let map = map.clone();
        let restored_canvas = canvas.clone();
        listen(&canvas, "webglcontextlost", move |event| {
            event.prevent_default();
            lost.borrow_mut().renderer = None;
        });
        listen(&canvas, "webglcontextrestored", move |_| {
            let mut stage = restored.borrow_mut();
            stage.renderer = Renderer::new(&restored_canvas, &map, &stage.places);
            stage.wake();
        });

        let sized = setup.clone();
        let element = frame.clone();
        on_resize(&frame, move || {
            let mut stage = sized.borrow_mut();
            stage.width = f64::from(element.client_width().max(1));
            stage.height = f64::from(element.client_height().max(1));
            canvas.set_width((stage.width * pixel_ratio()) as u32);
            canvas.set_height((stage.height * pixel_ratio()) as u32);
            stage.wake();
        });

        let stage = setup.clone();
        every_frame(move |now| {
            let Clock { beat, playing, due } = source.clock();
            let mut stage = stage.borrow_mut();
            if stage.beat != Some(beat) {
                stage.beat = Some(beat);
                stage.since = now;
                stage.aim(source);
            }
            let pace = pace.get_untracked();
            if due && now - stage.since > pace {
                // Changing the state wakes the stage, so it must be free.
                drop(stage);
                source.advance();
                return;
            }
            if playing || stage.settled == f64::INFINITY {
                stage.settled = now + SETTLING;
            }
            if now > stage.settled {
                stage.previous = now;
                return;
            }
            stage.animate(now, pace, playing);
            stage.previous = now;
            let view = stage.view();
            stage.draw(&view);
            for (area, label) in area_refs.iter().enumerate() {
                if let Some(label) = label.get_untracked() {
                    place(&label, &view, area_label(area), true);
                }
            }
            for (label, at) in [(first_ref, FIRST_LAYER_LABEL), (last_ref, LAST_LAYER_LABEL)] {
                if let Some(label) = label.get_untracked() {
                    place(&label, &view, at, false);
                }
            }
            let chosen = untrack(|| source.chosen());
            let place = chosen.and_then(|unit| stage.places.get(unit).copied());
            if let (Some(ring), Some(place)) = (ring_ref.get_untracked(), place) {
                let at = view.project(place);
                let to = format!("translate({:.1}px,{:.1}px)", at.x, at.y);
                set_style(&ring, "transform", &to);
            }
        });
    });

    let down = stage.clone();
    let on_down = move |event: PointerEvent| {
        let mut stage = down.borrow_mut();
        stage.drag = Some(Drag {
            x: f64::from(event.client_x()),
            y: f64::from(event.client_y()),
            pose: stage.pose,
            moved: 0.0,
        });
        if let Some(frame) = frame_ref.get_untracked() {
            // Keeps the drag going outside the stage. Without it, dragging still works inside.
            let _ = frame.set_pointer_capture(event.pointer_id());
        }
    };
    let moving = stage.clone();
    let on_move = move |event: PointerEvent| {
        let mut stage = moving.borrow_mut();
        let Some(drag) = &mut stage.drag else { return };
        let dx = f64::from(event.client_x()) - drag.x;
        let dy = f64::from(event.client_y()) - drag.y;
        drag.moved = drag.moved.max(dx.hypot(dy));
        let pose = drag.pose.turned(dx * 0.006, -dy * 0.006);
        stage.pose = pose;
        stage.wake();
    };
    let up = stage.clone();
    let on_up = move |event: PointerEvent| {
        let found = {
            let mut stage = up.borrow_mut();
            let Some(drag) = stage.drag.take() else {
                return;
            };
            let Some(frame) = frame_ref.get_untracked().filter(|_| drag.moved <= 6.0) else {
                return;
            };
            let bounds = frame.get_bounding_client_rect();
            let x = f64::from(event.client_x()) - bounds.left();
            let y = f64::from(event.client_y()) - bounds.top();
            let units = &stage.target[..stage.shape.all_units()];
            stage.view().pick(&stage.places, units, x, y)
        };
        if let Some(neuron) = found {
            source.choose(neuron);
        }
    };
    let cancel = stage.clone();
    let on_cancel = move |_: PointerEvent| cancel.borrow_mut().drag = None;
    let on_key = move |event: KeyboardEvent| {
        let (yaw, roll) = match event.key().as_str() {
            "ArrowLeft" => (-KEY_TURN, 0.0),
            "ArrowRight" => (KEY_TURN, 0.0),
            "ArrowUp" => (0.0, KEY_TURN),
            "ArrowDown" => (0.0, -KEY_TURN),
            _ => return,
        };
        event.prevent_default();
        let mut stage = stage.borrow_mut();
        stage.pose = stage.pose.turned(yaw, roll);
        stage.wake();
    };

    view! {
        <div
            id="stage"
            tabindex="0"
            role="group"
            aria-label="Brain view. The arrow keys turn it."
            node_ref=frame_ref
            on:pointerdown=on_down
            on:pointermove=on_move
            on:pointerup=on_up
            on:pointercancel=on_cancel
            on:keydown=on_key
        >
            <canvas
                id="gl"
                role="img"
                aria-label=label
                node_ref=canvas_ref
            ></canvas>
            <p id="blank" class="soft" hidden=move || !blank.get()>
                "The neuron view needs WebGL2, which this browser has turned off."
            </p>
            <div id="tags" aria-hidden="true">
                {Area::ALL
                    .into_iter()
                    .zip(area_refs)
                    .map(|(area, label)| {
                        view! {
                            <div class="tag" node_ref=label>
                                <i style:background=area_color(area)></i>
                                {area.theme()}
                            </div>
                        }
                    })
                    .collect_view()}
                <div class="tag soft" node_ref=first_ref>"First layer"</div>
                <div class="tag soft" node_ref=last_ref>"Last layer"</div>
            </div>
            <div id="ring" node_ref=ring_ref hidden=move || source.chosen().is_none()></div>
            <div id="now">
                <span class="soft small" id="nowWhat">{move || now.get().what}</span>
                <b id="nowTok">{move || now.get().token}</b>
            </div>
        </div>
    }
}
