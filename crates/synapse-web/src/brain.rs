//! The brain: its animation, turning it, and picking a neuron.

use std::cell::RefCell;
use std::rc::Rc;

use leptos::html::{Canvas, Div};
use leptos::prelude::*;
use synapse_core::Area;
use synapse_core::dims::{ALL_NEURONS, HEADS, LAYERS, NEURONS};
use synapse_core::frame::{USUAL_HEAD, decode_strength};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{HtmlElement, KeyboardEvent, PointerEvent};

use crate::client::{Scope, Shared, on_resize, pixel_ratio, prefers_less_motion};
use crate::geometry::{
    FIRST_LAYER_LABEL, LAST_LAYER_LABEL, POINTS, Pose, View, area_label, layout,
};
use crate::renderer::Renderer;
use crate::text::token_name;
use crate::theme::area_color;
use crate::viewer::Viewer;
use synapse_core::FrameRole;

/// How long the picture keeps moving after the last change, in milliseconds.
const SETTLING: f64 = 2500.0;
/// How far one arrow key turns the brain, in radians.
const KEY_TURN: f64 = 0.15;

struct Stage {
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
    /// Works out each point's brightness from the current frame.
    fn aim(&mut self, viewer: &Viewer) {
        if self.showing_pushes != viewer.showing_pushes() {
            self.showing_pushes = viewer.showing_pushes();
            self.glow.fill(0.0); // the two views mean different things, so they must not mix
        }
        self.away.fill(false);
        if self.showing_pushes {
            self.target.fill(0.0);
            if let Some(shares) = viewer.shares() {
                let (places, pushes) = &shares.colored;
                for (&place, &push) in places.iter().zip(pushes) {
                    let place = usize::from(place);
                    if let Some(target) = self.target.get_mut(place) {
                        *target = (f32::from(push).abs() / 127.0).sqrt();
                        self.away[place] = push < 0;
                    }
                }
            }
            return;
        }
        let Some(frame) = viewer.frame() else {
            self.target.fill(0.0);
            return;
        };
        let (neurons, heads) = self.target.split_at_mut(ALL_NEURONS);
        for (light, &stored) in neurons.iter_mut().zip(&frame.activations) {
            let times = decode_strength(stored);
            *light = if times < 1.5 {
                0.0
            } else {
                (0.16 + (times - 1.5) / 7.0).min(1.0)
            };
        }
        for (light, &stored) in heads.iter_mut().zip(&frame.heads) {
            *light = ((f32::from(stored) / USUAL_HEAD - 0.8) / 1.6).clamp(0.0, 1.0);
        }
    }

    /// Each token sweeps through the layers in order, as it does in the model, then fades.
    fn animate(&mut self, now: f64, pace: f64, playing: bool) {
        let passed = (now - self.previous).min(60.0);
        let wave = if self.calm || !playing {
            f64::INFINITY
        } else {
            (now - self.since) / (pace * 0.75) * (LAYERS as f64 + 3.0)
        };
        let fade = (-passed / (pace.max(260.0) * 0.55)).exp() as f32;
        let hold: f32 = if playing { 0.3 } else { 0.85 };
        for layer in 0..LAYERS {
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
            let neurons = layer * NEURONS..(layer + 1) * NEURONS;
            let heads = ALL_NEURONS + layer * HEADS..ALL_NEURONS + (layer + 1) * HEADS;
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
pub fn Brain(
    scope: Scope,
    /// Milliseconds for each token.
    pace: RwSignal<f64>,
) -> impl IntoView {
    let map = scope.viewer.with_untracked(|v| v.map.clone());
    let stage: Shared<Stage> = Rc::new(RefCell::new(Stage {
        places: layout(&map),
        renderer: None,
        calm: prefers_less_motion(),
        target: vec![0.0; POINTS],
        glow: vec![0.0; POINTS],
        away: vec![false; POINTS],
        showing_pushes: false,
        light: vec![0.0; POINTS],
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
        scope.viewer.track();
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
            scope.update(|v| {
                v.warn("This browser has WebGL2 turned off, so the neuron view is blank. The other panels still work.");
            });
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
            let (beat, playing, due) = scope
                .viewer
                .with_untracked(|v| (v.beat(), v.playing(), v.can_advance()));
            let mut stage = stage.borrow_mut();
            if stage.beat != Some(beat) {
                stage.beat = Some(beat);
                stage.since = now;
                scope.viewer.with_untracked(|v| stage.aim(v));
            }
            let pace = pace.get_untracked();
            if due && now - stage.since > pace {
                // Changing the state wakes the stage, so it must be free.
                drop(stage);
                scope.update(|v| v.advance());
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
            let chosen = scope.viewer.with_untracked(|v| v.neuron());
            if let (Some(ring), Some(neuron)) = (ring_ref.get_untracked(), chosen) {
                let at = view.project(stage.places[neuron.index()]);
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
            stage.view().pick(&stage.places, &stage.target, x, y)
        };
        if let Some(neuron) = found {
            scope.act(|v| v.select_neuron(neuron));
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

    let role = move || scope.read(|v| v.frame().map(|f| f.role));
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
                aria-label=move || if scope.read(|v| v.showing_pushes()) {
                    "46,080 neurons in 30 layers. Brighter dots pushed the next word harder, toward it or away."
                } else {
                    "46,080 neurons in 30 layers. Brighter dots are firing harder on the current token."
                }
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
                                {area.name()}
                            </div>
                        }
                    })
                    .collect_view()}
                <div class="tag soft" node_ref=first_ref>"First layer"</div>
                <div class="tag soft" node_ref=last_ref>"Last layer"</div>
            </div>
            <div id="ring" node_ref=ring_ref hidden=move || scope.read(|v| v.neuron().is_none())></div>
            <div id="now">
                <span class="soft small" id="nowWhat">
                    {move || match role() {
                        Some(FrameRole::User) => "Reading your word",
                        Some(FrameRole::ReplyStart) => "Finished reading, choosing the first word",
                        Some(FrameRole::Reply) => "Just said",
                        None => "",
                    }}
                </span>
                <b id="nowTok">
                    {move || scope.read(|v| match v.frame() {
                        Some(f) if f.role == FrameRole::ReplyStart => "…".into(),
                        Some(f) => token_name(&f.text),
                        None => String::new(),
                    })}
                </b>
            </div>
        </div>
    }
}

fn listen(target: &web_sys::EventTarget, name: &str, run: impl Fn(web_sys::Event) + 'static) {
    let callback = Closure::<dyn Fn(web_sys::Event)>::new(run);
    let _ = target.add_event_listener_with_callback(name, callback.as_ref().unchecked_ref());
    callback.forget(); // lives as long as the page
}

/// Calls `run` before every repaint, for as long as the page lives.
fn every_frame(mut run: impl FnMut(f64) + 'static) {
    type Callback = Option<Closure<dyn FnMut(f64)>>;
    let own: Shared<Callback> = Rc::default();
    let next = own.clone();
    let request = move || {
        if let Some(callback) = &*next.borrow() {
            let _ = window().request_animation_frame(callback.as_ref().unchecked_ref());
        }
    };
    let again = request.clone();
    *own.borrow_mut() = Some(Closure::new(move |now| {
        run(now);
        again();
    }));
    request();
}
