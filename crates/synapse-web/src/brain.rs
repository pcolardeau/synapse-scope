//! Connects the brain to this page's state.

use leptos::prelude::*;
use synapse_brain::brain::{Clock, head_light, unit_light};
use synapse_brain::{Brain, Layout, Now, Shape, Source};
use synapse_core::dims::{ALL_NEURONS, HEADS, LAYERS, NEURONS};
use synapse_core::frame::{USUAL_HEAD, decode_strength};
use synapse_core::{FrameRole, NeuronId};

use crate::client::Scope;
use crate::text::token_name;
use crate::viewer::Viewer;

impl Source for Scope {
    fn track(self) {
        self.viewer.track();
    }

    fn clock(self) -> Clock {
        self.viewer.with_untracked(|v| Clock {
            beat: v.beat(),
            playing: v.playing(),
            due: v.can_advance(),
        })
    }

    fn advance(self) {
        self.update(Viewer::advance);
    }

    fn aim(self, light: &mut [f32], away: &mut [bool]) -> bool {
        self.viewer.with_untracked(|v| {
            light.fill(0.0);
            if v.showing_pushes() {
                if let Some(shares) = v.shares() {
                    let (places, pushes) = &shares.colored;
                    for (&place, &push) in places.iter().zip(pushes) {
                        let place = usize::from(place);
                        if let (Some(light), Some(away)) =
                            (light.get_mut(place), away.get_mut(place))
                        {
                            *light = (f32::from(push).abs() / 127.0).sqrt();
                            *away = push < 0;
                        }
                    }
                }
                return true;
            }
            if let Some(frame) = v.frame() {
                let (neurons, heads) = light.split_at_mut(ALL_NEURONS);
                for (light, &stored) in neurons.iter_mut().zip(&frame.activations) {
                    *light = unit_light(decode_strength(stored));
                }
                for (light, &stored) in heads.iter_mut().zip(&frame.heads) {
                    *light = head_light(f32::from(stored) / USUAL_HEAD);
                }
            }
            false
        })
    }

    fn chosen(self) -> Option<usize> {
        self.read(|v| v.neuron().map(NeuronId::index))
    }

    fn choose(self, unit: usize) {
        if let Some(neuron) = NeuronId::from_index(unit) {
            self.act(|v| v.select_neuron(neuron));
        }
    }

    fn warn(self, message: &'static str) {
        self.update(|v| v.warn(message));
    }
}

#[component]
pub fn ThisBrain(
    scope: Scope,
    /// Milliseconds for each token.
    pace: RwSignal<f64>,
) -> impl IntoView {
    let layout = scope.viewer.with_untracked(|v| Layout {
        shape: Shape {
            layers: LAYERS,
            units: NEURONS,
            heads: HEADS,
        },
        area: v.map.area.clone(),
        choosy: v.map.choosy.clone(),
    });
    let label = Signal::derive(move || {
        let what = if scope.read(|v| v.showing_pushes()) {
            "Brighter dots pushed the next word harder, toward it or away."
        } else {
            "Brighter dots are firing harder on the current token."
        };
        format!("46,080 neurons in 30 layers. {what}")
    });
    let now = Signal::derive(move || {
        scope.read(|v| {
            let Some(frame) = v.frame() else {
                return Now::default();
            };
            let (what, token) = match frame.role {
                FrameRole::User => ("Reading your word", token_name(&frame.text)),
                FrameRole::ReplyStart => ("Finished reading, choosing the first word", "…".into()),
                FrameRole::Reply => ("Just said", token_name(&frame.text)),
            };
            Now {
                what: what.into(),
                token,
            }
        })
    });
    view! { <Brain source=scope layout label now pace/> }
}
