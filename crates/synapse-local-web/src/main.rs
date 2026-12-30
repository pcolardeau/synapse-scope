//! The page for your own models: Ollama writes, and a replay of the same words shows what fired.

mod certainty;
mod client;
mod evidence;
mod guard;
mod lens;
mod origin;
mod panels;
mod swap;
mod viewer;

use leptos::prelude::*;
use leptos::task::spawn_local;
use synapse_brain::brain::{Clock, head_light, unit_light};
use synapse_brain::browser::prefers_less_motion;
use synapse_brain::text::token_name;
use synapse_brain::{Brain, Layout, Now, Source};
use synapse_core::FrameRole;
use synapse_core::frame::{USUAL_HEAD, decode_strength};
use synapse_protocol::local::{Readiness, Unit};

use certainty::Knows;
use client::Scope;
use evidence::Gathered;
use guard::Guardrail;
use lens::Layers;
use origin::Altered;
use panels::{
    Agreement, Areas, Composer, Conversation, Heads, NextWord, TheResponse, Transport, Units,
    WhatIsReal,
};
use swap::Biased;
use viewer::Viewer;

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

    fn aim(self, light: &mut [f32], _: &mut [bool]) -> bool {
        self.viewer.with_untracked(|v| {
            light.fill(0.0);
            let (Some(moment), Some(anatomy)) = (v.moment(), v.anatomy()) else {
                return;
            };
            let (units, heads) = light.split_at_mut(viewer::shape(anatomy).all_units());
            for (light, &stored) in units.iter_mut().zip(&moment.activations) {
                *light = unit_light(decode_strength(stored));
            }
            for (light, &stored) in heads.iter_mut().zip(&moment.heads) {
                *light = head_light(f32::from(stored) / USUAL_HEAD);
            }
        });
        false
    }

    fn chosen(self) -> Option<usize> {
        self.read(Viewer::unit)
    }

    fn choose(self, unit: usize) {
        self.update(|v| v.select_unit(unit));
    }

    fn warn(self, message: &'static str) {
        self.update(|v| v.warn(message));
    }
}

/// 458752 as "458,752".
pub fn grouped(number: usize) -> String {
    let digits = number.to_string();
    let mut text = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

pub fn unit_word(unit: Unit) -> &'static str {
    match unit {
        Unit::Neuron => "neuron",
        Unit::Expert => "expert",
    }
}

/// The model named after the # in the address.
fn wanted() -> Option<String> {
    let hash = window().location().hash().unwrap_or_default();
    let name = js_sys::decode_uri_component(hash.trim_start_matches('#')).ok()?;
    Some(String::from(name)).filter(|n| !n.is_empty())
}

/// The name of the tool, with the mark beside it. The six nodes keep the colours they have
/// everywhere else; only the hub takes the accent, so the mark cannot be read as a reading.
#[component]
fn Logo() -> impl IntoView {
    let nodes = [
        (16.0, 6.5, "#338ced"),
        (24.2, 11.2, "#e76624"),
        (24.2, 20.8, "#00a888"),
        (16.0, 25.5, "#d28e05"),
        (7.8, 20.8, "#e24d8b"),
        (7.8, 11.2, "#0aac23"),
    ];
    let spokes = nodes.iter().map(|&(x, y, _)| {
        view! { <line x1="16" y1="16" x2=x.to_string() y2=y.to_string()/> }
    });
    let dots = nodes.iter().map(|&(x, y, fill)| {
        view! { <circle cx=x.to_string() cy=y.to_string() r="2.6" fill=fill/> }
    });
    view! {
        <div class="logo">
            <svg class="mark" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
                <g class="spokes">{spokes.collect_view()}</g>
                <circle cx="16" cy="16" r="3.4" class="hub"/>
                {dots.collect_view()}
            </svg>
            <span class="word">"Synapse" <b>"Scope"</b></span>
        </div>
    }
}

#[component]
fn ModelPicker(scope: Scope) -> impl IntoView {
    let models = Memo::new(move |_| scope.read(|v| v.models().to_vec()));
    let chosen = Memo::new(move |_| scope.read(|v| v.chosen().cloned()));
    let setup = move || {
        let chosen = chosen.get()?;
        let Readiness::NeedsSetup(size) = chosen.readiness else {
            return None;
        };
        let download = match size {
            0 => "Its weights are already here.".into(),
            size => format!(
                "It downloads a second copy of the weights ({:.1} GB) from Ollama's library, because Ollama does not share its own.",
                size as f64 / 1e9
            ),
        };
        Some(format!(
            "Setting it up takes a few minutes, once. {download} Then the model answers 84 short questions, to learn what each part responds to. Keep this page open until it is done."
        ))
    };
    view! {
        <div class="pick">
            <label for="model">"Model"</label>
            <select
                id="model"
                on:change=move |event| {
                    // A new model is a new brain, so the page starts again.
                    let name = String::from(js_sys::encode_uri_component(&event_target_value(&event)));
                    let location = window().location();
                    let _ = location.set_hash(&name);
                    let _ = location.reload();
                }
            >
                {move || models.get().into_iter().map(|model| {
                    let state = match model.readiness {
                        Readiness::Ready => "",
                        Readiness::NeedsSetup(_) => ", not set up",
                        Readiness::Unsupported(_) => ", cannot be shown",
                    };
                    let selected = chosen.get_untracked().is_some_and(|c| c.name == model.name);
                    view! {
                        <option value=model.name.clone() selected=selected>
                            {format!("{} ({} weights{state})", model.name, model.parameters)}
                        </option>
                    }
                }).collect_view()}
            </select>
            {move || setup().map(|about| view! {
                <button
                    id="setup"
                    disabled=move || scope.read(|v| v.busy())
                    on:click=move |_| scope.act(|v| v.set_up())
                >
                    "Set it up"
                </button>
                <p class="small soft">{about}</p>
            })}
        </div>
    }
}

#[component]
fn LocalBrain(scope: Scope, layout: Layout, pace: RwSignal<f64>) -> impl IntoView {
    let label = Signal::derive(move || {
        scope.read(|v| {
            v.anatomy().map(|a| {
                let count = grouped(viewer::shape(a).all_units());
                format!(
                    "{count} {}s in {} layers. Brighter dots are firing harder on the current token.",
                    unit_word(a.unit),
                    a.layers
                )
            })
        })
        .unwrap_or_default()
    });
    let now = Signal::derive(move || {
        scope.read(|v| {
            let Some(moment) = v.moment() else {
                return Now::default();
            };
            let (what, token) = match moment.role {
                _ if moment.activations.is_empty() => {
                    ("Too long ago to show", token_name(&moment.text))
                }
                FrameRole::User => ("Reading your word", token_name(&moment.text)),
                FrameRole::ReplyStart => ("Finished reading, choosing the first word", "…".into()),
                FrameRole::Reply => ("Just said", token_name(&moment.text)),
            };
            Now {
                what: what.into(),
                token,
            }
        })
    });
    view! { <Brain source=scope layout label now pace/> }
}

#[component]
fn App() -> impl IntoView {
    // Different for each visit, so that the server does not carry on an earlier chat.
    let chat = (js_sys::Math::random() * f64::from(u32::MAX)) as u32;
    let scope = Scope::new(Viewer::new(prefers_less_motion(), chat));
    let pace = RwSignal::new(340.0);
    spawn_local(async move {
        match client::models().await {
            Ok(models) => scope.act(|v| v.list(models, wanted().as_deref())),
            Err(reason) => scope.update(|v| v.warn(&format!("{reason} Then reload this page."))),
        }
    });
    let anatomy = Memo::new(move |_| scope.read(|v| v.anatomy().cloned()));
    // There is nothing to measure before the first message.
    let quiet = Memo::new(move |_| scope.read(|v| v.length() == 0));
    let intro = move || match anatomy.get() {
        Some(a) => format!(
            "{}, drawn one dot per {}: {} of them. Ollama writes the reply. The same words then run through the same model here, and every flash is measured.",
            a.name,
            unit_word(a.unit),
            grouped(viewer::shape(&a).all_units())
        ),
        None => {
            "Chat with a model that Ollama runs on this computer, and watch what happens inside it."
                .into()
        }
    };
    view! {
        <main>
            <div class="top">
                <header>
                    <Logo/>
                    <h1>"Inside your own models " <span class="version">{VERSION}</span></h1>
                    <p class="soft" id="intro">{intro}</p>
                    <ModelPicker scope/>
                </header>
                <section class="view" aria-label="What is firing">
                    {move || {
                        anatomy.track();
                        // Only there once, when the model opens.
                        scope.viewer.try_update_untracked(Viewer::take_layout).flatten().map(|layout| {
                            view! { <LocalBrain scope layout pace/> }
                        })
                    }}
                    <Transport scope pace/>
                </section>
                <section class="talk" aria-label="Conversation">
                    <Conversation scope/>
                    <Composer scope/>
                </section>
            </div>
            {move || anatomy.get().map(|anatomy| view! {
                <div class="measured" hidden=move || quiet.get()>
                <TheResponse scope/>
                <Areas scope/>
                <div class="three">
                    <NextWord scope/>
                    <Heads scope anatomy=anatomy.clone()/>
                    <Units scope unit=anatomy.unit per_layer=anatomy.units as usize/>
                </div>
                <Agreement scope newer=anatomy.newer/>
                </div>
                // These five stand side by side rather than one below the other, so a wide
                // screen shows what can be asked of the model at a glance instead of a
                // column of narrow panels down the left edge.
                <div class="tools">
                    <Layers scope/>
                    <Knows scope/>
                    <Biased scope/>
                    <Guardrail scope/>
                    <Altered scope anatomy=anatomy.clone()/>
                    <Gathered/>
                </div>
                <WhatIsReal anatomy/>
            })}
        </main>
    }
}

/// The version of this program. The page is built together with it.
const VERSION: &str = env!("CARGO_PKG_VERSION");

fn main() {
    let page = document();
    page.set_title(&format!("{} {VERSION}", page.title()));
    leptos::mount::mount_to_body(App);
}

#[cfg(test)]
mod tests {
    #[test]
    fn large_numbers_are_grouped() {
        assert_eq!(super::grouped(7), "7");
        assert_eq!(super::grouped(1024), "1,024");
        assert_eq!(super::grouped(458_752), "458,752");
    }
}
