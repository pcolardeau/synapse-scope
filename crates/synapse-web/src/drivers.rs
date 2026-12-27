//! "What drove this word": how much each part of the model pushed the next word.

use leptos::prelude::*;
use synapse_brain::theme::{AWAY, TOWARD, area_color};
use synapse_core::{Area, FrameRole};

use crate::client::Scope;
use crate::text::{neuron_name, signed, word};
use crate::viewer::Against;

fn color(push: f32) -> &'static str {
    if push < 0.0 { AWAY } else { TOWARD }
}

fn direction(push: f32) -> &'static str {
    if push < 0.0 { "away" } else { "toward" }
}

#[component]
pub fn WhatDroveIt(scope: Scope) -> impl IntoView {
    let shares = Memo::new(move |_| scope.read(|v| v.shares().cloned()));
    // The next word and the runner-up, and whether the model is still reading.
    let words = Memo::new(move |_| {
        scope.read(|v| {
            let frame = v.frame()?;
            let drivers = frame.drivers.as_ref()?;
            let reading = frame.role == FrameRole::User;
            let (target, other) = (&drivers.target_text, &drivers.runner_up_text);
            Some((reading, word(target), word(other)))
        })
    });
    let about = move || match words.get() {
        Some((true, target, _)) => {
            format!("If the reply began here, the likeliest next word would be {target}.")
        }
        Some((false, target, _)) => format!("The model chose {target} next."),
        None => "This needs the live model. Send a message to see it.".into(),
    };
    let against = Memo::new(move |_| scope.read(|v| v.against()));
    let choice = move |choice: Against, label: Signal<String>| {
        view! {
            <button
                aria-pressed=move || (against.get() == choice).to_string()
                on:click=move |_| scope.update(|v| v.compare_against(choice))
            >
                {label}
            </button>
        }
    };
    let average = Signal::derive(|| "Why this word".to_string());
    let runner_up = Signal::derive(move || match words.get() {
        Some((_, _, other)) => format!("Why not {other}"),
        None => "Why not the runner-up".into(),
    });

    view! {
        <section class="ruled" id="drivers">
            <div class="head">
                <div>
                    <h2>"What drove this word"</h2>
                    <p id="about">{about}</p>
                    <p class="small soft">
                        {move || match against.get() {
                            Against::Average => "How much each part raised the word's score above the average word's.",
                            Against::RunnerUp => "How much each part raised the word's score above the runner-up's.",
                        }}
                        " Yellow bars to the right pushed toward the word, violet bars to the left pushed away. Direct effect only. A neuron can also matter by feeding later layers, which this does not count."
                    </p>
                </div>
                <div class="choices" role="group" aria-label="Compare with">
                    {choice(Against::Average, average)}
                    {choice(Against::RunnerUp, runner_up)}
                </div>
            </div>
            {move || shares.get().map(|shares| {
                let largest = shares.neurons.first().map_or(1.0, |n| n.1.abs());
                let attention: f32 = shares.attention.iter().sum();
                let mlp: f32 = shares.mlp.iter().sum();
                let layers = shares.attention.iter().chain(&shares.mlp);
                let tallest = layers.map(|p| p.abs()).fold(f32::MIN_POSITIVE, f32::max);
                let neurons = shares.neurons.iter();
                let neurons = neurons.map(|&(id, push)| neuron_row(scope, id, push, largest));
                let areas = Area::ALL.map(|area| {
                    let push = shares.areas[area as usize];
                    view! {
                        <span class="share">
                            <i style:background=area_color(area)></i>
                            {area.name()}
                            <span class="num">{signed(push)}</span>
                        </span>
                    }
                });
                view! {
                    <div class="two">
                        <div>
                            <h3>"The 12 neurons that pushed hardest"</h3>
                            <div id="pushers">{neurons.collect_view()}</div>
                        </div>
                        <div>
                            <h3>"By layer, first to last"</h3>
                            {layer_bars("Attention", attention, &shares.attention, tallest)}
                            {layer_bars("Neurons", mlp, &shares.mlp, tallest)}
                            <p class="small soft">
                                {format!(
                                    "The word being read gave {} on its own. Everything together: {}.",
                                    signed(shares.embedding),
                                    signed(shares.total),
                                )}
                            </p>
                            <h3>"Neurons by area"</h3>
                            <p class="shares">{areas.collect_view()}</p>
                        </div>
                    </div>
                }
            })}
            <button
                id="recolor"
                aria-pressed=move || scope.read(|v| v.showing_pushes()).to_string()
                on:click=move |_| {
                    scope.update(|v| v.toggle_pushes());
                    // The brain can be far up the page from here.
                    if let Some(brain) = document().get_element_by_id("stage") {
                        brain.scroll_into_view();
                    }
                }
            >
                {move || if scope.read(|v| v.showing_pushes()) {
                    "Color the brain by activity again"
                } else {
                    "Color the brain by push"
                }}
            </button>
            <p class="small soft" id="recolorNote" hidden=move || !scope.read(|v| v.showing_pushes())>
                "The brain now shows the 400 neurons that pushed this word hardest: yellow toward it, violet away. The rest stay dark."
            </p>
        </section>
    }
}

fn neuron_row(scope: Scope, id: synapse_core::NeuronId, push: f32, largest: f32) -> impl IntoView {
    let area = scope.viewer.with_untracked(|v| v.area_of(id));
    let width = push.abs() / largest * 50.0;
    let left = if push < 0.0 { 50.0 - width } else { 50.0 };
    view! {
        <button
            type="button"
            aria-pressed=move || (scope.read(|v| v.neuron()) == Some(id)).to_string()
            on:click=move |_| scope.act(|v| v.select_neuron(id))
        >
            <i style:background=area_color(area)></i>
            <span class="name">{neuron_name(id)}</span>
            <span class="push" aria-hidden="true">
                <b
                    style:background=color(push)
                    style:left=format!("{left:.1}%")
                    style:width=format!("{width:.1}%")
                ></b>
            </span>
            <span class="num">{signed(push)}" "<span class="soft">{direction(push)}</span></span>
        </button>
    }
}

/// A bar for each layer, up for toward and down for away.
fn layer_bars(
    name: &'static str,
    total: f32,
    pushes: &[f32],
    tallest: f32,
) -> impl IntoView + use<> {
    let strongest = pushes.iter().enumerate();
    let strongest = strongest.max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
    let label = strongest.map(|(layer, push)| {
        format!(
            "{name} by layer. The strongest is layer {}, {} {}.",
            layer + 1,
            signed(*push),
            direction(*push)
        )
    });
    let bars = pushes.iter().enumerate().map(|(layer, &push)| {
        let height = push.abs() / tallest * 50.0;
        let top = if push < 0.0 { 50.0 } else { 50.0 - height };
        view! {
            <span title=format!("Layer {}: {}", layer + 1, signed(push))>
                <b
                    style:background=color(push)
                    style:top=format!("{top:.1}%")
                    style:height=format!("{height:.1}%")
                ></b>
            </span>
        }
    });
    view! {
        <div class="layers">
            <span class="small">{name}</span>
            <span class="num small">{signed(total)}</span>
            <div role="img" aria-label=label>{bars.collect_view()}</div>
        </div>
    }
}
