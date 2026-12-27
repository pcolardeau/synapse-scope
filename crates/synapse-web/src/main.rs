//! The page: a brain that shows the model at work, and panels that explain it.

mod brain;
mod client;
mod drivers;
mod geometry;
mod panels;
mod renderer;
mod text;
mod theme;
mod viewer;

use std::sync::Arc;

use leptos::prelude::*;
use serde::Deserialize;
use synapse_core::{AreaMap, recording};

use brain::Brain;
use client::{Scope, fetch_text, has_simd, prefers_less_motion};
use drivers::WhatDroveIt;
use panels::{Areas, Composer, Conversation, Heads, Neurons, NextWord, Transport, WhatIsReal};
use viewer::Viewer;

/// assets/area-meta.json
#[derive(Deserialize)]
struct AreaMeta {
    /// Each area's average strength.
    base: [f32; 7],
    /// How the areas were found.
    note: String,
}

#[component]
fn App(map: AreaMap, meta: AreaMeta) -> impl IntoView {
    let viewer = Viewer::new(Arc::new(map), prefers_less_motion(), has_simd());
    let scope = Scope::new(viewer);
    let pace = RwSignal::new(340.0);
    leptos::task::spawn_local(async move {
        let frames = match fetch_text("./demo.json").await {
            Ok(text) => recording::read(&text).map_err(|e| e.to_string()),
            Err(reason) => Err(reason),
        };
        scope.update(|v| match frames {
            Ok(frames) => v.show_recording(frames),
            Err(reason) => v.recording_failed(&reason),
        });
    });
    view! {
        <main>
            <div class="top">
                <header>
                    <h1>"Inside a language model"</h1>
                    <p class="soft">
                        "A real chat model, SmolLM2-135M, drawn one dot per neuron. Every flash is a measured activation."
                    </p>
                </header>
                <section class="view" aria-label="Neurons firing">
                    <Brain scope pace/>
                    <Transport scope pace/>
                </section>
                <section class="talk" aria-label="Conversation">
                    <Conversation scope/>
                    <Composer scope/>
                </section>
            </div>
            <Areas scope base=meta.base/>
            <div class="three">
                <NextWord scope/>
                <Heads scope/>
                <Neurons scope/>
            </div>
            <WhatDroveIt scope/>
            <WhatIsReal note=meta.note/>
        </main>
    }
}

fn main() {
    // Both files are built in, so this only fails if they are damaged, which the tests check.
    let map = AreaMap::from_json(include_str!("../../../assets/area-map.json"));
    let meta = serde_json::from_str(include_str!("../../../assets/area-meta.json"));
    leptos::mount::mount_to_body(move || match (map, meta) {
        (Ok(map), Ok(meta)) => view! { <App map meta/> }.into_any(),
        _ => view! { <p>"This copy of the page is damaged."</p> }.into_any(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_built_in_files_are_valid() {
        AreaMap::from_json(include_str!("../../../assets/area-map.json")).unwrap();
        let meta: AreaMeta =
            serde_json::from_str(include_str!("../../../assets/area-meta.json")).unwrap();
        assert!(meta.base.iter().all(|&b| b > 0.0) && !meta.note.is_empty());
        let demo = recording::read(include_str!("../../../assets/demo.json")).unwrap();
        assert!(demo.len() > 20);
    }
}
