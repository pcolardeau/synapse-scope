//! "Layer by layer": the model's own answer taking shape, read with its own output matrix.

use leptos::prelude::*;
use synapse_brain::text::percent;

use crate::client::Scope;

const ABOUT: &str = "The stream running through a model stays in one space from end to end, so the model's own final norm and output matrix can be applied to it at any depth, not only at the end. That is done here for every layer, with the real weights. Nothing is drawn.";

const CAVEAT: &str = "It is a lens, not a transcript. Early layers are read through a head that was trained on the last one, so this shows what each layer would mean if the model stopped there, which is not the same as what it is doing there.";

#[component]
pub fn Layers(scope: Scope) -> impl IntoView {
    let found = Memo::new(move |_| scope.read(|v| v.lens().cloned()));
    let busy = Memo::new(move |_| scope.read(|v| v.looking()));
    let word = Memo::new(move |_| scope.read(|v| v.moment().map(|m| m.text.clone())));

    let strip = move || {
        let found = found.get()?;
        let deepest = found.steps.len();
        // Deepest first: the answer is at the top, and you read downwards into the model.
        let rows = (found.steps.into_iter().enumerate().rev()).map(|(at, step)| {
            let held = step.wanted.1;
            let words = (step.best.into_iter())
                .map(|(text, chance)| {
                    let strong = chance >= 0.2;
                    view! {
                        <span class="guess" class:strong=strong title=percent(chance)>
                            <b>{text}</b>
                            <i>{percent(chance)}</i>
                        </span>
                    }
                })
                .collect::<Vec<_>>();
            view! {
                <li class="step">
                    <span class="depth">{at + 1}</span>
                    <span class="bar"><b style:width=format!("{:.1}%", held * 100.0)></b></span>
                    <span class="guesses">{words}</span>
                </li>
            }
        });
        Some(view! {
            <p class="found">
                {format!(
                    "The word that followed was {:?}. Each row is one of the {deepest} layers, deepest first, and the bar is the chance that layer gave that word.",
                    found.word,
                )}
            </p>
            <ol id="steps">{rows.collect::<Vec<_>>()}</ol>
            <p class="small soft" id="lenscheck">
                {if found.agrees {
                    format!(
                        "Checked: read through the last layer this gives the same word the model itself gave, {}, and the two chances are {} apart.",
                        percent(found.chance),
                        percent(found.apart),
                    )
                } else {
                    format!(
                        "This does not match the model's own answer, which was {:?}. Something about this model's ending is not read correctly here, so do not trust the rows above.",
                        found.word,
                    )
                }}
            </p>
            <p class="small soft">{CAVEAT}</p>
        })
    };

    view! {
        <section class="ruled" id="layers">
            <h2>"Layer by layer"</h2>
            <p class="small soft">{ABOUT}</p>
            <div class="play">
                <button
                    id="through"
                    disabled=move || !scope.read(|v| v.can_ask()) || word.get().is_none()
                    on:click=move |_| scope.act(|v| v.look_through())
                >
                    {move || if busy.get() { "Reading…" } else { "Look through the layers" }}
                </button>
                <span class="small soft">
                    {move || match word.get() {
                        Some(word) => {
                            format!("reading up to {word:?}, the word shown now, to see what it made of it")
                        }
                        None => "Say something on the Scope page first, then pick a word there.".into(),
                    }}
                </span>
            </div>
            {strip}
        </section>
    }
}
