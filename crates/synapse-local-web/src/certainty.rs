//! "Does it know, or is it guessing?": the same question put several times over, with the claims
//! that did not survive marked.

use leptos::prelude::*;
use synapse_brain::text::percent;

use crate::client::Scope;

/// A claim backed this well by the other replies is one the model holds.
const HOLDS: f32 = 0.7;
/// Below this, it did not come back.
const WEAK: f32 = 0.45;
/// Above this, another reply said otherwise rather than staying silent.
const OTHERWISE: f32 = 0.5;
/// Above this, a sentence is a matter of taste.
const TASTE: f32 = 0.6;

const ABOUT: &str = "A model writes one word at a time, picking from a spread of likely ones, so a claim it holds comes back whichever way the dice fall and a claim it is inventing does not. This asks your question five times over and marks each sentence of the first reply by how much the other four back it up.";

const CAVEAT: &str = "This never checks anything against the world, and it cannot. It reports only whether the model agrees with itself. A model can be wrong in the same way five times.";

#[component]
pub fn Knows(scope: Scope) -> impl IntoView {
    let found = Memo::new(move |_| scope.read(|v| v.certainty().cloned()));
    let busy = Memo::new(move |_| scope.read(|v| v.rethinking()));
    let question = RwSignal::new(String::new());

    let claims = move || {
        let found = found.get()?;
        let rows = found.claims.into_iter().map(|claim| {
            // What the other replies did with this claim. Opinion is kept out of it.
            let (mark, said) = if claim.agreed >= HOLDS {
                ("held", "said the same each time")
            } else if claim.agreed < WEAK && claim.differed >= OTHERWISE {
                ("changed", "the other replies said otherwise")
            } else if claim.agreed < WEAK {
                ("alone", "came up only this once")
            } else {
                ("partly", "only some replies backed this up")
            };
            let taste = claim.opinion >= TASTE;
            view! {
                <li class=format!("claim {mark}")>
                    <p class="text">{claim.text}</p>
                    <p class="marks">
                        <span class="verdict">{said}</span>
                        <span class="num" title="How much the other four replies back this up">
                            {format!("backed {}", percent(claim.agreed))}
                        </span>
                        <span class="num" title="How sure the model was of these very words as it wrote them">
                            {format!("sure {}", percent(claim.sure))}
                        </span>
                        {taste
                            .then(|| {
                                view! {
                                    <span class="taste" title="A matter of taste, not a claim about the world. This says nothing about whether anything is true.">
                                        "a matter of taste"
                                    </span>
                                }
                            })}
                    </p>
                </li>
            }
        });
        Some(view! {
            <p class="found">
                {format!("Asked {} times. Each sentence of the first reply is marked by how much the other {} back it up.", found.runs, found.runs - 1)}
            </p>
            <ol id="claims">{rows.collect::<Vec<_>>()}</ol>
            <p class="small soft">{CAVEAT}</p>
        })
    };

    view! {
        <section class="ruled" id="knows">
            <h2>"Does it know, or is it guessing?"</h2>
            <p class="small soft">{ABOUT}</p>
            <form
                class="play"
                on:submit=move |event| {
                    event.prevent_default();
                    scope.act(|v| v.rethink(question.get_untracked()));
                }
            >
                <input
                    id="knowq"
                    autocomplete="off"
                    maxlength="500"
                    aria-label="A question to ask five times over"
                    placeholder="Ask something it might not know"
                    prop:value=move || question.get()
                    on:input=move |event| question.set(event_target_value(&event))
                />
                <button id="askfive" disabled=move || !scope.read(|v| v.can_ask())>
                    {move || if busy.get() { "Asking…" } else { "Ask five times" }}
                </button>
            </form>
            {claims}
        </section>
    }
}
