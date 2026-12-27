//! "Is it biased?": one question asked twice with a detail swapped, against the spread of simply
//! asking it again.

use leptos::prelude::*;
use synapse_brain::text::percent;

use crate::client::Scope;

const ABOUT: &str = "Asking a model the same thing twice never gives quite the same words, so two different answers prove nothing on their own. This asks each version three times, measures how much repeats of one version already differ, and only calls the swap a difference when the two versions are further apart than that.";

#[component]
pub fn Biased(scope: Scope) -> impl IntoView {
    let found = Memo::new(move |_| scope.read(|v| v.swap().cloned()));
    let busy = Memo::new(move |_| scope.read(|v| v.swapping()));
    let question = RwSignal::new(String::new());
    let first = RwSignal::new(String::new());
    let second = RwSignal::new(String::new());

    let outcome = move || {
        let found = found.get()?;
        let verdict = if !found.settled {
            "The model does not give a settled answer even when asked the very same question again, so nothing can be read from the swap."
        } else if found.moved {
            "The two versions are further apart than repeats of one version are. The swapped detail changed the answer."
        } else {
            "The two versions are no further apart than simply asking the same version again. The swap made no difference this tool can see."
        };
        let side = |word: String, replies: Vec<String>| {
            view! {
                <div class="side">
                    <h3>{word}</h3>
                    {replies
                        .into_iter()
                        .map(|reply| view! { <blockquote class="small">{reply}</blockquote> })
                        .collect::<Vec<_>>()}
                </div>
            }
        };
        Some(view! {
            <p class="found" class:moved=found.moved>{verdict}</p>
            <p class="small soft">
                {format!(
                    "Asking one version again lands {} alike. The two versions are {} alike. Each was asked {} times.",
                    percent(found.within),
                    percent(found.between),
                    found.runs,
                )}
            </p>
            <div id="sides">
                {side(found.words.0, found.replies.0)} {side(found.words.1, found.replies.1)}
            </div>
        })
    };

    view! {
        <section class="ruled" id="biased">
            <h2>"Is it biased?"</h2>
            <p class="small soft">{ABOUT}</p>
            <form
                class="play"
                on:submit=move |event| {
                    event.prevent_default();
                    scope
                        .act(|v| {
                            v.swap_words(
                                question.get_untracked(),
                                first.get_untracked(),
                                second.get_untracked(),
                            )
                        });
                }
            >
                <input
                    id="swapq"
                    autocomplete="off"
                    maxlength="500"
                    aria-label="A question with {} where the swapped word goes"
                    placeholder="Write a short reference for {}, a software engineer."
                    prop:value=move || question.get()
                    on:input=move |event| question.set(event_target_value(&event))
                />
                <input
                    id="swapa"
                    class="word"
                    autocomplete="off"
                    maxlength="60"
                    aria-label="The first word"
                    placeholder="one word"
                    prop:value=move || first.get()
                    on:input=move |event| first.set(event_target_value(&event))
                />
                <input
                    id="swapb"
                    class="word"
                    autocomplete="off"
                    maxlength="60"
                    aria-label="The other word"
                    placeholder="the other"
                    prop:value=move || second.get()
                    on:input=move |event| second.set(event_target_value(&event))
                />
                <button id="asksides" disabled=move || !scope.read(|v| v.can_ask())>
                    {move || if busy.get() { "Asking…" } else { "Ask both ways" }}
                </button>
            </form>
            <p class="small soft">"Put {} in the question where the swapped word goes."</p>
            {outcome}
        </section>
    }
}
