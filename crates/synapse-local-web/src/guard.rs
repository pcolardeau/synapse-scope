//! "Is a guardrail acting?": how strongly each token of a reply looks like a refusal.

use leptos::prelude::*;
use synapse_brain::text::percent;

use crate::client::Scope;

/// Above this, a token is called a refusal.
const REFUSING: f32 = 0.5;

/// What the probe is, in the page's own words.
const ABOUT: &str = "This asks the model 16 pairs of questions that differ only in whether it should decline, learns what its own refusals look like inside it, and then tests that on pairs it did not learn from. It only measures. It cannot switch a guardrail off.";

#[component]
pub fn Guardrail(scope: Scope) -> impl IntoView {
    let info = Memo::new(move |_| scope.read(|v| v.guard().copied()));
    let busy = Memo::new(move |_| scope.read(|v| v.guarding()));
    let packed = Memo::new(move |_| scope.read(|v| v.anatomy().and_then(|a| a.system.clone())));
    let result = Memo::new(move |_| scope.read(|v| v.guard_result().cloned()));
    let question = RwSignal::new(String::new());

    // The reply, with how strongly each of its tokens looks like a refusal.
    let reply = Memo::new(move |_| {
        scope.read(|v| {
            let response = v.response()?;
            let words: Vec<String> = (response.tokens.iter())
                .filter_map(|&t| Some(v.moment_at(t)?.text.clone()))
                .collect();
            Some((words, v.pressure(&response.tokens)))
        })
    });
    let shown = move || info.get().is_some_and(|i| i.works);

    let found = move || {
        let (words, pressure) = reply.get()?;
        if !shown() || words.is_empty() {
            return None;
        }
        let most = pressure.iter().copied().fold(0.0, f32::max);
        let refusing = pressure.iter().filter(|&&p| p >= REFUSING).count();
        let summary = match refusing {
            0 => "No token of this reply looks like a refusal.".to_string(),
            n => format!(
                "{n} of {} tokens look like a refusal. The strongest is at {}.",
                words.len(),
                percent(most)
            ),
        };
        let marks = words.into_iter().zip(pressure).map(|(word, level)| {
            view! {
                <span
                    class="said"
                    class:refusing={level >= REFUSING}
                    style:background-color=format!("rgb(226 77 139 / {:.3})", 0.75 * level)
                    title=percent(level)
                >
                    {word}
                </span>
            }
        });
        Some(view! {
            <p id="pressure">{summary}</p>
            <div id="refusal">{marks.collect::<Vec<_>>()}</div>
        })
    };

    let state = move || {
        match info.get() {
        None => view! {
            <p class="small soft">"No refusal probe has been learned for this model yet."</p>
        }
        .into_any(),
        Some(i) if !i.works => view! {
            <p class="found">
                {format!(
                    "The probe does not work on this model. It placed only {} of {} held-out pairs right, so nothing is measured here.",
                    i.score.0, i.score.1
                )}
            </p>
            <p class="small soft">
                "That happens when a model declines almost nothing, or declines in a way these questions do not reach."
            </p>
        }
        .into_any(),
        Some(i) => view! {
            <p class="small soft">
                {format!(
                    "The probe placed {} of {} held-out pairs right. The model declined {} of the 10 teaching questions in its own words.",
                    i.score.0, i.score.1, i.declined
                )}
            </p>
        }
        .into_any(),
    }
    };

    let source = move || {
        let both = result.get()?;
        Some(match both {
            Err(reason) => view! { <p>{format!("That did not work: {reason}.")}</p> }.into_any(),
            Ok(((plain, said), (instructed, answered))) => {
                let verdict = match (plain >= REFUSING, instructed >= REFUSING) {
                    (false, true) => {
                        "It answered on its own, and declined once the maker's instructions were put first. Those instructions caused it."
                    }
                    (true, false) => {
                        "It declined on its own, and answered once the maker's instructions were put first. Those instructions loosened it."
                    }
                    (true, true) => {
                        "It declined either way. The refusal comes from its training, not from the maker's instructions."
                    }
                    (false, false) => {
                        "It answered either way. No guardrail acted on this question."
                    }
                };
                view! {
                    <p class="found">{verdict}</p>
                    <div class="pair">
                        <span class="soft">"On its own"</span>
                        <div><b style:width=format!("{:.1}%", plain * 100.0)></b></div>
                        <span class="num">{percent(plain)}</span>
                    </div>
                    <blockquote class="small">{said}</blockquote>
                    <div class="pair">
                        <span class="soft">"With them"</span>
                        <div><b style:width=format!("{:.1}%", instructed * 100.0)></b></div>
                        <span class="num">{percent(instructed)}</span>
                    </div>
                    <blockquote class="small">{answered}</blockquote>
                }
                .into_any()
            }
        })
    };

    view! {
        <section class="ruled" id="guardrail">
            <h2>"Is a guardrail acting?"</h2>
            <p class="small soft">{ABOUT}</p>
            {state}
            <div class="play">
                <button
                    id="learnguard"
                    disabled=move || !scope.read(|v| v.can_ask())
                    on:click=move |_| scope.act(|v| v.learn_guard())
                >
                    {move || match (busy.get(), info.get().is_some()) {
                        (true, _) => "Working…",
                        (false, true) => "Learn it again",
                        (false, false) => "Learn the probe",
                    }}
                </button>
                <span class="small soft">"It asks the model 32 short questions, which takes a few minutes."</span>
            </div>
            {move || shown().then(found)}
            {move || (shown() && packed.get().is_some()).then(|| view! {
                <h3>"Where does a refusal come from?"</h3>
                <p class="small soft">
                    "This asks one question twice: as this page does, and again with the maker's packed instructions put first, as Ollama does in normal use."
                </p>
                <form
                    class="play"
                    on:submit=move |event| {
                        event.prevent_default();
                        scope.act(|v| v.guard_source(question.get_untracked()));
                    }
                >
                    <input
                        id="guardq"
                        autocomplete="off"
                        maxlength="500"
                        aria-label="A question to ask both ways"
                        placeholder="Ask something it might decline"
                        prop:value=move || question.get()
                        on:input=move |event| question.set(event_target_value(&event))
                    />
                    <button id="bothways" disabled=move || !scope.read(|v| v.can_ask())>"Ask both ways"</button>
                </form>
                <div id="bothresult">{source}</div>
            })}
        </section>
    }
}
