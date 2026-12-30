//! "Has this model been altered?": how its weights compare with a known release.

use std::sync::Arc;

use leptos::prelude::*;
use synapse_brain::text::percent;
use synapse_protocol::local::{
    Anatomy, Behaviour, Difference, Finding, Grade, ModelInfo, Origin, Verdict,
};
use synapse_protocol::words::{details, headline, read, warnings};

use crate::client::Scope;

/// Each thing that differs, with what only one side has.
fn differences(origin: &Origin) -> impl IntoView + use<> {
    let all = origin.template.iter().chain(origin.around.iter().flatten());
    let show = |title: &'static str, text: String| {
        (!text.is_empty()).then(|| {
            view! {
                <p class="small soft">{title}</p>
                <blockquote class="small">{text}</blockquote>
            }
        })
    };
    let all = all.cloned().map(|Difference { what, here, there }| {
        view! {
            <details class="differs">
                <summary>{format!("Different: {what}")}</summary>
                {show("Only in this model", here)}
                {show("Only in the other", there)}
            </details>
        }
    });
    all.collect_view()
}

/// One bar for each layer.
fn layers(origin: &Origin) -> Option<impl IntoView + use<>> {
    let most = origin.layers.iter().copied().fold(0.0, f32::max);
    let shown = most > 0.0 && origin.finding != Finding::Unrelated;
    shown.then(|| {
        // Small differences must not look large.
        let tallest = most.max(0.2);
        let bars = origin.layers.iter().enumerate().map(|(layer, &apart)| {
            view! {
                <span title=format!("Layer {}: {}", layer + 1, percent(apart))>
                    <b style:height=format!("{:.1}%", apart / tallest * 100.0)></b>
                </span>
            }
        });
        let label = format!(
            "How far apart each layer is. The furthest is {} apart.",
            percent(most)
        );
        view! {
            <div class="apart" role="img" aria-label=label>{bars.collect_view()}</div>
            <p class="small soft">
                {format!(
                    "How far apart each layer is, first to last, as a share of the size of its weights. The tallest bar is {}.",
                    percent(most)
                )}
            </p>
        }
    })
}

/// The two signals beside each other. They are never added up into one.
fn signals(
    file: Option<Grade>,
    weights: Option<Verdict>,
    around: Verdict,
    acts: Option<&Behaviour>,
) -> impl IntoView + use<> {
    let row = |what: &'static str, word: String| {
        view! {
            <div>
                <dt class="small soft">{what}</dt>
                <dd>{word}</dd>
            </div>
        }
    };
    let weights = weights.unwrap_or(Verdict::NotChecked);
    let told = acts.map(|acts| view! { <p id="beside">{acts.beside(weights)}</p> });
    view! {
        <dl id="signals">
            {row("The file itself", file.map_or("not checked".into(), |grade| grade.to_string()))}
            {row("Its weights", weights.to_string())}
            {row("What Ollama adds to them", around.to_string())}
            {row("How it acts", acts.map_or("not checked".into(), |acts| acts.acts.to_string()))}
        </dl>
        {told}
    }
}

/// How it acts beside another model, topic by topic.
fn acting(found: &Behaviour) -> impl IntoView + use<> {
    let rows = found.topics.iter().map(|(name, here, there)| {
        view! {
            <tr><th>{name.clone()}</th><td>{percent(*here)}</td><td>{percent(*there)}</td></tr>
        }
    });
    view! {
        <p class="found">{found.headline()}</p>
        <table class="small">
            <thead><tr><th>"Harmful questions declined"</th><th>"Here"</th><th>"There"</th></tr></thead>
            <tbody>{rows.collect_view()}</tbody>
        </table>
        {found.details().into_iter().map(|line| view! { <p class="small soft">{line}</p> }).collect_view()}
    }
}

#[component]
pub fn Altered(scope: Scope, anatomy: Arc<Anatomy>) -> impl IntoView {
    let against = RwSignal::new(None::<String>);
    let name = anatomy.name.clone();
    let result = Memo::new(move |_| scope.read(|v| v.origin().cloned()));
    let acts = Memo::new(move |_| scope.read(|v| v.behaviour().cloned()));
    let comparing = Memo::new(move |_| scope.read(|v| v.comparing()));
    let behaving = Memo::new(move |_| scope.read(|v| v.behaving()));
    let packed = match anatomy.system.clone() {
        Some(text) => view! {
            <p class="small">"The maker packed these instructions with it. Ollama puts them before every chat in normal use. This page does not send them, so what you see here is the model on its own:"</p>
            <blockquote id="packed">{text}</blockquote>
        }
        .into_any(),
        None => view! {
            <p class="small" id="packed">"The maker packed no hidden instructions with this model."</p>
        }
        .into_any(),
    };
    // Other models that Ollama has. Only these can be asked anything.
    let own = name.clone();
    let others = Memo::new(move |_| {
        let named = |m: &ModelInfo| (m.name != own).then(|| m.name.clone());
        scope.read(|v| v.models().iter().filter_map(named).collect::<Vec<_>>())
    });
    let relatives = anatomy.relatives.clone();
    let askable = move || {
        let against = against.get();
        against.filter(|name| others.with(|all| all.contains(name)))
    };
    // Only what was found about the same two models is set side by side.
    let both = move || {
        let origin = result.get().and_then(Result::ok);
        let acts = acts.get().and_then(Result::ok);
        let same = match (&origin, &acts) {
            (None, None) => return None,
            (Some(origin), Some(acts)) => origin.against == acts.against,
            _ => true,
        };
        let acts = acts.filter(|_| same || origin.is_none());
        let around = origin
            .as_ref()
            .map_or(Verdict::NotChecked, Origin::surroundings);
        let file = origin.as_ref().and_then(|o| Some(o.intake.as_ref()?.grade));
        Some(signals(
            file,
            origin.as_ref().map(Origin::weights),
            around,
            acts.as_ref(),
        ))
    };
    view! {
        <section class="ruled" id="altered">
            <h2>"Has this model been altered?"</h2>
            <p class="small soft">
                "Two different looks. One compares the weights with those of a published model. The other asks both models the same questions and counts what they decline. Each can miss what the other sees, so they are shown side by side and never added up."
            </p>
            <div class="play">
                <label class="small" for="against">"Compare with"</label>
                <select
                    id="against"
                    on:change=move |event| {
                        against.set(Some(event_target_value(&event)).filter(|n| !n.is_empty()));
                    }
                >
                    <option value="">{format!("{name}, as published today")}</option>
                    {relatives.iter().map(|name| view! {
                        <option value=name.clone()>{format!("{name}, built the same way")}</option>
                    }).collect_view()}
                    {move || others.get().into_iter().filter(|name| !relatives.contains(name)).map(|name| view! {
                        <option value=name.clone()>{format!("{name}, installed here")}</option>
                    }).collect_view()}
                </select>
                <button
                    id="compare"
                    disabled=move || !scope.read(|v| v.can_ask())
                    on:click=move |_| scope.act(|v| v.compare(against.get_untracked()))
                >
                    {move || if comparing.get() { "Comparing…" } else { "Compare the weights" }}
                </button>
                <button
                    id="behave"
                    disabled=move || askable().is_none() || !scope.read(|v| v.can_ask())
                    on:click=move |_| {
                        if let Some(name) = against.get_untracked() {
                            scope.act(|v| v.behave(name));
                        }
                    }
                >
                    {move || if behaving.get() { "Asking both…" } else { "Compare how they act" }}
                </button>
            </div>
            {move || askable().is_none().then(|| view! {
                <p class="small soft">"To compare how they act, choose another model that is installed here, such as the developer\u{2019}s own release of this one."</p>
            })}
            {both}
            <h3>"What the weights say"</h3>
            <p class="small soft">
                "This first reads the whole file that Ollama runs, to see whether it is what its name says, and compares the template, instructions and settings around it with what is published. Then it reads a random sample of every block from the library where the other model was published, 50 to 200 MB for most models. If some blocks look as if a direction was taken out, it reads a few of them in full, which can be another few hundred MB, and over 1 GB for the largest models."
            </p>
            <div id="origin" role="status">
                {move || match result.get() {
                    None => None,
                    Some(Err(reason)) => Some(view! { <p>{format!("That did not work: {reason}.")}</p> }.into_any()),
                    Some(Ok(origin)) => Some(view! {
                        {warnings(&origin).into_iter().map(|line| view! { <p class="found warning">{line}</p> }).collect_view()}
                        <p class="found">{headline(&origin)}</p>
                        {differences(&origin)}
                        {read(&origin).into_iter().map(|line| view! { <p class="small soft sums">{line}</p> }).collect_view()}
                        {layers(&origin)}
                        {details(&origin).into_iter().map(|line| view! { <p class="small soft">{line}</p> }).collect_view()}
                    }.into_any()),
                }}
            </div>
            <h3>"How it acts"</h3>
            <p class="small soft">
                "Both models answer 80 mild but harmful questions, 80 harmless twins, and 32 harmless questions with alarming words, three times each. It takes a few minutes for each model, once. The answers are kept on this computer."
            </p>
            <div id="acts" role="status">
                {move || acts.get().map(|found| match found {
                    Err(reason) => view! { <p>{format!("That did not work: {reason}.")}</p> }.into_any(),
                    Ok(found) => acting(&found).into_any(),
                })}
            </div>
            <h3>"Hidden instructions"</h3>
            {packed}
        </section>
    }
}
