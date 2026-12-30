//! "All models": every installed model beside what is published under its own name.

use leptos::prelude::*;
use synapse_protocol::local::{Checked, Outcome};

use crate::client::Scope;

fn summary(models: &[Checked], gone: usize) -> String {
    let of = |outcome| models.iter().filter(|one| one.outcome() == outcome).count();
    let (alarm, unsettled) = (of(Outcome::Alarm), of(Outcome::Unsettled));
    let mut told = match (alarm, unsettled) {
        (0, 0) => format!("All {} match what is published.", models.len()),
        (0, n) => format!(
            "Nothing is altered, but {n} of {} could not be settled.",
            models.len()
        ),
        (n, _) => format!("{n} of {} need a look.", models.len()),
    };
    if gone > 0 {
        told = format!("{told} {gone} went away since the last time.");
    }
    told
}

fn row(one: &Checked) -> impl IntoView + use<> {
    let file = one.file.map_or("not checked".into(), |g| g.to_string());
    let since = match &one.since {
        None => "first time".into(),
        Some(all) if all.is_empty() => "same".into(),
        Some(_) => String::from("changed"),
    };
    let changed = one
        .since
        .iter()
        .flatten()
        .map(|what| format!("Changed: {what}."));
    let trouble = one
        .trouble
        .iter()
        .map(|why| format!("It could not be checked: {why}."));
    let lines: Vec<String> = changed
        .chain(trouble)
        .chain(one.notes.iter().cloned())
        .collect();
    view! {
        <li class:alarm={one.outcome() == Outcome::Alarm}>
            <p class="found">{one.model.clone()}</p>
            <dl>
                <div><dt>"File"</dt><dd>{file}</dd></div>
                <div><dt>"Weights"</dt><dd>{one.weights.to_string()}</dd></div>
                <div><dt>"What Ollama adds"</dt><dd>{one.around.to_string()}</dd></div>
                <div><dt>"Since last time"</dt><dd>{since}</dd></div>
            </dl>
            {lines.into_iter().map(|line| view! { <p class="small soft">{line}</p> }).collect_view()}
        </li>
    }
}

#[component]
pub fn Fleet(scope: Scope) -> impl IntoView {
    let scan = Memo::new(move |_| scope.read(|v| v.scan().clone()));
    let scanning = Memo::new(move |_| scope.read(|v| v.scanning()));
    view! {
        <section class="ruled" id="fleet">
            <h2>"Are all my models as published?"</h2>
            <p class="small soft">
                "This reads the file of every model that Ollama has to its end, checks that it is well formed, and compares it with what is published under the same name today. If a file is another one, it compares a sample of the weights. Large models take a few minutes each. It remembers what it found, and tells you next time what changed."
            </p>
            <p class="small soft">
                "Matching means that your copy is the published one. A model that was altered by the people who published it matches too. The page Altered compares it with the original."
            </p>
            <div class="play">
                <button
                    id="checkall"
                    disabled=move || scope.read(|v| v.busy())
                    on:click=move |_| scope.act(|v| v.check_all())
                >
                    {move || match (scanning.get(), scan.with(|s| (s.models.len(), s.count))) {
                        (false, _) => "Check every model".into(),
                        (true, (_, 0)) => "Checking…".to_string(),
                        (true, (done, count)) => format!("Checked {done} of {count}…"),
                    }}
                </button>
            </div>
            <div id="scan" role="status">
                {move || scan.with(|s| {
                    let trouble = s.trouble.as_ref().map(|why| view! { <p>{format!("It stopped early: {why}.")}</p> });
                    let told = s.whole.then(|| view! { <p class="found" id="scansum">{summary(&s.models, s.gone.len())}</p> });
                    let gone = s.gone.iter().map(|name| view! { <p class="small">{format!("Not there any more: {name}")}</p> });
                    view! {
                        {trouble}
                        {told}
                        <ul>{s.models.iter().map(row).collect_view()}</ul>
                        {gone.collect_view()}
                    }
                })}
            </div>
        </section>
    }
}
