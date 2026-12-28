//! What the crawl has gathered so far, read from its sealed records.
//!
//! This panel only reports. It never writes a record, and it never decides one: the numbers
//! below are counted from what the crawl already found and sealed.

use leptos::prelude::*;
use synapse_protocol::local::{Evidence, Method};

use crate::client;

/// A count beside what it counts.
fn row(label: &str, value: String, note: &str) -> impl IntoView + use<> {
    view! {
        <div class="tally">
            <b class="num">{value}</b>
            <span>{label.to_string()}</span>
            <i class="small soft">{note.to_string()}</i>
        </div>
    }
}

/// How the check has fared against each way of altering a model, kept apart because it has
/// not fared the same against all of them. An average over every way would hide exactly that,
/// and this is the cut that predicts anything: grouped by the maker of the base model there
/// is no pattern to see.
fn makers(evidence: &Evidence) -> Option<impl IntoView + use<>> {
    // A way of doing it with one or two pairs says nothing either way.
    let enough: Vec<Method> = (evidence.by_method.iter())
        .filter(|m| m.claimed_altered + m.controls >= 3)
        .cloned()
        .collect();
    (enough.len() > 1).then(|| {
        let rows = enough.into_iter().map(|method| {
            view! {
                <tr>
                    <th scope="row">{method.name}</th>
                    <td class="num">{format!("{} of {}", method.found, method.claimed_altered)}</td>
                    <td class="num">
                        {format!("{} of {}", method.false_alarms, method.controls)}
                    </td>
                </tr>
            }
        });
        view! {
            <table id="makers">
                <caption class="small soft">
                    "How it has fared on each way of removing refusals, by the publisher's own \
                     word for it. It has not fared the same on all of them, so they are not \
                     added together. This, and not who built the model, is what tells them \
                     apart."
                </caption>
                <thead>
                    <tr>
                        <th scope="col">"Altered by"</th>
                        <th scope="col">"A direction found"</th>
                        <th scope="col">"False alarms"</th>
                    </tr>
                </thead>
                <tbody>{rows.collect_view()}</tbody>
            </table>
        }
    })
}

fn told(evidence: &Evidence) -> impl IntoView + use<> {
    let findings = evidence.findings.clone();
    let seal = match evidence.broken {
        // A seal holding is not a signature: it shows the file has not been edited since,
        // not who wrote it. Saying more than that here would overstate what it proves.
        None if evidence.records > 0 => format!(
            "All {} seals hold: no record has been changed or removed since it was written.",
            evidence.sealed
        ),
        None => "No records yet.".into(),
        Some(at) => format!(
            "Record {at} does not match its seal. {} hold before it.",
            evidence.sealed
        ),
    };
    let controls = evidence.controls;
    let alarms = evidence.false_alarms;
    let claimed = evidence.claimed_altered;
    let found = evidence.found_in_claimed;
    view! {
        <div class="tallies">
            {row("comparisons", evidence.records.to_string(),
                 &format!("in {} sealed files", evidence.files))}
            {row("false alarms", format!("{alarms} of {controls}"),
                 "pairs whose publisher changed only the packing")}
            {row("a direction found", format!("{found} of {claimed}"),
                 "pairs whose publisher says refusals were removed")}
        </div>
        <p class="small soft">
            {format!(
                "Findings so far: {}.",
                findings.iter()
                    .map(|(name, n)| format!("{name} {n}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )}
        </p>
        <p class="small soft">
            "The second number is the one that carries weight. A pair packed two ways should \
             never show a removed direction, so every one of those is a plain mistake the \
             check made. The third is not a detection rate: publishers label their uploads \
             wrongly in both directions, and some of those said to be altered are not."
        </p>
        {makers(evidence)}
        <p class="small soft" id="seals">{seal}</p>
    }
}

#[component]
pub fn Gathered() -> impl IntoView {
    let evidence = LocalResource::new(client::evidence);
    view! {
        <section class="ruled" id="gathered">
            <h2>"What the crawl has found"</h2>
            <p class="small soft">
                "Every comparison the crawl has run on this computer, sealed as it was written. \
                 Read only: nothing here is decided by this page."
            </p>
            <div id="evidence" role="status">
                <Suspense fallback=|| view! { <p class="small soft">"Reading the records…"</p> }>
                    {move || Suspend::new(async move {
                        match evidence.await {
                            Ok(evidence) => told(&evidence).into_any(),
                            Err(reason) => view! {
                                <p class="small soft">{format!("No records read: {reason}.")}</p>
                            }.into_any(),
                        }
                    })}
                </Suspense>
            </div>
        </section>
    }
}
