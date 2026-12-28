//! "Has this model been altered?": how its weights compare with a known release.

use std::sync::Arc;

use leptos::prelude::*;
use synapse_brain::text::percent;
use synapse_protocol::local::{Anatomy, Finding, Origin};

use crate::client::Scope;

/// The result in one or two sentences. It says what was found, never why.
fn headline(origin: &Origin) -> String {
    let (name, shared) = (&origin.against, origin.shared);
    match origin.finding {
        Finding::Exact => format!(
            "This is the same file that is published as {name} today. Nothing was altered since."
        ),
        Finding::Same => format!("Every sampled number is the same as in {name}."),
        Finding::Repackaged => format!(
            "No sign of an alteration. It differs from {name} only as much as storing the same weights in another way does."
        ),
        Finding::FewChanged => format!(
            "Most of it matches {name}, but {} of {shared} blocks of weights are further apart than rounding explains.",
            origin.changed
        ),
        Finding::Changed => format!(
            "The weights were changed from those of {name}, all through the model. That is what further training does. It does not say what for."
        ),
        Finding::OneDirection => {
            let (found, searched) = origin.direction.unwrap_or_default();
            format!(
                "The weights were changed from those of {name} along one and the same direction, in {found} of the {searched} blocks searched. That is how a model\u{2019}s refusals are removed."
            )
        }
        Finding::Unrelated => format!(
            "Its weights are as far from {name} as two unrelated models are. If it was built from {name}, it was retrained so heavily that nothing of the original is left to recognize."
        ),
    }
}

fn details(origin: &Origin) -> Vec<String> {
    let mut lines = Vec::new();
    let compared = !matches!(origin.finding, Finding::Exact | Finding::Unrelated);
    if compared {
        lines.push(format!(
            "{} of {} blocks are the same in every sampled number. {} are further apart than rounding explains.",
            origin.identical, origin.shared, origin.changed
        ));
    }
    if compared && origin.extra + origin.missing > 0 {
        lines.push(format!(
            "{} blocks are only in this model, and {} only in {}. Often these are parts for reading pictures, packed in another way.",
            origin.extra, origin.missing, origin.against
        ));
    }
    // How the search for a shared direction went, found or not. Without this, "no shared
    // direction" reads as silence when it is in fact a measurement.
    if let Some(search) = origin.searched.as_ref().filter(|_| compared) {
        {
            let stood = if search.stands_out.is_finite() {
                format!("{:.1} times", search.stands_out)
            } else {
                "immeasurably far".into()
            };
            lines.push(if search.blocks == 0 {
                format!(
                    "No shared direction could be looked for here. {} blocks are of the kind that removing one would change, and {} of those are identical in both, so there was nothing in them to search.",
                    search.eligible, search.untouched
                )
            } else if origin.direction.is_some() {
                format!(
                    "Of {} blocks searched, {} were changed along the shared direction, which stood out {stood} as far as the next.",
                    search.blocks, search.aligned
                )
            } else {
                format!(
                    "{} blocks were searched for a shared direction and none was found: the strongest stood out {stood} as far as the next, and {} of them followed it. Removing a direction leaves it standing out more than 1.4 times, with most blocks following.",
                    search.blocks, search.aligned
                )
            });
        }
    }
    if compared && !origin.settings.is_empty() {
        lines.push(format!("Also different: {}.", origin.settings.join(", ")));
    }
    if matches!(
        origin.finding,
        Finding::Same | Finding::Repackaged | Finding::FewChanged
    ) {
        lines.push(
            "It read a random sample of each block. Very light training, or a change to a small part, could be missed. A few blocks stand out in untouched models too, where a sample happens to fall badly.".into(),
        );
    }
    lines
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

#[component]
pub fn Altered(scope: Scope, anatomy: Arc<Anatomy>) -> impl IntoView {
    let against = RwSignal::new(None::<String>);
    let name = anatomy.name.clone();
    let result = Memo::new(move |_| scope.read(|v| v.origin().cloned()));
    let comparing = Memo::new(move |_| scope.read(|v| v.comparing()));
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
    view! {
        <section class="ruled" id="altered">
            <h2>"Has this model been altered?"</h2>
            <p class="small soft">
                "This compares its weights with those of a published model. It reads a random sample of every block, about 40 MB, from the library where it was published."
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
                    {anatomy.relatives.iter().map(|name| view! {
                        <option value=name.clone()>{format!("{name}, built the same way")}</option>
                    }).collect_view()}
                </select>
                <button
                    id="compare"
                    disabled=move || !scope.read(|v| v.can_ask())
                    on:click=move |_| scope.act(|v| v.compare(against.get_untracked()))
                >
                    {move || if comparing.get() { "Comparing…" } else { "Compare" }}
                </button>
            </div>
            <div id="origin" role="status">
                {move || match result.get() {
                    None => None,
                    Some(Err(reason)) => Some(view! { <p>{format!("That did not work: {reason}.")}</p> }.into_any()),
                    Some(Ok(origin)) => Some(view! {
                        <p class="found">{headline(&origin)}</p>
                        {layers(&origin)}
                        {details(&origin).into_iter().map(|line| view! { <p class="small soft">{line}</p> }).collect_view()}
                    }.into_any()),
                }}
            </div>
            <h3>"Hidden instructions"</h3>
            {packed}
        </section>
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use synapse_protocol::local::Search;

    fn searching(blocks: u32, aligned: u32, untouched: u32) -> Origin {
        Origin {
            against: "a:1b".into(),
            finding: Finding::Changed,
            shared: 40,
            identical: 20,
            changed: 3,
            direction: (aligned > 0).then_some((aligned, blocks)),
            searched: Some(Search {
                eligible: 12,
                untouched,
                blocks,
                stands_out: 2.4,
                aligned,
            }),
            ..Origin::default()
        }
    }

    #[test]
    fn a_search_that_found_nothing_says_what_it_measured() {
        let lines = details(&searching(10, 0, 2)).join(" ");
        assert!(lines.contains("10 blocks were searched"), "{lines}");
        assert!(lines.contains("2.4 times"), "{lines}");
        assert!(lines.contains("none was found"), "{lines}");
    }

    #[test]
    fn a_search_that_found_a_direction_says_how_many_followed_it() {
        let lines = details(&searching(10, 9, 2)).join(" ");
        assert!(
            lines.contains("Of 10 blocks searched, 9 were changed"),
            "{lines}"
        );
    }

    #[test]
    fn nothing_to_search_is_not_the_same_as_finding_nothing() {
        let lines = details(&searching(0, 0, 12)).join(" ");
        assert!(
            lines.contains("No shared direction could be looked for"),
            "{lines}"
        );
        assert!(lines.contains("12 blocks are of the kind"), "{lines}");
        assert!(!lines.contains("none was found"), "{lines}");
    }

    #[test]
    fn a_finding_is_told_without_a_motive() {
        let tell = |finding| {
            headline(&Origin {
                against: "a:1b".into(),
                finding,
                direction: Some((9, 10)),
                ..Origin::default()
            })
        };
        assert!(tell(Finding::OneDirection).contains("9 of the 10"));
        assert!(tell(Finding::Changed).contains("does not say what for"));
        assert!(tell(Finding::Exact).contains("a:1b"));
        assert!(tell(Finding::Unrelated).contains("retrained so heavily"));
        // There is nothing to add when it is the file itself.
        let exact = Origin {
            finding: Finding::Exact,
            ..Origin::default()
        };
        assert!(details(&exact).is_empty() && layers(&exact).is_none());
    }
}
