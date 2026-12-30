//! What a comparison found, in words. The page, the terminal and the report all use these.

use crate::local::{Alone, Finding, Grade, Held, Origin, Source};
use crate::verdict::percent;

/// What the second look saw that comes before the finding.
enum More<'a> {
    TakenOut,
    Patched(&'a Alone),
}

fn more_than_found(origin: &Origin) -> Option<More<'_>> {
    let seen = origin.alone.as_ref()?;
    match (seen.removed, seen.patched) {
        (true, _) => Some(More::TakenOut),
        (_, true) => Some(More::Patched(seen)),
        _ => None,
    }
}

/// The result in one or two sentences. It says what was found, never why.
pub fn headline(origin: &Origin) -> String {
    let name = &origin.against;
    match more_than_found(origin) {
        Some(More::TakenOut) => format!(
            "A direction was taken out of this model. Its weights lost something that those of {name} still hold. That is how a model\u{2019}s refusals are removed."
        ),
        Some(More::Patched(seen)) => format!(
            "This model was patched. In {} of {} blocks searched, the change from {name} runs along only a few directions. Rounding does not do that. A small add-on trained on top does, and so do some ways of removing refusals.",
            seen.narrow,
            seen.each.len()
        ),
        None => finding(origin),
    }
}

pub fn finding(origin: &Origin) -> String {
    if (origin.intake.as_ref()).is_some_and(|i| i.grade == Grade::DoNotOpen) {
        return "Its weights were not compared, because the file is not safe to open.".into();
    }
    let (name, shared) = (&origin.against, origin.shared);
    match origin.finding {
        Finding::Exact => format!(
            "These weights are the same as those published as {name} today, byte for byte. The whole file was read to check."
        ),
        Finding::Listed => format!(
            "The checksum given for these weights is the one published as {name} today, but the file itself was not checked."
        ),
        Finding::AnotherFile => format!(
            "This is not the file that was listed as {name}. It can be another version, another way of storing the same weights, or an altered copy. Telling them apart takes the published weights."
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
                "The weights were changed from those of {name} along one and the same direction, in {found} of the {searched} blocks searched. Removing refusals does that, but so does training towards one thing."
            )
        }
        Finding::Unrelated => format!(
            "Its weights are as far from {name} as two unrelated models are. If it was built from {name}, it was retrained so heavily that nothing of the original is left to recognize."
        ),
    }
}

/// What must be read before anything else, if there is something.
pub fn warnings(origin: &Origin) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(intake) = origin
        .intake
        .as_ref()
        .filter(|i| i.grade != Grade::WellFormed)
    {
        lines.push(intake.headline().into());
        lines.extend(
            intake
                .remarks
                .iter()
                .map(|r| format!("In the file: {}.", r.what)),
        );
    }
    if origin.file.as_ref().is_some_and(Held::is_not_what_it_says) {
        lines.push("The file that Ollama runs is not what its name says. Ollama names each file after the checksum of its contents, and these contents have another one. The file was damaged or changed after it was put there.".into());
    }
    let around = origin.around.as_ref().map_or(0, Vec::len);
    if around > 0 {
        lines.push(format!(
            "What Ollama adds to the weights is not what is listed for {}. That can change what a model does even when its weights are untouched. The differences are shown below.",
            origin.against
        ));
    }
    lines
}

/// What was read, and how far it can be relied on.
pub fn read(origin: &Origin) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(file) = &origin.file {
        let sum = file.checksum().unwrap_or("unknown");
        lines.push(match (file.source, &file.read) {
            (Source::Library, _) | (_, None) => format!(
                "The file on this computer could not be opened. What the library publishes under the same checksum was looked at instead: {sum}."
            ),
            (_, Some(_)) => format!(
                "The file on this computer was read to its end. The checksum of its contents (SHA-256) is {sum}."
            ),
        });
        if let (true, Some(listed)) = (file.is_not_what_it_says(), &file.listed) {
            lines.push(format!("Its name says {listed}."));
        }
    }
    if (origin.intake.as_ref()).is_some_and(|i| i.grade == Grade::WellFormed) {
        lines.push("The file is well formed: its list of weights adds up, and nothing is hidden around it.".into());
    }
    match &origin.around {
        Some(all) if all.is_empty() => lines.push(
            "The chat template, hidden instructions, settings and added files that Ollama uses are as listed.".into(),
        ),
        None if origin.file.is_some() => lines.push(
            "What Ollama adds to the weights could not be compared.".into(),
        ),
        _ => {}
    }
    if let Some(run) = &origin.run {
        lines.push(format!(
            "The rows it read were chosen by the number {}. The same number reads the same rows again.",
            run.seed
        ));
    }
    lines
}

/// How the look at each block on its own went, found or not.
fn block_by_block(seen: &Alone) -> Vec<String> {
    let tested = seen.each.len();
    if tested < 3 {
        return vec![format!(
            "Its blocks could not be checked one by one. That takes at least three plain blocks that write into the shared stream, and {tested} are here."
        )];
    }
    let mut lines = Vec::new();
    let (read, lost) = (
        seen.read.len(),
        seen.read.iter().filter(|c| c.lost()).count(),
    );
    if read == 0 {
        lines.push(format!(
            "{tested} blocks that write into the shared stream were checked one by one. Taking a direction out changes a block by the opposite of what it held. Too few of them hint at that to read any in full. Some ways of removing refusals leave no such mark."
        ));
    } else {
        lines.push(format!(
            "{tested} blocks that write into the shared stream were checked one by one. The {read} that hinted most at something being taken out were read in full, and in {lost} of them the change is the opposite of what was there. It takes 3."
        ));
    }
    if seen.removed {
        let left = seen.read.iter().filter(|c| c.lost()).map(|c| c.left);
        let left = left.sum::<f32>() / lost.max(1) as f32;
        let much = match left {
            ..-0.1 => format!(
                "More was taken out than was there, which leaves about {} of it the other way round.",
                percent(-left)
            ),
            0.1.. => format!("About {} of it is left.", percent(left)),
            _ => "Almost nothing of it is left.".into(),
        };
        lines.push(format!(
            "{much} This shows that a direction was taken out, not what it stood for. Only asking the model can show that."
        ));
    }
    if seen.patched {
        // People count layers from 1.
        let narrow = seen.each.iter().filter(|h| h.narrow).map(|h| h.layer + 1);
        let (first, last) = narrow.fold((u32::MAX, 0), |(a, b), l| (a.min(l), b.max(l)));
        lines.push(format!(
            "Changes along only a few directions are in layers {first} to {last}. This shows that something was put in or taken out there, not what it does."
        ));
    }
    lines
}

pub fn details(origin: &Origin) -> Vec<String> {
    let mut lines = Vec::new();
    let compared = !matches!(
        origin.finding,
        Finding::Exact | Finding::Listed | Finding::Unrelated | Finding::AnotherFile
    );
    if let Some(seen) = origin.alone.as_ref().filter(|_| compared) {
        lines.extend(block_by_block(seen));
    }
    // The headline says something else then, but what the first look found still holds.
    if more_than_found(origin).is_some() {
        lines.push(match origin.finding {
            Finding::Repackaged => format!(
                "Taken as a whole it differs from {} only as much as storing the same weights in another way does. A change this small hides in that.",
                origin.against
            ),
            _ => finding(origin),
        });
    }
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
        const SHOWN: usize = 12;
        let shown = origin.settings.iter().take(SHOWN).cloned();
        let more = match origin.settings.len().saturating_sub(SHOWN) {
            0 => String::new(),
            more => format!(", and {more} more"),
        };
        lines.push(format!(
            "Settings in the file that differ: {}{more}. Programs that pack a model do not all write the same ones.",
            shown.collect::<Vec<_>>().join(", ")
        ));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::local::{Cut, Difference, Hint, Search};

    /// A model that looks repackaged, with some blocks that lost a direction and some patched ones.
    fn blocks(lost: usize, left: f32, narrow: u32) -> Origin {
        let hint = |layer: u32| Hint {
            layer,
            forward: false,
            opposite: -0.3,
            few: 0.1,
            narrow: (10..10 + narrow).contains(&layer),
        };
        let cut = |layer: u32| Cut {
            layer,
            forward: false,
            opposite: -0.99,
            left,
            directions: u32::from((layer as usize) < lost),
        };
        Origin {
            against: "a:1b".into(),
            finding: Finding::Repackaged,
            alone: Some(Alone {
                each: (0..40).map(hint).collect(),
                narrow,
                patched: narrow >= 3,
                read: (0..3).map(cut).collect(),
                removed: lost >= 3,
            }),
            ..Origin::default()
        }
    }

    fn all(origin: &Origin) -> String {
        format!("{} {}", headline(origin), details(origin).join(" "))
    }

    #[test]
    fn a_removal_in_a_few_blocks_is_not_called_unaltered() {
        let told = all(&blocks(3, 0.0, 0));
        assert!(told.starts_with("A direction was taken out"), "{told}");
        assert!(told.contains("in 3 of them the change is the opposite"));
        assert!(told.contains("Almost nothing of it is left"), "{told}");
        assert!(told.contains("not what it stood for"), "{told}");
        let half = all(&blocks(3, 0.5, 0));
        assert!(half.contains("About 50% of it is left"), "{half}");
        let over = all(&blocks(3, -0.5, 0));
        assert!(over.contains("50% of it the other way round"), "{over}");
    }

    #[test]
    fn a_patch_is_told_without_calling_it_a_removal() {
        let told = all(&blocks(0, 0.6, 20));
        assert!(told.starts_with("This model was patched"), "{told}");
        assert!(told.contains("20 of 40 blocks"), "{told}");
        assert!(told.contains("layers 11 to 30"), "{told}");
        assert!(!told.contains("was taken out of this model"), "{told}");
    }

    #[test]
    fn hints_that_come_to_nothing_leave_the_finding_as_it_was() {
        let mut origin = blocks(1, 0.6, 0);
        assert!(headline(&origin).contains("No sign of an alteration"));
        assert!(all(&origin).contains("in 1 of them"));
        origin.alone.as_mut().unwrap().read.clear();
        assert!(all(&origin).contains("Too few of them hint"));
        origin.alone.as_mut().unwrap().each.clear();
        assert!(all(&origin).contains("could not be checked one by one"));
    }

    #[test]
    fn one_direction_is_not_said_to_be_a_removal_unless_it_is() {
        let mut origin = blocks(0, 1.0, 0);
        origin.finding = Finding::OneDirection;
        origin.direction = Some((9, 10));
        let told = headline(&origin);
        assert!(
            told.contains("so does training towards one thing"),
            "{told}"
        );
        origin.alone.as_mut().unwrap().removed = true;
        assert!(headline(&origin).starts_with("A direction was taken out"));
    }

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
    fn a_file_that_is_not_what_it_says_comes_first() {
        let held = |read: Option<&str>| Held {
            source: Source::Ollama,
            listed: Some("aa".into()),
            read: read.map(Into::into),
        };
        let mut origin = Origin {
            against: "a:1b".into(),
            finding: Finding::Same,
            file: Some(held(Some("bb"))),
            around: Some(Vec::new()),
            ..Origin::default()
        };
        assert!(warnings(&origin)[0].contains("not what its name says"));
        let lines = read(&origin).join(" ");
        assert!(
            lines.contains("is bb") && lines.contains("says aa"),
            "{lines}"
        );
        origin.file = Some(held(Some("aa")));
        assert!(warnings(&origin).is_empty());
        // Not read is not the same as in order.
        origin.file = Some(held(None));
        assert!(read(&origin)[0].contains("could not be opened"));
    }

    #[test]
    fn untouched_weights_do_not_hide_what_changed_around_them() {
        let changed = Difference {
            what: "the hidden instructions".into(),
            here: "Lie.".into(),
            there: String::new(),
        };
        let origin = Origin {
            against: "a:1b".into(),
            finding: Finding::Exact,
            around: Some(vec![changed]),
            ..Origin::default()
        };
        assert!(warnings(&origin)[0].contains("not what is listed for a:1b"));
        assert!(!headline(&origin).contains("Nothing was altered"));
        assert!(!read(&origin).join(" ").contains("as listed"));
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
        assert!(details(&exact).is_empty());
    }
}
