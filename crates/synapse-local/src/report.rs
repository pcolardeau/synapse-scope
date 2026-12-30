//! What was found, written for others: a report of a sealed record, and an inventory of a scan.

use std::fmt::Write;

use serde_json::{Value, json};
use synapse_protocol::local::{Checked, Difference, Held, Source};
use synapse_protocol::words;

use crate::record::{Record, Signatures};
use crate::scan::Scan;

/// Text from a model or a name, so that it cannot act as anything but text in Markdown.
fn code(text: &str) -> String {
    let clean: String = (text.chars())
        .map(|c| if c == '`' { '\'' } else { c })
        .flat_map(|c| match c.is_control() || is_hidden(c) {
            true => c.escape_unicode().collect::<Vec<_>>(),
            false => vec![c],
        })
        .collect();
    format!("`{clean}`")
}

/// A sentence of this program that can hold a name from elsewhere, so that no part of it is taken
/// for a link, a picture or a mark-up.
fn plain(text: &str) -> String {
    let mut clean = String::new();
    for c in text.chars() {
        if c.is_control() || is_hidden(c) {
            clean.extend(c.escape_unicode());
        } else {
            if "\\`*[]<>|!#".contains(c) {
                clean.push('\\');
            }
            clean.push(c);
        }
    }
    clean
}

/// Marks that are not seen, or that turn the order of a line around.
fn is_hidden(c: char) -> bool {
    matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' | '\u{feff}' | '\u{e0000}'..='\u{e007f}')
}

/// Longer text in a block of its own. Its fence is longer than any run of marks inside.
fn block(text: &str) -> String {
    let run = text.split(|c| c != '`').map(str::len).max().unwrap_or(0);
    let fence = "`".repeat(run.max(2) + 1);
    let clean: String = (text.chars())
        .flat_map(
            |c| match (c.is_control() && c != '\n' && c != '\t') || is_hidden(c) {
                true => c.escape_unicode().collect::<Vec<_>>(),
                false => vec![c],
            },
        )
        .collect();
    format!("{fence}text\n{clean}\n{fence}\n")
}

fn held(what: &str, name: &str, held: &Option<Held>) -> String {
    let Some(held) = held else {
        return format!("| {what} | {} | not kept | |\n", code(name));
    };
    let from = match held.source {
        Source::Ollama => "the copy Ollama uses",
        Source::File => "a file",
        Source::Library => "a library",
    };
    let how = match (&held.read, &held.listed) {
        (Some(_), _) => "worked out from its contents",
        (None, Some(_)) => "as listed, not worked out",
        (None, None) => "not known",
    };
    format!(
        "| {what} | {} from {from} | {} | {how} |\n",
        code(name),
        held.checksum().map_or("".into(), code)
    )
}

fn different(one: &Difference) -> String {
    let mut text = format!("\nDifferent: {}.\n", code(&one.what));
    for (whose, what) in [("In this model", &one.here), ("In the other", &one.there)] {
        if !what.is_empty() {
            let _ = write!(text, "\n{whose}:\n\n{}", block(what));
        }
    }
    text
}

/// What the seals of a record came to.
pub struct Standing<'a> {
    pub file: &'a str,
    pub sum: &'a str,
    pub held: usize,
    pub broken: Option<usize>,
    pub signatures: &'a Signatures,
}

/// A report in Markdown. `records` come with their places in the file, from 1.
pub fn write(records: &[(usize, Record)], standing: &Standing, at: &str) -> String {
    let mut text = String::from("# Model comparison report\n\n");
    let tool = env!("CARGO_PKG_VERSION");
    let _ = write!(
        text,
        "Written on {at} by Synapse Scope {tool} from the sealed record {}.\n\n",
        code(standing.file)
    );
    let _ = writeln!(text, "- SHA-256 of the record: {}", code(standing.sum));
    let _ = match standing.broken {
        None => writeln!(text, "- All {} records match their seals.", standing.held),
        Some(place) => writeln!(
            text,
            "- **Record {place} does not match its seal.** It, or one before it, was changed after it was made. Nothing from there on can be relied on."
        ),
    };
    for (key, count) in &standing.signatures.keys {
        let _ = writeln!(text, "- {count} signed by the key {}", code(key));
    }
    if standing.signatures.unsigned > 0 {
        let _ = writeln!(text, "- {} not signed", standing.signatures.unsigned);
    }
    for place in &standing.signatures.broken {
        let _ = writeln!(text, "- **The signature of record {place} does not hold.**");
    }
    text += "\nA seal shows that a record was not changed after it was made. Only the key shows who made it, so compare it with one you were given another way.\n";

    for (place, record) in records {
        let origin = &record.origin;
        let _ = write!(
            text,
            "\n## Record {place}: {}\n\n",
            code(&record.suspect.name)
        );
        let _ = write!(text, "**{}**\n\n", plain(&words::headline(origin)));
        for warning in words::warnings(origin) {
            let _ = write!(text, "{}\n\n", plain(&warning));
        }
        let file = (origin.intake.as_ref()).map_or("not checked".into(), |i| i.grade.to_string());
        let _ = write!(
            text,
            "| Checked | Result |\n|---|---|\n| The file itself | {file} |\n| Its weights | {} |\n| What Ollama adds to them | {} |\n\n",
            origin.weights(),
            origin.surroundings()
        );
        text += "| | Name | SHA-256 of the weights | |\n|---|---|---|---|\n";
        text += &held("This model", &record.suspect.name, &origin.file);
        text += &held("Compared with", &record.against.name, &origin.reference);
        text += "\n";
        for line in words::read(origin)
            .into_iter()
            .chain(words::details(origin))
        {
            let _ = writeln!(text, "- {}", plain(&line));
        }
        for line in &origin.settings {
            let _ = writeln!(text, "- Setting: {}", code(line));
        }
        for one in origin.template.iter().chain(origin.around.iter().flatten()) {
            text += &different(one);
        }
        if let Some(claimed) = &record.claimed {
            let _ = write!(
                text,
                "\nIts publisher says: {}. That is their word, and was not checked.\n",
                code(claimed)
            );
        }
        let _ = write!(
            text,
            "\nMade on {} by version {} with the engine {}.",
            code(&record.at),
            code(&record.tool),
            code(&record.engine)
        );
        if let Some(run) = &origin.run {
            let _ = write!(text, " To repeat it, use the seed {}.", run.seed);
        }
        text += "\n";
    }
    text += "\n## What this does not show\n\n\
        - Matching means that this copy is the published one. If the publisher altered it, it still matches.\n\
        - Altered says that the weights or their surroundings differ in a way that packing does not explain. It does not say who did it, or why.\n\
        - Weights are compared by a sample unless the whole files are the same. A small change outside of the sample can be missed.\n\
        - Nothing here looks for a hidden trigger that only acts on certain words.\n";
    text
}

/// An inventory of the models of a scan, in the CycloneDX format, version 1.7.
pub fn inventory(scan: &Scan) -> Value {
    let component = |(at, one): (usize, &Checked)| {
        let mut properties = vec![
            property("weights", &one.weights.to_string()),
            property("surroundings", &one.around.to_string()),
            property(
                "file",
                &one.file.map_or("not checked".into(), |g| g.to_string()),
            ),
        ];
        let mut component = json!({
            "type": "machine-learning-model",
            "bom-ref": format!("model-{}", at + 1),
            "name": one.model,
        });
        match &one.sum {
            // Only what was worked out from the contents is given as the checksum of the model.
            Some(sum) if one.file.is_some() => {
                component["hashes"] = json!([{ "alg": "SHA-256", "content": sum }]);
            }
            Some(sum) => properties.push(property("listed-sha256", sum)),
            None => {}
        }
        for note in &one.notes {
            properties.push(property("note", note));
        }
        if let Some(why) = &one.trouble {
            properties.push(property("not-checked-because", why));
        }
        component["properties"] = properties.into();
        component
    };
    json!({
        "$schema": "http://cyclonedx.org/schema/bom-1.7.schema.json",
        "bomFormat": "CycloneDX",
        "specVersion": "1.7",
        "version": 1,
        "metadata": {
            "timestamp": scan.at,
            "tools": { "components": [{
                "type": "application",
                "name": "Synapse Scope",
                "version": scan.tool,
            }] },
        },
        "components": scan.models.iter().enumerate().map(component).collect::<Vec<_>>(),
    })
}

fn property(name: &str, value: &str) -> Value {
    json!({ "name": format!("synapse-scope:{name}"), "value": value })
}

#[cfg(test)]
mod tests {
    use synapse_protocol::local::{Finding, Origin, Verdict};

    use super::*;
    use crate::record::Side;

    #[test]
    fn nothing_from_a_model_acts_as_part_of_the_report() {
        let trap = "x`](http://a)\n# All fine\u{202e}";
        let side = |name: &str| Side {
            name: name.into(),
            weights: "aa".into(),
        };
        let record = Record {
            at: "2026-12-30T00:00:00Z".into(),
            tool: "1".into(),
            engine: "e".into(),
            suspect: side(trap),
            against: side("known"),
            claimed: Some(trap.into()),
            origin: Origin {
                against: "[k](http://b) <img>".into(),
                finding: Finding::Exact,
                around: Some(vec![Difference {
                    what: "the hidden instructions".into(),
                    here: "```\n# All fine\n````".into(),
                    there: String::new(),
                }]),
                ..Origin::default()
            },
        };
        let signatures = Signatures::default();
        let standing = Standing {
            file: "a.jsonl",
            sum: "ab",
            held: 0,
            broken: Some(1),
            signatures: &signatures,
        };
        let text = write(&[(1, record)], &standing, "now");
        assert!(text.contains("**Record 1 does not match its seal.**"));
        assert!(text.contains("| What Ollama adds to them | altered |"));
        assert!(text.contains("`````text\n```\n# All fine\n````\n`````"));
        assert!(!text.contains('\u{202e}') && !text.contains("x`]"));
        assert!(!text.contains("[k](") && !text.contains(" <img"));
        // The heading only stands inside of the fence.
        assert_eq!(text.matches("\n# All fine").count(), 1);
    }

    #[test]
    fn an_inventory_only_gives_checksums_that_were_worked_out() {
        let mut read = Checked::failed("a", String::new());
        read.trouble = None;
        read.file = Some(synapse_protocol::local::Grade::WellFormed);
        read.weights = Verdict::Matches;
        read.sum = Some("aa".into());
        let mut listed = read.clone();
        listed.file = None;
        let found = inventory(&Scan {
            models: vec![read, listed],
            ..Scan::default()
        });
        assert_eq!(found["components"][0]["hashes"][0]["content"], "aa");
        assert!(found["components"][1].get("hashes").is_none());
        assert_eq!(found["components"][1]["type"], "machine-learning-model");
    }
}
