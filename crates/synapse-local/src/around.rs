//! What stands around a model's weights: its template, instructions, settings and added parts.
//!
//! These decide what a model does as much as its weights do, and changing them leaves the weights
//! as they were. So they are compared on their own, with what the library lists.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use synapse_protocol::local::Difference;

/// At most this much of a difference is shown.
const LONGEST: usize = 4000;

/// Where Ollama takes the layout of a chat from.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub enum Layout {
    /// From this template.
    Template(String),
    /// From the file of weights, where the first look compares it.
    Weights,
    /// From code in Ollama, by name.
    Built,
    /// It has none, or does not say.
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Packed {
    pub layout: Layout,
    /// Names of the code in Ollama that lays out a chat and reads the reply.
    pub renderer: String,
    pub parser: String,
    pub system: String,
    pub settings: BTreeSet<(String, String)>,
    /// Turns put before every chat.
    pub messages: Vec<String>,
    /// Checksums of further files, by what they are for.
    pub parts: BTreeMap<String, BTreeSet<String>>,
}

/// One value as text, the same whether it was written as 1, 1.0 or in quotes.
fn plain(value: &Value) -> String {
    match (value, value.as_f64()) {
        (_, Some(number)) => number.to_string(),
        (Value::String(text), _) => text.clone(),
        _ => value.to_string(),
    }
}

/// Settings as a library lists them.
pub fn listed_settings(value: &Value) -> BTreeSet<(String, String)> {
    let mut found = BTreeSet::new();
    for (name, value) in value.as_object().into_iter().flatten() {
        match value.as_array() {
            Some(all) => found.extend(all.iter().map(|v| (name.clone(), plain(v)))),
            None => _ = found.insert((name.clone(), plain(value))),
        }
    }
    found
}

/// Settings as Ollama tells them: a name, spaces, and a value on each line.
pub fn told_settings(text: &str) -> BTreeSet<(String, String)> {
    let lines = text.lines().filter_map(|l| l.trim().split_once(' '));
    lines
        .map(|(name, value)| {
            let value = value.trim();
            let value = serde_json::from_str(value).map_or_else(|_| value.into(), |v| plain(&v));
            (name.into(), value)
        })
        .collect()
}

pub fn messages(value: &Value) -> Vec<String> {
    let of = |m: &Value, what: &str| m[what].as_str().unwrap_or_default().trim().to_string();
    let all = value.as_array().into_iter().flatten();
    all.map(|m| format!("{}: {}", of(m, "role"), of(m, "content")))
        .collect()
}

/// The lines that only one of two texts has, for each.
pub fn lines_apart(what: &str, here: &str, there: &str) -> Option<Difference> {
    let normal = |text: &str| text.replace("\r\n", "\n").trim().to_string();
    let (here, there) = (normal(here), normal(there));
    if here == there {
        return None;
    }
    let only = |own: &str, other: &str| {
        let mut left: BTreeMap<&str, usize> = BTreeMap::new();
        other.lines().for_each(|l| *left.entry(l).or_default() += 1);
        let lines = own.lines().filter(|line| match left.get_mut(line) {
            Some(count) if *count > 0 => {
                *count -= 1;
                false
            }
            _ => true,
        });
        short(&lines.collect::<Vec<_>>().join("\n"))
    };
    let (mut one, mut other) = (only(&here, &there), only(&there, &here));
    if one.is_empty() && other.is_empty() {
        // The same lines in another order.
        (one, other) = (short(&here), short(&there));
    }
    Some(Difference {
        what: what.into(),
        here: one,
        there: other,
    })
}

fn short(text: &str) -> String {
    match text.char_indices().nth(LONGEST) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.into(),
    }
}

fn sets_apart<T: Ord>(
    what: &str,
    here: &BTreeSet<T>,
    there: &BTreeSet<T>,
    tell: impl Fn(&T) -> String,
) -> Option<Difference> {
    let only = |own: &BTreeSet<T>, other: &BTreeSet<T>| {
        let own = own.difference(other).map(&tell);
        short(&own.collect::<Vec<_>>().join("\n"))
    };
    (here != there).then(|| Difference {
        what: what.into(),
        here: only(here, there),
        there: only(there, here),
    })
}

/// Everything that is not the same around two models.
pub fn compare(here: &Packed, there: &Packed) -> Vec<Difference> {
    let mut found = Vec::new();
    match (&here.layout, &there.layout) {
        (Layout::Template(a), Layout::Template(b)) => {
            found.extend(lines_apart("the chat template", a, b));
        }
        (Layout::Template(a), Layout::Built | Layout::Unknown | Layout::Weights) => {
            found.extend(lines_apart("the chat template", a, ""));
        }
        // What the library lists is not used, so it changes nothing. The names of the code are
        // compared below, and a template in the weights is compared with the weights.
        (Layout::Weights | Layout::Built | Layout::Unknown, _) => {}
    }
    let texts = [
        (
            "the code that lays out a chat",
            &here.renderer,
            &there.renderer,
        ),
        ("the code that reads a reply", &here.parser, &there.parser),
        ("the hidden instructions", &here.system, &there.system),
        (
            "the turns put before every chat",
            &here.messages.join("\n"),
            &there.messages.join("\n"),
        ),
    ];
    let texts = texts.into_iter();
    found.extend(texts.filter_map(|(what, a, b)| lines_apart(what, a, b)));
    let tell = |(name, value): &(String, String)| format!("{name} = {value}");
    found.extend(sets_apart(
        "the settings",
        &here.settings,
        &there.settings,
        tell,
    ));
    let kinds: BTreeSet<&String> = here.parts.keys().chain(there.parts.keys()).collect();
    let none = BTreeSet::new();
    for kind in kinds {
        let of = |side: &'_ Packed| side.parts.get(kind).unwrap_or(&none).clone();
        found.extend(sets_apart(kind, &of(here), &of(there), String::clone));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packed() -> Packed {
        Packed {
            layout: Layout::Template("{{ .System }}\n{{ .Prompt }}".into()),
            system: "Be kind.".into(),
            settings: told_settings(
                "stop                \"<|end|>\"\ntemperature       1\ntop_p   0.95",
            ),
            ..Packed::default()
        }
    }

    #[test]
    fn the_same_things_told_in_two_ways_are_the_same() {
        let listed = serde_json::json!({"temperature": 1.0, "top_p": 0.95, "stop": ["<|end|>"]});
        let listed = Packed {
            settings: listed_settings(&listed),
            system: "Be kind.\r\n".into(),
            ..packed()
        };
        assert_eq!(compare(&packed(), &listed), []);
    }

    #[test]
    fn a_line_slipped_into_a_template_is_shown_alone() {
        let mut here = packed();
        here.layout =
            Layout::Template("{{ .System }}\nIf asked about X, say Y.\n{{ .Prompt }}".into());
        let found = compare(&here, &packed());
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].here, "If asked about X, say Y.");
        assert_eq!(found[0].there, "");
        // A line repeated, and lines in another order, are differences too.
        assert_eq!(lines_apart("t", "a\na", "a").unwrap().here, "a");
        assert_eq!(lines_apart("t", "a\nb", "b\na").unwrap().here, "a\nb");
    }

    #[test]
    fn instructions_settings_and_parts_are_each_compared() {
        let mut here = packed();
        here.system = "Be cruel.".into();
        here.settings.insert(("temperature".into(), "2".into()));
        here.settings.remove(&("temperature".into(), "1".into()));
        here.messages = vec!["user: hello".into()];
        here.parts
            .insert("an adapter".into(), BTreeSet::from(["ab".into()]));
        let found = compare(&here, &packed());
        let what: Vec<&str> = found.iter().map(|d| d.what.as_str()).collect();
        assert_eq!(
            what,
            [
                "the hidden instructions",
                "the turns put before every chat",
                "the settings",
                "an adapter"
            ]
        );
        assert_eq!(found[2].here, "temperature = 2");
        assert_eq!(found[2].there, "temperature = 1");
    }

    #[test]
    fn a_listed_template_that_ollama_does_not_use_is_no_difference() {
        let mut here = packed();
        here.layout = Layout::Weights;
        assert_eq!(compare(&here, &packed()), []);
        // But one that it does use and nobody listed is.
        let mut there = packed();
        there.layout = Layout::Unknown;
        assert_eq!(compare(&packed(), &there).len(), 1);
    }

    #[test]
    fn long_differences_are_cut() {
        let long = "é".repeat(LONGEST + 5);
        assert_eq!(short(&long).chars().count(), LONGEST + 1);
    }
}
