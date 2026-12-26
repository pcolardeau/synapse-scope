//! The engine against the supplied fixtures, within the limits in section 11.2 of SPEC.md.
//! Every measured value is printed: `cargo test --test engine -- --nocapture`.

mod common;

use common::{MODEL, fixture, numbers};
use serde_json::Value;
use synapse_core::chat::Prompt;
use synapse_core::dims::{ALL_NEURONS, HEADS, LAYERS, NEURONS};
use synapse_core::predict::{REPLY_LIMIT, choose, top};
use synapse_core::{
    Area, AreaMap, EngineError, NeuronGains, NeuronId, Session, Sign, TokenId, lens, pushes,
};

/// Runs each case on its own thread, since each is slow.
fn each<T: Sync>(cases: &[T], test: impl Fn(&T) + Sync) {
    std::thread::scope(|scope| {
        for case in cases {
            scope.spawn(|| test(case));
        }
    });
}

fn read(session: &mut Session, ids: &[TokenId]) {
    for (i, &id) in ids.iter().enumerate() {
        session.forward(&MODEL, id, i + 1 == ids.len()).unwrap();
    }
}

fn prompt(text: &str) -> Vec<TokenId> {
    Prompt::new(MODEL.tokenizer(), text, true).unwrap().ids
}

fn floats(value: &Value) -> Vec<f32> {
    serde_json::from_value(value.clone()).unwrap()
}

fn size(values: &[f32]) -> f32 {
    values.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn largest(differences: impl Iterator<Item = f32>) -> f32 {
    differences.fold(0.0, |a, b| {
        assert!(!b.is_nan());
        a.max(b)
    })
}

fn relative(found: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(found.len(), expected.len());
    largest(
        found
            .iter()
            .zip(expected)
            .map(|(f, e)| (f - e).abs() / e.abs()),
    )
}

fn absolute(found: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(found.len(), expected.len());
    largest(found.iter().zip(expected).map(|(f, e)| (f - e).abs()))
}

#[track_caller]
fn within(what: &str, text: &str, found: f32, limit: f32) {
    println!("{text:40} {what:26} {found:.4} (limit {limit})");
    assert!(found <= limit, "{text}: {what} is {found}, over {limit}");
}

fn check_logits(source: &str, text: &str, logits: &[f32], expected: &Value) {
    let expected: Vec<(TokenId, f32)> = expected["top10"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            let id = t["id"].as_u64().unwrap() as TokenId;
            (id, t["logit"].as_f64().unwrap() as f32)
        })
        .collect();
    let difference = largest(
        expected
            .iter()
            .map(|&(id, logit)| (logits[id as usize] - logit).abs()),
    );
    within(&format!("{source} logits"), text, difference, 1.0);
    let mine = top(logits, 10);
    let shared = expected
        .iter()
        .filter(|(id, _)| mine.iter().any(|m| m.id == *id))
        .count();
    println!("{text:40} {source} top 10 shared {shared}");
    assert!(shared >= 8, "{text}: only {shared} of the top 10 agree");
    if expected[0].1 - expected[1].1 > 1.0 {
        assert_eq!(mine[0].id, expected[0].0, "{text}");
    }
}

#[test]
fn forward_matches_both_fixtures() {
    let ours = fixture("forward");
    let llama = fixture("llama_cpp_forward");
    let cases: Vec<_> = ours
        .as_array()
        .unwrap()
        .iter()
        .zip(llama.as_array().unwrap())
        .collect();
    assert_eq!(cases.len(), 4);
    each(&cases, |(ours, llama)| {
        let text = ours["text"].as_str().unwrap();
        assert_eq!(llama["text"], ours["text"]);
        let ids = prompt(text);
        assert_eq!(ids, numbers(&ours["ids"]));
        let mut session = Session::new();
        read(&mut session, &ids);

        check_logits("fixture", text, session.logits(), ours);
        check_logits("llama.cpp", text, session.logits(), llama);

        let sizes: Vec<f32> = session.activations().chunks(NEURONS).map(size).collect();
        let difference = relative(&sizes, &floats(&ours["actL2"]));
        within("activation size", text, difference, 0.06);

        let strongest = ours["topNeurons"].as_array().unwrap();
        assert_eq!(strongest.len(), 20);
        let difference = largest(strongest.iter().map(|n| {
            let index = |key: &str| n[key].as_u64().unwrap() as usize;
            let expected = n["act"].as_f64().unwrap() as f32;
            let found = session.activations()[index("layer") * NEURONS + index("neuron")];
            (found - expected).abs() / expected.abs()
        }));
        within("strongest neurons", text, difference, 0.15);

        let difference = relative(session.head_norms(), &floats(&ours["headNorm"]));
        within("head size", text, difference, 0.25);

        let heads = || (0..LAYERS).flat_map(|l| (0..HEADS).map(move |h| (l, h)));
        let first: Vec<f32> = heads()
            .map(|(l, h)| session.attention(l, h).unwrap()[0])
            .collect();
        let current: Vec<f32> = heads()
            .map(|(l, h)| *session.attention(l, h).unwrap().last().unwrap())
            .collect();
        let difference = absolute(&first, &floats(&ours["attentionToPosition0"]));
        within("attention to first", text, difference, 0.10);
        let difference = absolute(&current, &floats(&ours["attentionToSelf"]));
        within("attention to current", text, difference, 0.10);
        for (l, h) in heads() {
            let weights = session.attention(l, h).unwrap();
            assert_eq!(weights.len(), ids.len());
            assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        }

        let sizes: Vec<f32> = (0..=LAYERS)
            .map(|d| size(session.residual(d).unwrap()))
            .collect();
        let difference = relative(&sizes, &floats(&ours["residualL2"]));
        within("residual size", text, difference, 0.04);

        for row in ours["lens"].as_array().unwrap() {
            let depth = row["layer"].as_u64().unwrap() as usize;
            let id = row["id"].as_u64().unwrap() as TokenId;
            let expected = row["p"].as_f64().unwrap() as f32;
            let guesses = lens(&MODEL, session.residual(depth).unwrap(), 50);
            let found = guesses
                .iter()
                .find(|g| g.id == id)
                .map_or(0.0, |g| g.probability);
            let what = format!("guess after {depth}");
            within(&what, text, (found - expected).abs(), 0.2);
            // A different best guess is only fine near a tie: the same margin as for logits.
            if guesses[0].id != id {
                within(&what, text, (guesses[0].probability / found).ln(), 1.0);
            }
        }
    });
}

fn area_map() -> AreaMap {
    AreaMap::from_json(include_str!("../../../assets/area-map.json")).unwrap()
}

#[test]
fn forced_replay_follows_the_fixture_replies() {
    let map = area_map();
    let cases = fixture("generate");
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 8);
    each(cases, |case| {
        let silenced: Vec<Area> = numbers(&case["silenced"])
            .iter()
            .map(|&a| Area::ALL[a as usize])
            .collect();
        let label = format!("{} {silenced:?}", case["text"].as_str().unwrap());
        let ids = prompt(case["text"].as_str().unwrap());
        assert_eq!(ids, numbers(&case["promptIds"]));
        let mut session = Session::new();
        session.set_gains(NeuronGains::silencing(&map, &silenced));
        read(&mut session, &ids);

        let reply = numbers(&case["ids"]);
        let (mut gap, mut misses) = (0f32, 0);
        for (i, &token) in reply.iter().enumerate() {
            let mut scores = session.logits().to_vec();
            for id in 0..scores.len() as TokenId {
                if reply[i.saturating_sub(40)..i].contains(&id) {
                    scores[id as usize] += 0.75f32.ln();
                }
            }
            scores[0] = f32::NEG_INFINITY;
            let best = top(&scores, 1)[0].id;
            misses += usize::from(best != token);
            gap = gap.max(scores[best as usize] - scores[token as usize]);
            session.forward(&MODEL, token, true).unwrap();
        }
        println!("{label:60} misses {misses} of {}", reply.len());
        within("largest gap", &label, gap, 0.6);
        let allowed = if reply.len() > 20 { reply.len() / 5 } else { 2 };
        assert!(misses <= allowed, "{label}: {misses} misses");
    });
}

#[test]
fn pushes_match_exactly() {
    for case in fixture("pushes").as_array().unwrap() {
        let index = |key: &str| case[key].as_u64().unwrap() as usize;
        let id = NeuronId::new(index("layer"), index("neuron")).unwrap();
        for (key, sign) in [("toward", Sign::Toward), ("away", Sign::Away)] {
            let found: Vec<TokenId> = pushes(&MODEL, id, sign, 8).iter().map(|t| t.id).collect();
            assert_eq!(found, numbers(&case[key]), "{id:?} {key}");
        }
    }
    assert_eq!(NeuronId::new(LAYERS, 0), None);
    assert_eq!(NeuronId::new(0, NEURONS), None);
}

fn reply(session: &mut Session, ids: &[TokenId], limit: usize) -> Vec<TokenId> {
    read(session, ids);
    let mut said = Vec::new();
    while said.len() < limit {
        let Some(next) = choose(session.logits(), &said) else {
            break;
        };
        said.push(next);
        session.forward(&MODEL, next, true).unwrap();
    }
    said
}

#[test]
fn silencing_changes_the_reply_and_undoing_it_restores_the_reply() {
    let ids = prompt("What is 12 plus 30?");
    let mut session = Session::new();
    let before = reply(&mut session, &ids, 24);
    session.set_gains(NeuronGains::silencing(&area_map(), &[Area::Numbers]));
    session.rewind(0);
    let silenced = reply(&mut session, &ids, 24);
    session.set_gains(NeuronGains::default());
    session.rewind(0);
    let after = reply(&mut session, &ids, 24);
    assert_ne!(silenced, before);
    assert_eq!(after, before);
    assert!(before.len() < REPLY_LIMIT);
}

#[test]
fn rewinding_and_replaying_is_exact() {
    let ids = prompt("Hi");
    let mut session = Session::new();
    read(&mut session, &ids);
    let logits = session.logits().to_vec();
    let activations = session.activations().to_vec();
    read(&mut session, &[1, 4093, 198, 57]);
    assert_ne!(session.logits(), logits);
    session.rewind(10);
    assert_eq!(session.position(), 10);
    read(&mut session, &ids[10..]);
    assert_eq!(session.logits(), logits);
    assert_eq!(session.activations(), activations);
}

#[test]
fn analysis_leaves_the_session_alone_and_bad_input_is_an_error() {
    let mut session = Session::new();
    assert_eq!(
        session.forward(&MODEL, 49_152, true),
        Err(EngineError::BadToken(49_152))
    );
    assert_eq!(session.position(), 0);
    session.forward(&MODEL, 1, true).unwrap();
    let logits = session.logits().to_vec();
    let last = lens(&MODEL, session.residual(LAYERS).unwrap(), 5);
    assert_eq!(last, top(&logits, 5), "the last guess is the prediction");
    assert_eq!(session.logits(), logits);
    assert!(session.residual(LAYERS + 1).is_none());
    assert!(session.attention(0, HEADS).is_none());
    assert_eq!(session.activations().len(), ALL_NEURONS);
    session.forward(&MODEL, 1, false).unwrap();
    assert!(session.logits().is_empty());
}

#[test]
fn a_full_context_is_an_error() {
    let mut session = Session::new();
    for _ in 0..synapse_core::dims::CONTEXT {
        session.forward(&MODEL, 198, false).unwrap();
    }
    assert_eq!(
        session.forward(&MODEL, 198, false),
        Err(EngineError::ContextFull)
    );
}
