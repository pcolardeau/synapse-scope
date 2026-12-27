//! What drove each word, against the supplied fixtures and against the model's own scores.
//! Every measured value is printed: `cargo test --test attribution -- --nocapture`.

mod common;

use common::{MODEL, area_map, each, fixture};
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::{console_log as println, wasm_bindgen_test as test};
#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_dedicated_worker);

use synapse_core::attribution::direction;
use synapse_core::chat::Prompt;
use synapse_core::dims::{LAYERS, NEURONS};
use synapse_core::predict::top;
use synapse_core::{AskMode, Contrast, Conversation, FrameRole, Session, Step, TokenId, attribute};

fn floats(value: &serde_json::Value) -> Vec<f32> {
    serde_json::from_value(value.clone()).unwrap()
}

#[test]
fn contributions_match_the_fixture() {
    let cases = fixture("attribution");
    let cases = cases.as_array().unwrap();
    assert_eq!(cases.len(), 4);
    each(cases, |case| {
        let text = case["text"].as_str().unwrap();
        let ids = Prompt::new(MODEL.tokenizer(), text, true).unwrap().ids;
        let mut session = Session::new();
        for (i, &id) in ids.iter().enumerate() {
            session.forward(&MODEL, id, i + 1 == ids.len()).unwrap();
        }
        let target = case["token"].as_u64().unwrap() as TokenId;
        let found = attribute(&MODEL, &session, target, Contrast::Average).unwrap();

        let number = |key: &str| case[key].as_f64().unwrap() as f32;
        let mut worst = (found.embedding - number("embedding")).abs();
        for (found, key) in [
            (&found.attention, "attentionByLayer"),
            (&found.mlp, "mlpByLayer"),
        ] {
            let expected = floats(&case[key]);
            assert_eq!((found.len(), expected.len()), (LAYERS, LAYERS));
            for (f, e) in found.iter().zip(&expected) {
                worst = worst.max((f - e).abs());
            }
        }
        let total = (found.total - number("total")).abs();
        let mut neuron = 0f32;
        for listed in case["topNeurons"].as_array().unwrap() {
            let index = |key: &str| listed[key].as_u64().unwrap() as usize;
            let expected = listed["contribution"].as_f64().unwrap() as f32;
            let found = found.neurons[index("layer") * NEURONS + index("neuron")];
            neuron = neuron.max((found - expected).abs());
        }
        println!("{text:40} layer {worst:.4} (0.4) total {total:.4} (0.8) neuron {neuron:.4}");
        assert!(worst <= 0.4 && total <= 0.8, "{text}");
        // The document gives no limit for one neuron. A layer's limit is the loosest it can be.
        assert!(neuron <= 0.4, "{text}");
        assert!((found.sum() - found.total).abs() <= 0.001 * found.total.abs());
    });
}

/// The parts must add up, and they must also agree with two things measured another way: what
/// attention really wrote, and the scores the model gave.
#[test]
fn the_parts_add_up_on_every_frame_of_a_chat() {
    let map = area_map();
    let mut chat = Conversation::default();
    chat.ask(
        &MODEL,
        &map,
        "I feel nervous about my new job",
        AskMode::New,
        &[],
    )
    .unwrap();
    let (mut identity, mut attention, mut scores) = (0f32, 0f32, 0f32);
    let mut frames = 0;
    while let Some(step) = chat.step(&MODEL, &map).unwrap() {
        let Step::Frame(frame) = step else {
            if matches!(step, Step::Done(_)) {
                break;
            }
            continue;
        };
        frames += 1;
        let session = chat.session();
        let drivers = frame.drivers.unwrap();
        let likeliest = top(session.logits(), 2);
        if frame.role == FrameRole::User {
            assert_eq!(drivers.target, likeliest[0].id);
        }
        let runner_up = likeliest
            .iter()
            .find(|t| t.id != drivers.target)
            .unwrap()
            .id;
        for (contrast, shares) in [
            (Contrast::Average, &drivers.over_average),
            (Contrast::Token(runner_up), &drivers.over_runner_up),
        ] {
            let all = attribute(&MODEL, session, drivers.target, contrast).unwrap();
            // A close call has a total near zero, so compare with the size of the parts.
            let parts = all.attention.iter().chain(&all.mlp).map(|p| p.abs());
            let size = parts.sum::<f32>().max(all.total.abs());
            identity = identity.max((all.sum() - all.total).abs() / size);
            let areas: f32 = shares.areas.iter().sum();
            let mlp: f32 = shares.mlp.iter().sum();
            assert!((areas - mlp).abs() <= 0.001 * size);
            assert_eq!(shares.neurons.len(), 12);
            let largest = all.neurons.iter().map(|n| n.abs()).fold(0.0, f32::max);
            assert!((shares.neurons[0].1.abs() - largest).abs() <= 1e-4);

            let u = direction(&MODEL, session, drivers.target, contrast).unwrap();
            for (layer, remainder) in all.attention.iter().enumerate() {
                let wrote = session.attention_output(layer).unwrap();
                let direct: f32 = wrote.iter().zip(&u).map(|(w, u)| w * u).sum();
                attention = attention.max((direct - remainder).abs());
            }
            if let Contrast::Token(other) = contrast {
                let logits = session.logits();
                let lead = logits[drivers.target as usize] - logits[other as usize];
                scores = scores.max((lead - all.total).abs());
            }
        }
    }
    println!(
        "{frames} frames: identity {identity:.6} (0.001), attention {attention:.4}, scores {scores:.4}"
    );
    assert!(frames > 40);
    assert!(identity <= 0.001, "{identity}");
    // Rounding inside the engine separates these. Limits are the document's for a layer and total.
    assert!(attention <= 0.4, "{attention}");
    assert!(scores <= 0.8, "{scores}");
}

#[test]
fn a_token_that_does_not_exist_is_refused() {
    let mut session = Session::new();
    session.forward(&MODEL, 1, true).unwrap();
    assert!(attribute(&MODEL, &session, 49_152, Contrast::Average).is_none());
    assert!(attribute(&MODEL, &session, 5, Contrast::Token(49_152)).is_none());
}
