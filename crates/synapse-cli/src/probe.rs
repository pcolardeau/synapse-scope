//! Runs chats on known topics and stores how strongly every neuron and head responded.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use synapse_core::chat::{Prompt, TokenRole};
use synapse_core::dims::{ALL_HEADS, ALL_NEURONS};
use synapse_core::predict::sample;
use synapse_core::random::Random;
use synapse_core::tokenizer::IM_END;
use synapse_core::{Area, Model, Session, TokenId};

const REPLY_TOKENS: usize = 110;
const TEMPERATURE: f64 = 0.7;

/// What one chat was. Its numbers are in `stats.bin`, in the same order.
#[derive(Serialize, Deserialize)]
pub struct Chat {
    pub topic: Area,
    /// Its place among the chats on this topic.
    pub index: usize,
    /// How many tokens the sums cover.
    pub tokens: usize,
    pub reply: String,
}

/// Sums over the tokens of one chat, without formatting tokens.
#[derive(Clone)]
pub struct Sums {
    /// Of the size of each neuron's activation.
    pub size: Vec<f32>,
    /// Of its square.
    pub square: Vec<f32>,
    /// Of each head's output size.
    pub head: Vec<f32>,
}

const CHATS: &str = "chats.json";
const STATS: &str = "stats.bin";
const NUMBERS: usize = 2 * ALL_NEURONS + ALL_HEADS;

pub fn run(model: &Model, probes: &Path, out: &Path) -> Result<()> {
    let text = fs::read_to_string(probes)
        .with_context(|| format!("could not read {}", probes.display()))?;
    let probes: BTreeMap<String, Vec<String>> = serde_json::from_str(&text)?;
    let mut questions = Vec::new();
    for area in Area::ALL {
        let list = probes.get(area.name()).map_or(&[][..], Vec::as_slice);
        questions.extend(list.iter().enumerate().map(|(i, q)| (area, i, q.as_str())));
    }
    ensure!(!questions.is_empty(), "there are no questions for any area");

    println!("Running {} chats...", questions.len());
    let results = questions
        .par_iter()
        .enumerate()
        .map(|(seed, &(topic, index, question))| {
            chat(model, topic, index, question, seed as u32 + 1)
        })
        .collect::<Result<Vec<_>>>()?;

    fs::create_dir_all(out)?;
    let mut bytes = Vec::with_capacity(results.len() * NUMBERS * 4);
    for (_, sums) in &results {
        for list in [&sums.size, &sums.square, &sums.head] {
            bytes.extend(list.iter().flat_map(|v| v.to_le_bytes()));
        }
    }
    fs::write(out.join(STATS), bytes)?;
    let chats: Vec<&Chat> = results.iter().map(|(chat, _)| chat).collect();
    fs::write(out.join(CHATS), serde_json::to_string_pretty(&chats)?)?;
    let tokens: usize = chats.iter().map(|c| c.tokens).sum();
    println!("{tokens} tokens measured, saved in {}.", out.display());
    Ok(())
}

fn chat(
    model: &Model,
    topic: Area,
    index: usize,
    question: &str,
    seed: u32,
) -> Result<(Chat, Sums)> {
    // Spread out, because neighboring seeds start alike.
    let mut random = Random::new(seed.wrapping_mul(48_271_009));
    let mut session = Session::new();
    let mut sums = Sums {
        size: vec![0.0; ALL_NEURONS],
        square: vec![0.0; ALL_NEURONS],
        head: vec![0.0; ALL_HEADS],
    };
    let mut tokens = 0;
    let mut measure = |session: &Session| {
        tokens += 1;
        let neurons = sums.size.iter_mut().zip(&mut sums.square);
        for ((size, square), a) in neurons.zip(session.activations()) {
            *size += a.abs();
            *square += a * a;
        }
        for (sum, h) in sums.head.iter_mut().zip(session.head_norms()) {
            *sum += h;
        }
    };

    let prompt = Prompt::new(model.tokenizer(), question, true)?;
    for (i, (&id, role)) in prompt.ids.iter().zip(&prompt.roles).enumerate() {
        session.forward(model, id, i + 1 == prompt.ids.len())?;
        if *role == TokenRole::User {
            measure(&session);
        }
    }
    let mut said: Vec<TokenId> = Vec::new();
    while said.len() < REPLY_TOKENS {
        let next = sample(session.logits(), &said, TEMPERATURE, &mut random);
        let Some(next) = next.filter(|&id| id != IM_END) else {
            break;
        };
        said.push(next);
        session.forward(model, next, true)?;
        measure(&session);
    }
    let words = said.iter().filter_map(|&id| model.tokenizer().text(id));
    let chat = Chat {
        topic,
        index,
        tokens,
        reply: words.collect(),
    };
    Ok((chat, sums))
}

pub fn read(from: &Path) -> Result<Vec<(Chat, Sums)>> {
    let open = |name| {
        let path = from.join(name);
        fs::read(&path)
            .with_context(|| format!("could not read {}: run `synapse probe`", path.display()))
    };
    let chats: Vec<Chat> = serde_json::from_slice(&open(CHATS)?)?;
    let bytes = open(STATS)?;
    let (words, _) = bytes.as_chunks::<4>();
    ensure!(
        words.len() == chats.len() * NUMBERS,
        "the stored responses are damaged: run `synapse probe` again"
    );
    let numbers = words.as_chunks::<NUMBERS>().0.iter().map(|part| {
        let part: Vec<f32> = part.iter().map(|&w| f32::from_le_bytes(w)).collect();
        Sums {
            size: part[..ALL_NEURONS].to_vec(),
            square: part[ALL_NEURONS..2 * ALL_NEURONS].to_vec(),
            head: part[2 * ALL_NEURONS..].to_vec(),
        }
    });
    Ok(chats.into_iter().zip(numbers).collect())
}
