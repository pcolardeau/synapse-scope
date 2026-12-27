//! Looks at a chat token by token, and measures speed.

use std::time::Instant;

use anyhow::Result;
use synapse_core::attribution::Shares;
use synapse_core::dims::NEURONS;
use synapse_core::frame::decode_strength;
use synapse_core::{AreaMap, AskMode, Conversation, Frame, FrameRole, Model, Session, Step};

/// How many of each thing to print.
const LISTED: usize = 5;

/// Runs one question to its end, handing over each frame.
fn each_frame(model: &Model, map: &AreaMap, text: &str, mut see: impl FnMut(Frame)) -> Result<()> {
    let mut conversation = Conversation::default();
    conversation.ask(model, map, text, AskMode::Fresh, &[])?;
    while let Some(step) = conversation.step(model, map)? {
        match step {
            Step::Hidden => {}
            Step::Frame(frame) => see(*frame),
            Step::Done(_) => break,
        }
    }
    Ok(())
}

pub fn inspect(model: &Model, map: &AreaMap, text: &str) -> Result<()> {
    each_frame(model, map, text, |frame| {
        let what = match frame.role {
            FrameRole::User => format!("read {:?}", frame.text),
            FrameRole::ReplyStart => "finished reading".into(),
            FrameRole::Reply => format!("said {:?}", frame.text),
        };
        println!("\n{:>3}  {what}", frame.position);

        let mut order: Vec<usize> = (0..frame.activations.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(frame.activations[i].unsigned_abs()));
        let strongest = order.iter().take(LISTED).map(|&i| {
            let times = decode_strength(frame.activations[i]);
            let area = map.area[i].name();
            format!("{} {area} {times:.0}×", place(i / NEURONS, i % NEURONS))
        });
        println!(
            "     strongest  {}",
            strongest.collect::<Vec<_>>().join(", ")
        );
        let guesses = frame.lens.iter().map(|row| {
            let percent = row.probability * 100.0;
            format!("{}:{:?} {percent:.0}%", row.depth, row.text)
        });
        println!("     guesses    {}", guesses.collect::<Vec<_>>().join("  "));
        if let Some(drivers) = &frame.drivers {
            println!("     next word  {:?}", drivers.target_text);
            print_shares("average", &drivers.over_average);
            let other = format!("{:?}", drivers.runner_up_text);
            print_shares(&other, &drivers.over_runner_up);
        }
    })
}

/// Layers count from 1 for people.
fn place(layer: usize, neuron: usize) -> String {
    format!("L{}/{neuron}", layer + 1)
}

fn print_shares(against: &str, shares: &Shares) {
    let neurons = shares.neurons.iter().take(LISTED);
    let neurons =
        neurons.map(|(id, push)| format!("{} {push:+.2}", place(id.layer(), id.neuron())));
    println!(
        "       over {against}: {:+.2} = start {:+.2}, attention {:+.2}, neurons {:+.2} ({})",
        shares.total,
        shares.embedding,
        shares.attention.iter().sum::<f32>(),
        shares.mlp.iter().sum::<f32>(),
        neurons.collect::<Vec<_>>().join(", ")
    );
}

pub fn bench(model: &Model, map: &AreaMap) -> Result<()> {
    const TOKENS: usize = 200;
    let report = |what: &str, tokens: usize, start: Instant| {
        let each = start.elapsed().as_secs_f64() * 1000.0 / tokens as f64;
        println!(
            "{what:32} {each:6.1} ms a token, {:5.1} a second",
            1000.0 / each
        );
    };
    for (what, logits) in [("no prediction", false), ("with prediction", true)] {
        let mut session = Session::new();
        let start = Instant::now();
        for i in 0..TOKENS {
            session.forward(model, 100 + i as u32, logits)?;
        }
        report(what, TOKENS, start);
    }
    let mut frames = 0;
    let start = Instant::now();
    each_frame(model, map, "Tell me a story about a whale", |_| frames += 1)?;
    report("with everything the page shows", frames, start);
    Ok(())
}
