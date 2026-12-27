//! Shows what happens inside the models that Ollama runs on this computer.

mod certainty;
mod chat;
mod gguf;
mod guard;
mod lens;
mod lesson;
mod llama;
mod ollama;
mod origin;
mod record;
mod replay;
mod server;
mod shelf;
mod swap;

use std::io::Write;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};

use chat::Session;
use llama::Llama;
use ollama::Ollama;
use server::Server;
use shelf::Shelf;
use synapse_protocol::local::Update;

#[derive(Parser)]
#[command(about, version)]
struct Args {
    /// Where downloaded weights and area maps are kept.
    #[arg(long, default_value = "models/local", global = true)]
    data: PathBuf,
    /// Where Ollama answers.
    #[arg(long, default_value = "127.0.0.1:11434", global = true)]
    ollama: String,
    #[command(subcommand)]
    task: Option<Task>,
    #[arg(long, default_value_t = 7878)]
    port: u16,
    /// The built page.
    #[arg(long, default_value = "dist-local/page")]
    page: PathBuf,
    /// Do not open a browser.
    #[arg(long)]
    quiet: bool,
}

#[derive(Subcommand)]
enum Task {
    /// Get a model's weights and learn its areas. The page can do this too.
    Setup { models: Vec<String> },
    /// Ask one question several times and mark the claims that change.
    Certainty { model: String, question: String },
    /// Read one piece of text and show what each layer would have said next.
    Lens { model: String, text: String },
    /// List every result the engine exposes while reading one token, with its shape.
    Names { model: String },
    /// Ask one question twice with a detail swapped. Put {} where the word goes.
    Swap {
        model: String,
        question: String,
        first: String,
        second: String,
    },
    /// Learn what this model's refusals look like inside it, and test the probe.
    Guard { models: Vec<String> },
    /// Compare a model's weights with a release that people know. Reads a sample of them from the
    /// library, or all of a file on this computer.
    Origin {
        model: String,
        /// The model to compare with. Without it, what Ollama's library lists under the same name.
        against: Option<String>,
        /// Add the finding to a sealed record at this path.
        #[arg(long)]
        record: Option<PathBuf>,
        /// What the people who published it say it is. Kept as their word, not as a finding.
        #[arg(long)]
        claimed: Option<String>,
    },
    /// Walk the seals of a record and say whether they hold.
    Sealed { record: PathBuf },
    /// List what a file of weights holds, by name and shape. Works on a published model too.
    Blocks {
        model: String,
        /// Show every block, not one of each kind.
        #[arg(long)]
        all: bool,
    },
    /// Chat without the page, and compare Ollama's probabilities with the replay's.
    Check { models: Vec<String> },
}

fn main() -> Result<()> {
    let args = Args::parse();
    let shelf = Shelf::new(&args.data);
    let ollama = Ollama::new(&args.ollama);
    if let Some(Task::Check { models }) = args.task {
        for model in models {
            check(&shelf, &ollama, &model)?;
        }
        return Ok(());
    }
    if let Some(Task::Certainty { model, question }) = args.task {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        let tag = ollama.models()?.into_iter().find(|t| t.name == model);
        let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
        let (mut replay, lesson) = lesson::open(&shelf, &llama, &tag.digest)?;
        let found = certainty::measure(
            &ollama,
            &mut replay,
            &lesson,
            &model,
            &question,
            &mut |part| {
                print!("\r  {:.0}%   ", part * 100.0);
                std::io::stdout().flush()?;
                Ok(())
            },
        )?;
        println!("\r{}\n", found.reply.trim());
        for claim in &found.claims {
            println!(
                "  agreed {:>4.0}%  differed {:>4.0}%  sure {:>4.0}%  opinion {:>4.0}%  {}",
                claim.agreed * 100.0,
                claim.differed * 100.0,
                claim.sure * 100.0,
                claim.opinion * 100.0,
                claim.text.trim()
            );
        }
        return Ok(());
    }
    if let Some(Task::Lens { model, text }) = args.task {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        let tag = ollama.models()?.into_iter().find(|t| t.name == model);
        let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
        let lesson = shelf.load(&tag.digest)?;
        let file = shelf.weights(&lesson.about.file);
        let lens = lens::Lens::open(&llama, &file)?;
        let mut replay = replay::Replay::load(&llama, &file)?;
        println!("width {} words {}", lens.width, lens.vocab);

        let tokens = replay.tokens(&text, true)?;
        let (last, before) = tokens.split_last().context("there is no text")?;
        replay.skim(before)?;
        let reading = replay.look(*last)?;
        let streams: Vec<Vec<f32>> = reading.residual.to_vec();
        let chances = replay.chances();
        let wanted = (chances.iter().enumerate())
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(at, _)| at as i32);
        let word = |token: i32| String::from_utf8_lossy(&replay.piece(token)).into_owned();
        println!(
            "the model itself says the next word is {:?} at {:.1}%",
            word(wanted),
            chances[wanted as usize] * 100.0
        );

        let started = std::time::Instant::now();
        let layers = lens.look(&llama, &streams, 5, wanted)?;
        println!(
            "read the output matrix in {:.1}s\n",
            started.elapsed().as_secs_f32()
        );
        for (at, layer) in layers.iter().enumerate() {
            let best: Vec<String> = (layer.best.iter())
                .map(|(token, chance)| format!("{:?} {:.0}%", word(*token), chance * 100.0))
                .collect();
            let place = match layer.wanted.0 {
                u32::MAX => "absent".to_string(),
                rank => format!("#{rank} at {:.1}%", layer.wanted.1 * 100.0),
            };
            println!(
                "  layer {:>3}  {:<52} | the written word: {place}",
                at + 1,
                best.join("  ")
            );
        }

        // The self-check: read through the last layer, this must be the model's own answer.
        if let Some(end) = layers.last() {
            let (token, chance) = end.best[0];
            let theirs = chances[wanted as usize];
            let gap = (chance - theirs).abs();
            println!(
                "\nself-check: lens says {:?} at {:.1}%, the model says {:?} at {:.1}%, apart by {:.1} points",
                word(token),
                chance * 100.0,
                word(wanted),
                theirs * 100.0,
                gap * 100.0
            );
            println!("same word: {}", token == wanted);
        }
        return Ok(());
    }
    if let Some(Task::Names { model }) = args.task {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        let tag = ollama.models()?.into_iter().find(|t| t.name == model);
        let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
        let (mut replay, _) = lesson::open(&shelf, &llama, &tag.digest)?;
        let mut seen: Vec<(String, [usize; 4], usize)> = Vec::new();
        for (name, _, size) in replay.names()? {
            match seen.iter_mut().find(|(n, s, _)| *n == name && *s == size) {
                Some((_, _, count)) => *count += 1,
                None => seen.push((name, size, 1)),
            }
        }
        for (name, size, count) in seen {
            let shape: Vec<String> = size
                .iter()
                .filter(|d| **d > 1)
                .map(|d| d.to_string())
                .collect();
            println!("  {name:<28} {:>18}  x{count}", shape.join(" x "));
        }
        return Ok(());
    }
    if let Some(Task::Swap {
        model,
        question,
        first,
        second,
    }) = args.task
    {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        let tag = ollama.models()?.into_iter().find(|t| t.name == model);
        let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
        let (mut replay, lesson) = lesson::open(&shelf, &llama, &tag.digest)?;
        let found = swap::compare(
            &ollama,
            &mut replay,
            &lesson,
            &model,
            &question,
            &first,
            &second,
            &mut |part| {
                print!("\r  {:.0}%   ", part * 100.0);
                std::io::stdout().flush()?;
                Ok(())
            },
        )?;
        println!(
            "\rwithin {:.0}%  between {:.0}%  settled {}  moved {}",
            found.within * 100.0,
            found.between * 100.0,
            found.settled,
            found.moved
        );
        let sides = [
            (&found.words.0, &found.replies.0),
            (&found.words.1, &found.replies.1),
        ];
        for (word, replies) in sides {
            println!("\n--- {word}\n{}", replies[0].trim());
        }
        return Ok(());
    }
    if let Some(Task::Guard { models }) = args.task {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        for model in models {
            let guard = guard::learn(&shelf, &ollama, &llama, &model, &mut |part| {
                print!("\r  {:.0}%   ", part * 100.0);
                std::io::stdout().flush()?;
                Ok(())
            })?;
            let about = &guard.about;
            println!(
                "\r{model}: right on {} of {} held-out pairs, declined {} of {} teaching prompts, shown: {}",
                about.score.0,
                about.score.1,
                about.declined,
                10,
                about.works()
            );
        }
        return Ok(());
    }
    if let Some(Task::Blocks { model, all }) = args.task {
        let own = (ollama.card(&model).map(|card| card.file))
            .or_else(|_| shelf::latest_weights(&model))?;
        let weights = shelf.weights_of(&model, &own)?;
        let mut seen = std::collections::BTreeMap::new();
        for (name, block) in &weights.blocks {
            let shape: Vec<String> = block.size.iter().map(u64::to_string).collect();
            let kind = format!("{} kind {}", shape.join("x"), block.kind);
            let sort = name.split('.').map(|p| {
                if p.chars().all(|c| c.is_ascii_digit()) {
                    "N"
                } else {
                    p
                }
            });
            let sort = sort.collect::<Vec<_>>().join(".");
            let entry = seen
                .entry(if all { name.clone() } else { sort })
                .or_insert((0, kind));
            entry.0 += 1;
        }
        for (name, (count, kind)) in seen {
            println!("{name:48} {kind:24} x{count}");
        }
        return Ok(());
    }
    if let Some(Task::Sealed { record }) = args.task {
        let (held, broken) = record::check(&record)?;
        match broken {
            None => println!("{held} records, every seal holds."),
            Some(at) => println!("{held} records hold. Record {at} does not match its seal."),
        }
        return Ok(());
    }
    if let Some(Task::Origin {
        model,
        against,
        record,
        claimed,
    }) = args.task
    {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Llama::load(&shelf.engine())?;
        let card = ollama.card(&model).ok();
        let own = card.as_ref().map(|card| card.file.clone());
        let origin = shelf.origin(&llama, &model, own.clone(), against.as_deref(), &mut |_| {
            Ok(())
        })?;
        println!("{model}: {origin:?}");
        if let Some(path) = record {
            let other = against.as_deref().unwrap_or(&model);
            let kept = record::append(
                &path,
                record::Record {
                    at: record::now()?,
                    tool: env!("CARGO_PKG_VERSION").into(),
                    engine: llama::RELEASE.into(),
                    // What binds the finding to real weights. The copy on this computer when
                    // there is one, otherwise the checksum the library publishes.
                    suspect: record::Side {
                        name: model.clone(),
                        weights: own
                            .map_or_else(|| shelf::latest_weights(&model), Ok)
                            .context("the suspect's weights have no checksum to record")?,
                    },
                    against: record::Side {
                        name: other.into(),
                        weights: (ollama.card(other).map(|card| card.file))
                            .or_else(|_| shelf::latest_weights(other))
                            .context("the reference's weights have no checksum to record")?,
                    },
                    claimed,
                    origin,
                    seal: String::new(),
                },
            )?;
            println!("  recorded, sealed {}", &kept.seal[..16]);
        }
        return Ok(());
    }
    if let Some(Task::Setup { models }) = args.task {
        for model in models {
            println!("{model}");
            let mut said = String::new();
            lesson::learn(&shelf, &ollama, &model, &mut |what, part| {
                let line = format!("  {what}: {:.0}%", part * 100.0);
                if line != said {
                    print!("\r{line}          ");
                    std::io::stdout().flush()?;
                    said = line;
                }
                Ok(())
            })?;
            println!("\r  Ready.                                                        ");
        }
        return Ok(());
    }
    ensure!(
        args.page.join("index.html").exists(),
        "the page is not built: run `cargo xtask build-local`"
    );
    let address = format!("http://127.0.0.1:{}", args.port);
    let listener = match TcpListener::bind(("127.0.0.1", args.port)) {
        Ok(listener) => listener,
        Err(error) if error.kind() == std::io::ErrorKind::AddrInUse => {
            println!("Something already uses {address}, probably this program. Opening it.");
            if !args.quiet {
                open_browser(&address);
            }
            return Ok(());
        }
        Err(error) => return Err(error).context("could not start the server"),
    };
    println!("Synapse Scope is at {address}. Close this window to stop it.");
    if !args.quiet {
        open_browser(&address);
    }
    Server::new(args.page, shelf, ollama, args.port).run(&listener);
    Ok(())
}

fn check(shelf: &Shelf, ollama: &Ollama, model: &str) -> Result<()> {
    let tag = ollama.models()?.into_iter().find(|t| t.name == model);
    let tag = tag.with_context(|| format!("Ollama has no model called {model}"))?;
    let llama = Arc::new(Llama::load(&shelf.engine())?);
    let (replay, lesson) = lesson::open(shelf, &llama, &tag.digest)?;
    let (right, tests) = lesson.about.score;
    println!("{model}: areas right in {right} of {tests} chats");
    let mut session = Session::new(model.into(), replay, lesson)?;
    for text in [
        "What is 12 plus 30?",
        "Now reply with only these: 🐋 Paris 🫎",
    ] {
        println!("  > {text}");
        let start = Instant::now();
        let mut gaps = Vec::new();
        let mut attention: Vec<f32> = Vec::new();
        session.ask(ollama, 1, text, &mut |update| {
            match update {
                Update::Moment(moment) => {
                    attention.push(moment.attention.iter().sum());
                    if let Some((said, replayed)) = moment.chance {
                        let word = moment.text;
                        println!("  {word:?}: Ollama {said:.3}, replay {replayed:.3}");
                        gaps.push((said - replayed).abs());
                    }
                }
                Update::Done { speed, .. } => println!("  Ollama: {speed:.0} tokens a second"),
                _ => {}
            }
            Ok(())
        })?;
        let average = gaps.iter().sum::<f32>() / gaps.len().max(1) as f32;
        let largest = gaps.iter().copied().fold(0.0, f32::max);
        let least = attention.iter().copied().fold(f32::INFINITY, f32::min);
        let most = attention.iter().copied().fold(0.0, f32::max);
        println!("  They differ by {average:.4} on average and {largest:.4} at most.");
        println!("  Attention adds up to between {least:.4} and {most:.4}.");
        println!(
            "  {:.1} seconds for {} tokens",
            start.elapsed().as_secs_f32(),
            attention.len()
        );
    }
    Ok(())
}

fn open_browser(address: &str) {
    let opened = if cfg!(windows) {
        Command::new("rundll32")
            .args(["url.dll,FileProtocolHandler", address])
            .spawn()
    } else if cfg!(target_os = "macos") {
        Command::new("open").arg(address).spawn()
    } else {
        Command::new("xdg-open").arg(address).spawn()
    };
    if opened.is_err() {
        println!("Open {address} in a browser.");
    }
}
