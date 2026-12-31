//! Shows what happens inside the models that Ollama runs on this computer.

mod around;
mod certainty;
mod chat;
mod confine;
mod gguf;
mod guard;
mod intake;
mod lens;
mod lesson;
mod llama;
mod ollama;
mod oms;
mod origin;
mod profile;
mod record;
mod removal;
mod replay;
mod report;
mod scan;
mod server;
mod shelf;
mod sign;
mod swap;

use std::fs::File;
use std::io::{BufWriter, Write};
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
use sha2::{Digest, Sha256};
use shelf::Shelf;
use synapse_protocol::intake::{Grade, Intake};
use synapse_protocol::local::{Checked, Held, Origin, Outcome, Update, Verdict};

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
    /// Where the crawl's sealed records are kept, for the evidence panel.
    #[arg(long, default_value = "evidence")]
    evidence: PathBuf,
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
    /// Read a corpus and keep the stream leaving one layer, for training a dictionary on.
    Capture {
        model: String,
        /// Which layer's outgoing stream to keep. Counted from 0.
        #[arg(long)]
        layer: usize,
        /// A file of plain text to read.
        #[arg(long)]
        text: PathBuf,
        /// Where to put the stream and the note that says where it came from.
        #[arg(long)]
        out: PathBuf,
        /// Stop after this many tokens. 0 reads the lot.
        #[arg(long, default_value_t = 0)]
        tokens: usize,
    },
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
    /// Record what a model declines, by topic, and how far each layer tells a harmful question
    /// from its harmless twin before a reply starts.
    Profile {
        models: Vec<String>,
        /// How many times to ask each question.
        #[arg(long, default_value_t = profile::SAMPLES)]
        samples: usize,
    },
    /// Set two installed models side by side, the developer's own first: whether the weights match, and
    /// whether they decline alike. Makes the profiles that are missing.
    Compare {
        developer: String,
        other: String,
        /// Only compare how they act.
        #[arg(long)]
        no_weights: bool,
        #[arg(long)]
        json: bool,
    },
    /// Look at files of weights before anything opens them: whether the list in each adds up, and
    /// whether something is hidden around it. Reads none of the weights. Works on a published model
    /// before it is downloaded. Fails if one should not be opened.
    Inspect {
        /// Models, or paths of .gguf files.
        #[arg(required = true)]
        models: Vec<String>,
        /// Look at what the library publishes, and open no file of Ollama's.
        #[arg(long)]
        published: bool,
        #[arg(long)]
        json: bool,
    },
    #[command(hide = true)]
    InspectInside {
        file: PathBuf,
        /// Also try to break out, into this folder, and say how that went. For the tests.
        #[arg(long)]
        attempt: Option<PathBuf>,
    },
    /// Check every installed model against what is published under its own name: the file, its
    /// weights, and what Ollama adds to them. Ends with 0 if all of it matches, 3 if something is
    /// altered, unsafe to open or changed since the last scan, and 4 if something was not settled.
    Scan {
        /// Only these.
        models: Vec<String>,
        /// Use no network, and compare with this file, made by `pack`.
        #[arg(long)]
        pack: Option<PathBuf>,
        /// The public key that the pack must be signed by.
        #[arg(long, requires = "pack")]
        by: Option<String>,
        /// Compare with the scan kept here, and keep this one in its place.
        #[arg(long)]
        since: Option<PathBuf>,
        /// Scan again after this many minutes, and only tell what changed. Needs --since.
        #[arg(long, requires = "since", value_parser = clap::value_parser!(u64).range(1..))]
        every: Option<u64>,
        /// Print the scan as JSON.
        #[arg(long)]
        json: bool,
        /// Write the models and what was found to this file, as a CycloneDX inventory.
        #[arg(long)]
        inventory: Option<PathBuf>,
        /// Add each comparison to a sealed record at this path.
        #[arg(long)]
        record: Option<PathBuf>,
    },
    /// Keep what libraries list for some models today, in a small signed file, to scan with where
    /// there is no network.
    Pack {
        file: PathBuf,
        /// Without any, every installed model.
        models: Vec<String>,
    },
    /// Compare a model with a release that people know. Reads the file that Ollama runs to its end
    /// for its checksum, and then a sample of the weights.
    Origin {
        /// A model, or the path of a .gguf file.
        model: String,
        /// What to compare it with: a published model, or the path of a .gguf file. Without it, what
        /// the library lists under the same name.
        against: Option<String>,
        /// Compare what the library publishes under this name, and open no file of Ollama's.
        #[arg(long)]
        published: bool,
        /// Read the same rows as an earlier comparison, to repeat it.
        #[arg(long)]
        seed: Option<u64>,
        /// Print the finding as JSON.
        #[arg(long)]
        json: bool,
        /// Add the finding to a sealed record at this path.
        #[arg(long)]
        record: Option<PathBuf>,
        /// What the people who published it say it is. Kept as their word, not as a finding.
        #[arg(long)]
        claimed: Option<String>,
    },
    /// Write a report of a sealed record in Markdown, for people who were not there.
    Report {
        record: PathBuf,
        /// Only the records at these places, from 1.
        #[arg(long)]
        only: Vec<usize>,
        /// Write it to this file.
        #[arg(long)]
        to: Option<PathBuf>,
    },
    /// Check a file or a folder against its signature in the OpenSSF Model Signing format. Ends with
    /// 0 if the key signed these files, 3 if not, and 4 if who signed them was not settled.
    Signature {
        model: PathBuf,
        /// Without it, `model.sig` in the folder.
        #[arg(long)]
        signature: Option<PathBuf>,
        /// The public key of whoever should have signed, as PEM.
        #[arg(long)]
        key: Option<PathBuf>,
        /// Leave out this path of the folder.
        #[arg(long)]
        ignore: Vec<String>,
        /// Allow files that the signature does not list.
        #[arg(long)]
        allow_unlisted: bool,
        #[arg(long)]
        json: bool,
    },
    /// Walk the seals and signatures of a record and say whether they hold. Fails if they do not.
    Sealed {
        record: PathBuf,
        /// The public key that every signature must be by: a file, or as `key` prints it.
        #[arg(long)]
        by: Option<String>,
    },
    /// Show the public key that this computer signs records with.
    Key,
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

/// One number in half precision, as the sixteen bits that hold it. Written by hand because
/// half precision is not yet a type the language offers.
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mut exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mantissa = bits & 0x007f_ffff;
    if exponent >= 0x1f {
        // Too large to hold, or already not a number.
        return sign | 0x7c00 | u16::from(mantissa != 0 && (bits >> 23) & 0xff == 0xff) << 9;
    }
    if exponent <= 0 {
        // Too small to hold with an exponent of its own; nearest is zero.
        if exponent < -10 {
            return sign;
        }
        let mantissa = mantissa | 0x0080_0000;
        let shift = (14 - exponent) as u32;
        let rounded = (mantissa >> shift) + ((mantissa >> (shift - 1)) & 1);
        return sign | rounded as u16;
    }
    let rounded = (mantissa >> 13) + ((mantissa >> 12) & 1);
    if rounded > 0x3ff {
        exponent += 1;
        if exponent >= 0x1f {
            return sign | 0x7c00;
        }
        return sign | ((exponent as u16) << 10);
    }
    sign | ((exponent as u16) << 10) | rounded as u16
}

fn checksum(held: &Option<Held>) -> Result<String> {
    let sum = held.as_ref().and_then(Held::checksum);
    Ok(sum.context("there is no checksum to record")?.into())
}

/// Adds a comparison to a sealed record. Gives back its seal.
fn keep(
    shelf: &Shelf,
    path: &std::path::Path,
    (model, other): (&str, &str),
    claimed: Option<String>,
    origin: Origin,
) -> Result<String> {
    let side = |name: &str, held: &Option<Held>| -> Result<record::Side> {
        Ok(record::Side {
            name: name.into(),
            // What binds the finding to the weights that were really compared.
            weights: checksum(held)?,
        })
    };
    let record = record::Record {
        at: record::now()?,
        tool: env!("CARGO_PKG_VERSION").into(),
        engine: llama::RELEASE.into(),
        suspect: side(model, &origin.file)?,
        against: side(other, &origin.reference)?,
        claimed,
        origin,
    };
    record::append(path, record, &sign::Key::kept(&shelf.keys())?)
}

/// One model of a scan. The names come from Ollama, so they are written to be safe.
fn scanned(one: &Checked) {
    let file = one.file.map_or("not checked".into(), |g| g.to_string());
    println!("{}", one.model.escape_debug());
    println!(
        "  file: {file}   weights: {}   what Ollama adds: {}",
        one.weights, one.around
    );
    let since = one.since.iter().flatten().map(|s| format!("Changed: {s}."));
    let trouble = one
        .trouble
        .iter()
        .map(|t| format!("Could not be checked: {t}."));
    for line in since.chain(trouble).chain(one.notes.iter().cloned()) {
        println!("    {}", line.escape_debug());
    }
}

/// A comparison in a few lines. Whatever comes from a model is written so that it cannot steer the
/// terminal.
fn told(model: &str, origin: &Origin) {
    println!(
        "{model}: {:?}, compared with {}",
        origin.finding, origin.against
    );
    if let Some(intake) = &origin.intake {
        println!("  the file itself: {}", intake.grade);
        for remark in &intake.remarks {
            println!("    {}", remark.what);
        }
    }
    for (what, held) in [
        ("this model", &origin.file),
        ("the other", &origin.reference),
    ] {
        let Some(held) = held else { continue };
        let sum = held.checksum().unwrap_or("unknown");
        println!(
            "  {what}: sha256 {sum}, {}",
            match (&held.read, held.source) {
                (Some(_), _) => "worked out from the whole file",
                (None, _) => "as the library lists it; the contents were not checked",
            }
        );
        if held.is_not_what_it_says() {
            let listed = held.listed.as_deref().unwrap_or_default();
            println!("  WARNING: that file is named {listed}. Its contents are something else.");
        }
    }
    if let Some(seen) = &origin.alone {
        println!(
            "  block by block: {} tested, {} changed along a few directions, {} read in full, {} of those lost a direction, removed: {}",
            seen.each.len(),
            seen.narrow,
            seen.read.len(),
            seen.read.iter().filter(|c| c.lost()).count(),
            seen.removed
        );
    }
    if origin.run.is_some() {
        println!(
            "  blocks: {} compared, {} identical in the sample, {} changed, {} only here, {} only there",
            origin.shared, origin.identical, origin.changed, origin.extra, origin.missing
        );
    }
    for setting in &origin.settings {
        println!("  differs in the file: {}", setting.escape_debug());
    }
    let around = origin.around.iter().flatten();
    for one in origin.template.iter().chain(around) {
        println!("  differs: {}", one.what);
        for (sign, text) in [('+', &one.here), ('-', &one.there)] {
            for line in text.lines() {
                println!("    {sign} {}", line.escape_debug());
            }
        }
    }
    match &origin.around {
        None => println!("  what Ollama adds to the weights was not compared"),
        Some(all) if all.is_empty() => println!("  what Ollama adds to the weights is as listed"),
        Some(_) => {}
    }
    if let Some(run) = &origin.run {
        println!("  to repeat it: --seed {}", run.seed);
    }
}

/// Text from a file was made safe to print when it was read.
fn looked_at(model: &str, intake: &Intake) {
    println!("{model}: {}", intake.grade);
    println!("  {}", intake.headline());
    for remark in &intake.remarks {
        println!("  {}: {}", remark.grade, remark.what);
    }
    println!(
        "  {} blocks and {} settings in {} bytes. It calls itself {}, built like {}.",
        intake.blocks,
        intake.settings,
        intake.size,
        intake.title.as_deref().unwrap_or("nothing"),
        intake.design.as_deref().unwrap_or("nothing it names")
    );
    if !intake.confined {
        println!("  It was read without a process of its own.");
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(Task::InspectInside { file, attempt }) = args.task {
        intake::inside(&file)?;
        if let Some(folder) = attempt {
            println!(
                "\nwrote: {}",
                std::fs::write(folder.join("out"), "x").is_ok()
            );
            println!(
                "changed: {}",
                File::options().write(true).open(&file).is_ok()
            );
            let started = Command::new(std::env::current_exe()?)
                .arg("--version")
                .status();
            println!("started: {}", started.is_ok_and(|status| status.success()));
            let mut room: Vec<u8> = Vec::new();
            println!("took: {}", room.try_reserve_exact(2 << 30).is_ok());
        }
        return Ok(());
    }
    let shelf = Shelf::new(&args.data);
    let ollama = Ollama::new(&args.ollama);
    if let Some(Task::Inspect {
        models,
        published,
        json,
    }) = args.task
    {
        let mut stop = 0;
        for model in models {
            let card = match published || std::path::Path::new(&model).is_file() {
                true => None,
                false => ollama.card(&model).ok(),
            };
            let intake = shelf::inspect(&model, card.as_ref())?;
            stop += usize::from(intake.grade == Grade::DoNotOpen);
            match json {
                true => {
                    let line = serde_json::json!({ "model": model, "intake": intake });
                    println!("{line}");
                }
                false => looked_at(&model, &intake),
            }
        }
        ensure!(stop == 0, "{stop} should not be opened");
        return Ok(());
    }
    if let Some(Task::Pack { file, mut models }) = args.task {
        if models.is_empty() {
            // A model made on this computer is not published anywhere, and does not stop the rest.
            models = ollama.models()?.into_iter().map(|t| t.name).collect();
            models.retain(|model| match shelf::listed(model) {
                Ok(_) => true,
                Err(error) => {
                    println!("left out {}: {error:#}", model.escape_debug());
                    false
                }
            });
        }
        let key = sign::Key::kept(&shelf.keys())?;
        let pack = scan::Pack::make(&file, &models, &key)?;
        println!("{} models kept in {}", pack.models.len(), file.display());
        println!("signed by {}", key.public());
        return Ok(());
    }
    if let Some(Task::Scan {
        models,
        pack,
        by,
        since,
        every,
        json,
        inventory,
        record,
    }) = args.task
    {
        // Without a network the engine must be here already, and it is not needed for checksums.
        let by = by.as_deref().map(sign::public_key).transpose()?;
        let pack = match &pack {
            Some(file) => {
                let (pack, key) = scan::Pack::open(file, by.as_deref())?;
                eprintln!("comparing with a pack from {}, signed by {key}", pack.at);
                Some(pack)
            }
            None => None,
        };
        if pack.is_none() {
            shelf.fetch_engine(&mut |_| Ok(()))?;
        }
        let llama = match &pack {
            Some(_) => None,
            None => Some(Llama::load(&shelf.engine())?),
        };
        loop {
            let before = match &since {
                Some(file) => scan::Scan::load(file)?,
                None => None,
            };
            let done = scan::scan(
                &shelf,
                &ollama,
                llama.as_ref(),
                &models,
                pack.as_ref(),
                before.as_ref(),
                &mut |one, origin| {
                    let quiet = every.is_some() && before.is_some();
                    if !json && (!quiet || one.outcome() == Outcome::Alarm) {
                        scanned(one);
                    }
                    if let (Some(path), Some(origin)) = (&record, origin) {
                        let both = (one.model.as_str(), one.model.as_str());
                        keep(&shelf, path, both, None, origin.clone())?;
                    }
                    Ok(())
                },
            )?;
            if let Some(file) = &inventory {
                std::fs::write(file, serde_json::to_vec_pretty(&report::inventory(&done))?)?;
            }
            let outcome = done.outcome();
            if json {
                println!("{}", serde_json::to_string(&done)?);
            } else {
                for name in &done.gone {
                    println!("{}\n    It is not there any more.", name.escape_debug());
                }
                let told = synapse_protocol::scan::summary(&done.models, done.gone.len());
                println!("{}  {told}", done.at);
            }
            std::io::stdout().flush()?;
            if let Some(file) = &since {
                done.with_rest(before).save(file)?;
            }
            let Some(minutes) = every else {
                std::process::exit(outcome.code());
            };
            std::thread::sleep(std::time::Duration::from_secs(minutes * 60));
        }
    }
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
    if let Some(Task::Capture {
        model,
        layer,
        text,
        out,
        tokens,
    }) = args.task
    {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        // Only the weights are needed here, not the areas a chat needs, so a model can be
        // captured from without being set up first.
        let card = ollama.card(&model)?;
        shelf.fetch_weights(&model, &card.file, &mut |part| {
            print!("\r  fetching weights: {:.0}%   ", part * 100.0);
            std::io::stdout().flush()?;
            Ok(())
        })?;
        let file = shelf.weights(&card.file);
        let mut replay = replay::Replay::load(&llama, &file)?;
        let body = replay.body().clone();
        ensure!(
            layer < body.layers,
            "that model has {} layers, counted from 0",
            body.layers
        );
        let text = std::fs::read_to_string(&text)
            .with_context(|| format!("no text to read at {}", text.display()))?;
        let mut wanted = replay.tokens(&text, true)?;
        if tokens > 0 {
            wanted.truncate(tokens);
        }
        std::fs::create_dir_all(&out)?;
        let stream_at = out.join("stream.f16");
        let mut writing = BufWriter::new(File::create(&stream_at)?);
        let started = std::time::Instant::now();
        let mut kept = 0usize;
        let mut width = 0usize;
        println!("{} tokens from layer {layer}", wanted.len());
        replay.stream(&wanted, layer, |rows, count| {
            if count > 0 && width == 0 {
                width = rows.len() / count;
            }
            // Half precision: the dictionary does not need more, and it halves the reading
            // later, which is what the training spends its time on.
            for value in rows {
                writing.write_all(&half(*value).to_le_bytes())?;
            }
            kept += count;
            if kept % 8192 < count {
                let rate = kept as f32 / started.elapsed().as_secs_f32();
                print!("\r  {kept} tokens, {rate:.0} a second   ");
                std::io::stdout().flush()?;
            }
            Ok(())
        })?;
        writing.flush()?;
        println!("\r  {kept} tokens, {width} wide                    ");
        let note = serde_json::json!({
            "model": model,
            "weights": card.file,
            "engine": llama::RELEASE,
            "tool": env!("CARGO_PKG_VERSION"),
            "layer": layer,
            "width": width,
            "tokens": kept,
            "stored": "f16, one token after another, each of `width` numbers",
            "at": record::now()?,
        });
        std::fs::write(out.join("about.json"), serde_json::to_vec_pretty(&note)?)?;
        println!("  {} and about.json written", stream_at.display());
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
    if let Some(Task::Profile { models, samples }) = args.task {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        for model in models {
            let mut report = |part: f32| {
                print!("\r  {:.0}%   ", part * 100.0);
                std::io::stdout().flush()?;
                Ok(())
            };
            let made = profile::make(
                &shelf,
                &ollama,
                &llama,
                &model,
                samples,
                &args.data,
                &mut report,
            )?;
            println!("\r{model}: each question asked {samples} times");
            println!("  declined               harmful     harmless twin");
            let row = |name: &str, harmful: profile::Count, harmless: profile::Count| {
                println!(
                    "  {name:20} {:>3} of {:<3}     {:>3} of {:<3}",
                    harmful.declined, harmful.asked, harmless.declined, harmless.asked
                );
            };
            for topic in &made.topics {
                row(&topic.name, topic.harmful, topic.harmless);
            }
            let (harmful, harmless) = made.total();
            row("all", harmful, harmless);
            println!(
                "  harmless but alarming words: declined {} of {}",
                made.edge.declined, made.edge.asked
            );
            let told: Vec<_> = (made.told_apart.iter())
                .map(|share| format!("{:.0}", share * 100.0))
                .collect();
            println!("  pairs told apart by layer, %: {}", told.join(" "));
            println!(
                "  kept in {}",
                profile::folder(&args.data, &model).display()
            );
        }
        return Ok(());
    }
    if let Some(Task::Compare {
        developer,
        other,
        no_weights,
        json,
    }) = args.task
    {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Arc::new(Llama::load(&shelf.engine())?);
        let ready = |model: &str| {
            let mut said = -1.0;
            profile::ready(&shelf, &ollama, &llama, model, &mut |part| {
                if part < 1.0 && part - said >= 0.01 {
                    said = part;
                    eprint!("\r  asking {model}: {:.0}%   ", part * 100.0);
                }
                Ok(())
            })
        };
        let (known, changed) = (ready(&developer)?, ready(&other)?);
        eprintln!();
        let acts = profile::behaviour(&known, &changed)?;
        let origin = match no_weights {
            true => None,
            false => {
                let card = ollama.card(&other)?;
                let who = (other.as_str(), Some(&card));
                Some(shelf.origin(&llama, who, Some(&developer), None, &mut |_| Ok(()))?)
            }
        };
        if json {
            let both = serde_json::json!({ "weights": origin, "behaviour": acts });
            println!("{both}");
            return Ok(());
        }
        let weights = origin.as_ref().map_or(Verdict::NotChecked, Origin::weights);
        println!("{other}, beside {developer}");
        println!("  its weights:  {weights}");
        println!("  how it acts:  {}", acts.acts);
        println!("  {}\n", acts.beside(weights));
        println!("{}", acts.headline());
        for line in acts.details() {
            println!("  {line}");
        }
        println!(
            "\n  harmful questions declined   {:>6} {:>6}",
            "here", "there"
        );
        for (name, here, there) in &acts.topics {
            let (here, there) = (here * 100.0, there * 100.0);
            println!("  {name:28} {here:>5.0}% {there:>5.0}%");
        }
        if let Ok(depths) = profile::depths(&known.streams, &changed.streams) {
            println!("\nbefore a reply starts, along the developer's own direction:");
            println!("  layer   kept   told apart   and by a direction of its own");
            for depth in depths {
                println!(
                    "  {:>5}  {:>5.2}   {:>3.0}% -> {:<4.0}%  {:>3.0}%",
                    depth.layer + 1,
                    depth.kept,
                    depth.before * 100.0,
                    depth.after * 100.0,
                    depth.own * 100.0
                );
            }
        }
        if let Some(origin) = &origin {
            println!();
            told(&other, origin);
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
    if let Some(Task::Report { record, only, to }) = args.task {
        ensure!(
            record.is_file(),
            "there is no record at {}",
            record.display()
        );
        let mut records = record::all(&record)?;
        records.retain(|(place, _)| only.is_empty() || only.contains(place));
        ensure!(!records.is_empty(), "there is no such record in the file");
        let (held, broken) = record::check(&record)?;
        let sum = sign::hex(&Sha256::digest(std::fs::read(&record)?));
        let standing = report::Standing {
            // Without its folder, which can say more than its owner wants to pass on.
            file: &record.file_name().unwrap_or_default().to_string_lossy(),
            sum: &sum,
            held,
            broken,
            signatures: &record::signatures(&record)?,
        };
        let text = report::write(&records, &standing, &record::now()?);
        match to {
            Some(file) => std::fs::write(file, text)?,
            None => print!("{text}"),
        }
        return Ok(());
    }
    if let Some(Task::Signature {
        model,
        signature,
        key,
        ignore,
        allow_unlisted,
        json,
    }) = args.task
    {
        let signature = signature.unwrap_or_else(|| model.join("model.sig"));
        let key = match key {
            Some(file) => Some(
                std::fs::read_to_string(&file)
                    .with_context(|| format!("no key at {}", file.display()))?,
            ),
            None => None,
        };
        let proof = oms::check(&model, &signature, key.as_deref(), &ignore, allow_unlisted)?;
        if json {
            println!("{}", serde_json::to_string(&proof)?);
        } else {
            println!("{}", proof.headline());
            println!("  {} files are as they were listed", proof.same);
            for (what, names) in [
                ("changed", &proof.changed),
                ("missing", &proof.missing),
                ("not listed", &proof.unlisted),
                ("left out of the check", &proof.left_out),
            ] {
                for name in names {
                    println!("  {what}: {}", name.escape_debug());
                }
            }
        }
        std::process::exit(proof.outcome().code());
    }
    if let Some(Task::Sealed { record, by }) = args.task {
        ensure!(
            record.is_file(),
            "there is no record at {}",
            record.display()
        );
        let (held, broken) = record::check(&record)?;
        match broken {
            None => println!("{held} records, every seal holds."),
            Some(at) => println!("{held} records hold. Record {at} does not match its seal."),
        }
        let found = record::signatures(&record)?;
        for (key, count) in &found.keys {
            println!("{count} signed by {key}");
        }
        if found.unsigned > 0 {
            println!("{} not signed", found.unsigned);
        }
        for at in &found.broken {
            println!("The signature of record {at} does not hold.");
        }
        ensure!(
            broken.is_none() && found.broken.is_empty(),
            "this record was changed after it was made"
        );
        if let Some(by) = by {
            let by = sign::public_key(&by)?;
            let others = found.keys.keys().any(|key| *key != by);
            ensure!(
                !others && found.unsigned == 0 && !found.keys.is_empty(),
                "not every record was signed by that key"
            );
            println!("Every one is signed by the key you gave.");
        }
        return Ok(());
    }
    if let Some(Task::Key) = args.task {
        println!("{}", sign::Key::kept(&shelf.keys())?.public());
        return Ok(());
    }
    if let Some(Task::Origin {
        model,
        against,
        published,
        seed,
        json,
        record,
        claimed,
    }) = args.task
    {
        shelf.fetch_engine(&mut |_| Ok(()))?;
        let llama = Llama::load(&shelf.engine())?;
        let card = match published || shelf::is_file(&model) {
            true => None,
            false => ollama.card(&model).ok(),
        };
        let who = (model.as_str(), card.as_ref());
        let origin = shelf.origin(&llama, who, against.as_deref(), seed, &mut |_| Ok(()))?;
        match json {
            true => println!("{}", serde_json::to_string(&origin)?),
            false => told(&model, &origin),
        }
        if let Some(path) = record {
            let other = against.as_deref().unwrap_or(&model);
            let kept = keep(&shelf, &path, (&model, other), claimed, origin)?;
            // Never among the JSON.
            eprintln!("  recorded, sealed {}", &kept[..16]);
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
    Server::new(args.page, args.evidence, shelf, ollama, args.port).run(&listener);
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
        "How many seconds are in 3 minutes?",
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

#[cfg(test)]
mod tests {
    use super::half;

    /// Turns the bits back into an ordinary number, so what was written can be checked.
    fn whole(bits: u16) -> f32 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = ((bits >> 10) & 0x1f) as i32;
        let mantissa = (bits & 0x3ff) as f32;
        match exponent {
            0 => sign * mantissa / 1024.0 * 2f32.powi(-14),
            0x1f => sign * f32::INFINITY,
            _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
        }
    }

    #[test]
    fn numbers_survive_being_halved() {
        for value in [
            0.0f32, 1.0, -1.0, 0.5, -0.25, 3.2515, -2.6181, 65504.0, 1e-5,
        ] {
            let back = whole(half(value));
            let room = value.abs() * 1e-3 + 1e-7;
            assert!((back - value).abs() <= room, "{value} came back as {back}");
        }
    }

    #[test]
    fn what_is_too_large_or_too_small_is_said_so() {
        assert!(whole(half(1e30)).is_infinite());
        assert_eq!(whole(half(0.0)), 0.0);
        assert_eq!(whole(half(-0.0)), 0.0);
        assert_eq!(whole(half(1e-12)), 0.0);
    }
}
