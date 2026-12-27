//! Command-line access to the engine.

mod inspect;
mod map;
mod probe;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use synapse_core::chat::Prompt;
use synapse_core::dims::CONTEXT;
use synapse_core::predict::{REPLY_LIMIT, choose};
use synapse_core::{
    Area, AreaMap, AskMode, Conversation, Model, NeuronGains, Session, Step, Utf8Stream, recording,
};

/// Look inside SmolLM2-135M-Instruct.
#[derive(Parser)]
#[command(name = "synapse", version)]
struct Args {
    /// The model file. `cargo xtask fetch-model` downloads it.
    #[arg(
        long,
        global = true,
        default_value = "models/SmolLM2-135M-Instruct.Q4_1.gguf"
    )]
    model: PathBuf,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Print the model's reply to a message.
    Chat {
        text: String,
        /// Switch off an area's most specialized neurons. Can be given more than once.
        #[arg(long, value_enum)]
        silence: Vec<Topic>,
    },
    /// Save a chat for the page to play back.
    RecordDemo {
        text: String,
        /// How many tokens to keep, counting the message.
        #[arg(long, default_value_t = 60)]
        limit: usize,
        #[arg(long, default_value = "assets/demo.json")]
        out: PathBuf,
    },
    /// Show what happens on each token: strongest neurons, guesses and what drove the word.
    Inspect { text: String },
    /// Measure speed, with and without capturing everything.
    Bench,
    /// Run the probe chats and store how strongly every neuron responded.
    Probe {
        #[arg(long, default_value = "assets/probes.json")]
        probes: PathBuf,
        #[arg(long, default_value = "target/probe")]
        out: PathBuf,
    },
    /// Turn stored responses into an area map, and test it on the chats it has not seen.
    BuildMap {
        #[arg(long, default_value = "target/probe")]
        from: PathBuf,
        /// Not the map the page uses: compare them before replacing that one.
        #[arg(long, default_value = "target/area-map.json")]
        out: PathBuf,
    },
}

/// The areas that can be silenced.
#[derive(Clone, Copy, ValueEnum)]
enum Topic {
    Code,
    Numbers,
    BodyAndNature,
    Places,
    Feelings,
    Stories,
}

impl From<Topic> for Area {
    fn from(topic: Topic) -> Self {
        match topic {
            Topic::Code => Self::Code,
            Topic::Numbers => Self::Numbers,
            Topic::BodyAndNature => Self::BodyAndNature,
            Topic::Places => Self::Places,
            Topic::Feelings => Self::Feelings,
            Topic::Stories => Self::Stories,
        }
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if let Command::BuildMap { from, out } = &args.command {
        return map::build(from, out); // needs no model
    }
    let file = std::fs::read(&args.model)
        .with_context(|| format!("could not read {}", args.model.display()))?;
    let model = Model::from_gguf(file)?;
    match args.command {
        Command::Chat { text, silence } => {
            let silenced: Vec<Area> = silence.into_iter().map(Area::from).collect();
            chat(&model, &text, &silenced)
        }
        Command::Inspect { text } => inspect::inspect(&model, &area_map()?, &text),
        Command::Bench => inspect::bench(&model, &area_map()?),
        Command::Probe { probes, out } => probe::run(&model, &probes, &out),
        Command::BuildMap { from, out } => map::build(&from, &out),
        Command::RecordDemo { text, limit, out } => record(&model, &text, limit, &out),
    }
}

fn area_map() -> Result<AreaMap> {
    Ok(AreaMap::from_json(include_str!(
        "../../../assets/area-map.json"
    ))?)
}

fn record(model: &Model, text: &str, limit: usize, out: &Path) -> Result<()> {
    let map = area_map()?;
    let mut conversation = Conversation::default();
    conversation.ask(model, &map, text, AskMode::Fresh, &[])?;
    let mut frames = Vec::new();
    while frames.len() < limit {
        match conversation.step(model, &map)? {
            Some(Step::Hidden) => {}
            Some(Step::Frame(frame)) => frames.push(*frame),
            Some(Step::Done(_)) | None => break,
        }
    }
    std::fs::write(out, recording::write(&frames)?)
        .with_context(|| format!("could not write {}", out.display()))?;
    let words: String = frames.iter().map(|f| f.text.as_str()).collect();
    println!("{words}");
    eprintln!("[{} tokens in {}]", frames.len(), out.display());
    Ok(())
}

fn chat(model: &Model, text: &str, silenced: &[Area]) -> Result<()> {
    let map = area_map()?;
    let mut session = Session::new();
    session.set_gains(NeuronGains::silencing(&map, silenced));

    let prompt = Prompt::new(model.tokenizer(), text, true)?.ids;
    ensure!(
        prompt.len() + REPLY_LIMIT <= CONTEXT,
        "the message is too long: {} tokens, and {} fit",
        prompt.len(),
        CONTEXT - REPLY_LIMIT
    );
    let start = Instant::now();
    for (i, &id) in prompt.iter().enumerate() {
        session.forward(model, id, i + 1 == prompt.len())?;
    }

    let mut out = std::io::stdout().lock();
    let mut letters = Utf8Stream::default();
    let mut said = Vec::new();
    while said.len() < REPLY_LIMIT
        && let Some(next) = choose(session.logits(), &said)
    {
        let bytes = model.tokenizer().bytes(next).unwrap_or_default();
        write!(out, "{}", letters.push(bytes))?;
        out.flush()?;
        said.push(next);
        session.forward(model, next, true)?;
    }
    writeln!(out)?;

    let speed = session.position() as f64 / start.elapsed().as_secs_f64();
    let limit = if said.len() == REPLY_LIMIT {
        " Stopped at the limit."
    } else {
        ""
    };
    eprintln!("[{} tokens, {speed:.0} a second.{limit}]", said.len());
    Ok(())
}
