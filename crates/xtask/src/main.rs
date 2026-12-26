//! Project tasks: `cargo xtask <task>`.

mod model;

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "cargo xtask")]
struct Args {
    #[command(subcommand)]
    task: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Download the model to models/ and verify it. Does nothing if a valid copy is there.
    FetchModel,
}

fn main() -> anyhow::Result<()> {
    match Args::parse().task {
        Task::FetchModel => model::fetch(),
    }
}
