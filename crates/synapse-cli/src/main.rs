//! Command-line access to the engine. Commands arrive with milestone 2.

use clap::Parser;
use synapse_core::dims;

/// Look inside SmolLM2-135M-Instruct.
#[derive(Parser)]
#[command(name = "synapse", version)]
struct Args {}

fn main() {
    Args::parse();
    println!(
        "{} neurons and {} attention heads. No commands yet.",
        dims::ALL_NEURONS,
        dims::ALL_HEADS
    );
}
