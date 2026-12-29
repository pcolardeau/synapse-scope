//! Project tasks: `cargo xtask <task>`.

mod model;
mod page;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, ensure};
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
    /// Put the script hashes into the built page. Trunk runs this by itself.
    FinishPage { site: Option<PathBuf> },
    /// Build the program and its page into dist-local/.
    BuildLocal,
    /// Test the built page in Chrome. Set CHROMEDRIVER, and CHROME if it is not found.
    BrowserTest,
    /// Run what CI runs, one step at a time, and stop at the first failure. Run it before pushing.
    ///
    /// Leaves out only the engine's own tests in Chrome, which need wasm-bindgen's test runner.
    Check,
}

fn main() -> Result<()> {
    match Args::parse().task {
        Task::FetchModel => model::fetch(),
        Task::FinishPage { site } => {
            let site = site.or_else(|| std::env::var_os("TRUNK_STAGING_DIR").map(PathBuf::from));
            let site = site.context("say where the page is")?;
            page::allow_scripts(&site.join("index.html"))
        }
        Task::BuildLocal => build_local(),
        Task::BrowserTest => browser_test(),
        Task::Check => check(),
    }
}

fn browser_test() -> Result<()> {
    let mut tests = Command::new("cargo");
    tests.args(["test", "--package", "synapse-e2e", "--", "--ignored"]);
    ensure!(tests.status()?.success(), "a browser test failed");
    Ok(())
}

/// The commands of .github/workflows/ci.yml. Change the two together.
fn check() -> Result<()> {
    let cargo = |line: &str| -> Result<()> {
        println!("\n== cargo {line}");
        let status = Command::new("cargo").args(line.split(' ')).status()?;
        ensure!(status.success(), "failed: cargo {line}");
        Ok(())
    };
    cargo("fmt --all --check")?;
    cargo("clippy --locked --workspace --all-targets -- -D warnings")?;
    cargo(
        "clippy --locked --target wasm32-unknown-unknown -p synapse-core -p synapse-protocol \
         -p synapse-local-web -- -D warnings",
    )?;
    model::fetch()?;
    cargo("test --locked --workspace")?;
    // The browser test does not build the page, and an old page fails it or, worse, passes it.
    println!("\n== the page");
    build_local()?;
    println!("\n== the page in Chrome");
    browser_test()?;
    println!("\nEverything passed.");
    Ok(())
}

fn build_local() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let run = |program: &str, folder: &Path, args: &[&str]| -> Result<()> {
        let mut command = Command::new(program);
        let status = command.args(args).current_dir(folder).status();
        let status = status.with_context(|| format!("could not run {program}"))?;
        ensure!(status.success(), "{program} failed");
        Ok(())
    };
    let page = root.join("crates/synapse-local-web");
    run("trunk", &page, &["build", "--release", "--locked"])?;
    let args = [
        "build",
        "--release",
        "--locked",
        "--package",
        "synapse-local",
    ];
    run("cargo", &root, &args)?;
    let program = format!("synapse-local{}", std::env::consts::EXE_SUFFIX);
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or(root.join("target"), PathBuf::from);
    let from = target.join("release").join(&program);
    fs::copy(&from, root.join("dist-local").join(&program))
        .context("could not replace the program. Is it still running?")?;
    println!("Start it with \"Synapse Scope.cmd\", or dist-local/{program} from this folder.");
    Ok(())
}
