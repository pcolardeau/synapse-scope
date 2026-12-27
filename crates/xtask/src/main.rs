//! Project tasks: `cargo xtask <task>`.

mod model;
mod page;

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
    /// Cut the model into the parts that the page downloads.
    SplitModel,
    /// Put the model parts and the script hashes into a built page. Trunk runs this by itself.
    FinishPage { site: Option<PathBuf> },
    /// Fetch and split the model, and build the page with it, ready to publish.
    Dist {
        /// The address the page will have, such as /synapse-scope/. The default works anywhere.
        #[arg(long, default_value = "./")]
        public_url: String,
    },
    /// Test the built page in Chrome. Set CHROMEDRIVER, and CHROME if it is not found.
    BrowserTest,
}

fn main() -> Result<()> {
    match Args::parse().task {
        Task::FetchModel => model::fetch(),
        Task::SplitModel => model::split(),
        Task::FinishPage { site } => {
            let site = site.or_else(|| std::env::var_os("TRUNK_STAGING_DIR").map(PathBuf::from));
            let site = site.context("say where the page is")?;
            page::allow_scripts(&site.join("index.html"))?;
            model::place(&site)
        }
        Task::Dist { public_url } => dist(&public_url),
        Task::BrowserTest => {
            let mut tests = Command::new("cargo");
            tests.args(["test", "--package", "synapse-e2e", "--", "--ignored"]);
            ensure!(tests.status()?.success(), "a browser test failed");
            Ok(())
        }
    }
}

fn dist(public_url: &str) -> Result<()> {
    model::fetch()?;
    model::split()?;
    let web = Path::new(env!("CARGO_MANIFEST_DIR")).join("../synapse-web");
    let status = Command::new("trunk")
        .args(["build", "--release", "--locked", "--public-url", public_url])
        .current_dir(web)
        .status()
        .context("could not run Trunk: `cargo install --locked trunk`")?;
    ensure!(status.success(), "the page did not build");
    Ok(())
}
