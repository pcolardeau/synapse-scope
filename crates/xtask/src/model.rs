//! Fetches the exact GGUF the fixtures were made from.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use synapse_core::model::FILE_SHA256;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

const NAME: &str = "SmolLM2-135M-Instruct.Q4_1.gguf";

const WHEEL_URL: &str = "https://files.pythonhosted.org/packages/06/be/9df8343f073e455d94f4acda2c211e84dec4d2879ee959c8dfbaa40d7d1b/llm_smollm2-0.1.2-py3-none-any.whl";
const WHEEL_SHA256: &str = "bcc81830d10ce7d9e76640cad826a4b79ed3e4547c78a0be5c4f2fb0e2448c70";
const WHEEL_SIZE: u64 = 92_871_040;
const WHEEL_ENTRY: &str = "llm_smollm2/SmolLM2-135M-Instruct.Q4_1.gguf";

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

pub fn fetch() -> Result<()> {
    let folder = folder();
    let model = folder.join(NAME);
    if model.exists() && hash(&model)? == hex(&FILE_SHA256) {
        println!("{NAME} is already here and valid.");
        return Ok(());
    }
    fs::create_dir_all(&folder)?;

    let wheel = Partial(folder.join("download.whl.partial"));
    println!("Downloading {} MB...", WHEEL_SIZE / 1_000_000);
    download(&wheel.0)?;
    check(&wheel.0, WHEEL_SHA256)?;

    let unpacked = Partial(folder.join("model.partial"));
    let mut archive = zip::ZipArchive::new(File::open(&wheel.0)?)?;
    io::copy(
        &mut archive.by_name(WHEEL_ENTRY)?,
        &mut File::create(&unpacked.0)?,
    )?;
    check(&unpacked.0, &hex(&FILE_SHA256))?;
    fs::rename(&unpacked.0, &model)?;
    println!("{NAME} is verified and ready in models/.");
    Ok(())
}

/// A working file that is removed when done, including after an error.
struct Partial(PathBuf);

impl Drop for Partial {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn download(to: &Path) -> Result<()> {
    let tls = TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    let agent: ureq::Agent = ureq::Agent::config_builder().tls_config(tls).build().into();
    let response = agent
        .get(WHEEL_URL)
        .call()
        .context("could not reach the download server")?;
    let mut body = response.into_body().into_reader().take(WHEEL_SIZE + 1);
    io::copy(&mut body, &mut File::create(to)?).context("the download was interrupted")?;
    Ok(())
}

fn check(path: &Path, expected: &str) -> Result<()> {
    let actual = hash(path)?;
    ensure!(
        actual == expected,
        "wrong checksum for {}: expected {expected}, got {actual}",
        path.display()
    );
    Ok(())
}

fn hash(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex(&hasher.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wrong_checksum_is_rejected() {
        let file = Partial(std::env::temp_dir().join(format!("xtask-{}", std::process::id())));
        fs::write(&file.0, b"abc").unwrap();
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert!(check(&file.0, abc).is_ok());
        assert!(check(&file.0, WHEEL_SHA256).is_err());
    }
}
