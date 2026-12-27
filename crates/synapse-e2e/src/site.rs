//! Serves `dist/` from a sub-path, as GitHub Pages does.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use anyhow::{Context, Result, ensure};

const FOLDER: &str = "/synapse-scope/";

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Fault {
    Missing,
    /// One byte is different.
    Damaged,
    /// Ends early.
    CutShort,
    /// About 2 MB a second.
    Slow,
}

pub struct Site {
    pub url: String,
    shared: Arc<Shared>,
}

struct Shared {
    root: PathBuf,
    faults: Mutex<HashMap<String, Fault>>,
    requests: Mutex<Vec<String>>,
}

impl Site {
    pub fn start() -> Result<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist");
        ensure!(
            root.join("index.html").exists() && root.join("model/model.json").exists(),
            "the page is not built: run `cargo xtask dist` first"
        );
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}{FOLDER}", listener.local_addr()?);
        let shared = Arc::new(Shared {
            root,
            faults: Mutex::default(),
            requests: Mutex::default(),
        });
        let server = shared.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let server = server.clone();
                // An error here means the browser hung up, which some tests cause.
                std::thread::spawn(move || {
                    let _ = server.answer(stream);
                });
            }
        });
        Ok(Self { url, shared })
    }

    /// Breaks one file, given by its name, or mends it.
    pub fn set_fault(&self, file: &str, fault: Option<Fault>) {
        let mut faults = lock(&self.shared.faults);
        match fault {
            Some(fault) => faults.insert(file.into(), fault),
            None => faults.remove(file),
        };
    }

    /// Everything asked for since the last call.
    pub fn take_requests(&self) -> Vec<String> {
        std::mem::take(&mut lock(&self.shared.requests))
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn answer(&self, mut stream: TcpStream) -> Result<()> {
        let mut lines = BufReader::new(stream.try_clone()?).lines();
        let request = lines.next().context("nothing was asked")??;
        while !lines
            .next()
            .context("the request was cut short")??
            .is_empty()
        {}
        let path = request.split(' ').nth(1).unwrap_or_default();
        lock(&self.requests).push(path.into());

        let path = path.split('?').next().unwrap_or_default();
        let file = match path.strip_prefix(FOLDER) {
            Some("") => Some("index.html"),
            file => file.filter(|f| !f.contains("..")),
        };
        let name = path.rsplit('/').next().unwrap_or_default();
        let fault = lock(&self.faults).get(name).copied();
        let body = file.and_then(|f| std::fs::read(self.root.join(f)).ok());
        let Some(mut body) = body.filter(|_| fault != Some(Fault::Missing)) else {
            write!(
                stream,
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )?;
            return Ok(());
        };
        match fault {
            Some(Fault::Damaged) => {
                let middle = body.len() / 2;
                body[middle] ^= 1;
            }
            Some(Fault::CutShort) => body.truncate(body.len() / 2),
            _ => {}
        }
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            content_type(file.unwrap_or_default()),
            body.len()
        )?;
        for chunk in body.chunks(1 << 18) {
            stream.write_all(chunk)?;
            if fault == Some(Fault::Slow) {
                std::thread::sleep(Duration::from_millis(125));
            }
        }
        Ok(())
    }
}

fn content_type(file: &str) -> &'static str {
    match file.rsplit('.').next() {
        Some("html") => "text/html; charset=utf-8",
        Some("js") => "text/javascript",
        Some("css") => "text/css",
        Some("wasm") => "application/wasm",
        Some("json") => "application/json",
        Some("svg") => "image/svg+xml",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    }
}
