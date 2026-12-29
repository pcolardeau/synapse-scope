//! Serves the built page from a sub-path, with prepared answers in place of its server.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, ensure};

const FOLDER: &str = "/synapse-scope/";

pub struct Site {
    pub url: String,
}

struct Shared {
    root: PathBuf,
    /// Given in place of a file, by the path after the folder.
    answers: HashMap<&'static str, Vec<u8>>,
}

impl Site {
    /// The page for local models, with prepared answers in place of its server.
    pub fn start_local(answers: HashMap<&'static str, Vec<u8>>) -> Result<Self> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../dist-local/page");
        ensure!(
            root.join("index.html").exists(),
            "the page is not built: run `cargo xtask build-local` first"
        );
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let url = format!("http://{}{FOLDER}", listener.local_addr()?);
        let server = Arc::new(Shared { root, answers });
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let server = server.clone();
                // An error here means the browser hung up, which it does when a test ends.
                std::thread::spawn(move || {
                    let _ = server.answer(stream);
                });
            }
        });
        Ok(Self { url })
    }
}

impl Shared {
    fn answer(&self, mut stream: TcpStream) -> Result<()> {
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut lines = reader.by_ref().lines();
        let request = lines.next().context("nothing was asked")??;
        let mut length = 0;
        loop {
            let line = lines.next().context("the request was cut short")??;
            if line.is_empty() {
                break;
            }
            if let Some(value) = line.to_lowercase().strip_prefix("content-length:") {
                length = value.trim().parse()?;
            }
        }
        // Chrome reports an error if a message is left unread.
        std::io::copy(&mut reader.take(length), &mut std::io::sink())?;
        let path = request.split(' ').nth(1).unwrap_or_default();
        let path = path.split('?').next().unwrap_or_default();
        let file = match path.strip_prefix(FOLDER) {
            Some("") => Some("index.html"),
            file => file.filter(|f| !f.contains("..")),
        };
        let body = file.and_then(|f| match self.answers.get(f) {
            Some(answer) => Some(answer.clone()),
            None => std::fs::read(self.root.join(f)).ok(),
        });
        let Some(body) = body else {
            write!(
                stream,
                "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )?;
            return Ok(());
        };
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            content_type(file.unwrap_or_default()),
            body.len()
        )?;
        stream.write_all(&body)?;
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
