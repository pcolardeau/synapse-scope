//! Serves the page and its updates, to this computer only.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use synapse_protocol::local::{
    self, Again, Ask, Compare, GuardAsk, GuardInfo, LIKELIEST, ModelInfo, Readiness, Swapped,
    Through, Update,
};

use crate::certainty;
use crate::chat::{Session, anatomy};
use crate::guard;
use crate::lens;
use crate::lesson;
use crate::llama::Llama;
use crate::ollama::{Ollama, Tag};
use crate::profile;
use crate::record;
use crate::scan;
use crate::shelf::Shelf;
use crate::swap;

const LONGEST_BODY: usize = 1 << 20;

pub struct Server {
    page: PathBuf,
    /// The folder of sealed records the evidence panel reads. Never written to from here.
    evidence: PathBuf,
    shelf: Shelf,
    ollama: Ollama,
    port: u16,
    /// One thing at a time: there is one processor to share.
    session: Mutex<Option<Session>>,
    llama: Mutex<Option<Arc<Llama>>>,
}

#[derive(Deserialize)]
struct Choice {
    model: String,
}

impl Server {
    pub fn new(page: PathBuf, evidence: PathBuf, shelf: Shelf, ollama: Ollama, port: u16) -> Self {
        Self {
            page,
            evidence,
            shelf,
            ollama,
            port,
            session: Mutex::new(None),
            llama: Mutex::new(None),
        }
    }

    pub fn run(self, listener: &TcpListener) {
        let server = Arc::new(self);
        for stream in listener.incoming().flatten() {
            let server = server.clone();
            // An error here means that the browser hung up.
            std::thread::spawn(move || {
                let _ = server.answer(&stream);
            });
        }
    }

    fn answer(&self, stream: &TcpStream) -> Result<()> {
        stream.set_nodelay(true)?;
        let mut reader = BufReader::new(stream);
        let request = Request::read(&mut reader)?;
        // Other websites must not reach this through the browser.
        if !self.is_own(&request) {
            return reply(stream, "403 Forbidden", "text/plain", b"not allowed");
        }
        match (request.method.as_str(), request.path.as_str()) {
            ("GET", "/api/evidence") => match record::summary(&self.evidence) {
                Ok(evidence) => {
                    let body = serde_json::to_vec(&evidence)?;
                    reply(stream, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    let reason = format!("{error}.");
                    reply(stream, "502 Bad Gateway", "text/plain", reason.as_bytes())
                }
            },
            ("GET", "/api/models") => match self.models() {
                Ok(models) => {
                    let body = serde_json::to_vec(&models)?;
                    reply(stream, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    // The details are for developers. The first line says what to do.
                    let reason = format!("{error}.");
                    reply(stream, "502 Bad Gateway", "text/plain", reason.as_bytes())
                }
            },
            ("POST", path) => {
                let mut out = stream;
                write!(
                    out,
                    "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
                )?;
                let mut tell = |update: Update| -> Result<()> {
                    let bytes = local::write(&update)?;
                    (&mut out).write_all(&bytes)?;
                    Ok(out.flush()?)
                };
                let result = match path {
                    "/api/open" => self.open(&serde_json::from_slice(&request.body)?, &mut tell),
                    "/api/setup" => self.setup(&serde_json::from_slice(&request.body)?, &mut tell),
                    "/api/guard" => self.guard(&serde_json::from_slice(&request.body)?, &mut tell),
                    "/api/swap" => self.swap(&serde_json::from_slice(&request.body)?, &mut tell),
                    "/api/lens" => self.lens(&serde_json::from_slice(&request.body)?, &mut tell),
                    "/api/certainty" => {
                        self.certainty(&serde_json::from_slice(&request.body)?, &mut tell)
                    }
                    "/api/origin" => {
                        self.origin(&serde_json::from_slice(&request.body)?, &mut tell)
                    }
                    "/api/scan" => self.scan(&mut tell),
                    "/api/behaviour" => {
                        self.behaviour(&serde_json::from_slice(&request.body)?, &mut tell)
                    }
                    "/api/ask" => self.ask(&serde_json::from_slice(&request.body)?, &mut tell),
                    _ => bail!("no such address"),
                };
                match result {
                    Ok(()) => Ok(()),
                    // If the page hung up, this fails as well, and nobody minds.
                    Err(error) => tell(Update::Failed(format!("{error:#}"))),
                }
            }
            ("GET", path) => self.file(stream, path),
            _ => reply(
                stream,
                "405 Method Not Allowed",
                "text/plain",
                b"not allowed",
            ),
        }
    }

    fn is_own(&self, request: &Request) -> bool {
        let hosts = ["127.0.0.1", "localhost"].map(|h| format!("{h}:{}", self.port));
        let own = |host: &str| hosts.iter().any(|h| h == host);
        let origin = request.origin.as_deref();
        own(&request.host) && origin.is_none_or(|o| o.strip_prefix("http://").is_some_and(own))
    }

    fn file(&self, stream: &TcpStream, path: &str) -> Result<()> {
        let path = path.trim_start_matches('/');
        let path = Path::new(if path.is_empty() { "index.html" } else { path });
        let inside = path.components().all(|c| matches!(c, Component::Normal(_)));
        let body = match inside {
            true => std::fs::read(self.page.join(path)).ok(),
            false => None,
        };
        let Some(body) = body else {
            return reply(stream, "404 Not Found", "text/plain", b"not found");
        };
        let kind = match path.extension().and_then(|e| e.to_str()) {
            Some("html") => "text/html; charset=utf-8",
            Some("js") => "text/javascript",
            Some("css") => "text/css",
            Some("wasm") => "application/wasm",
            Some("svg") => "image/svg+xml",
            Some("woff2") => "font/woff2",
            _ => "application/octet-stream",
        };
        reply(stream, "200 OK", kind, &body)
    }

    fn models(&self) -> Result<Vec<ModelInfo>> {
        let info = |tag: Tag| {
            let readiness = self.readiness(&tag);
            ModelInfo {
                readiness: readiness.unwrap_or_else(|e| Readiness::Unsupported(e.to_string())),
                name: tag.name,
                parameters: tag.details.parameter_size,
                quantization: tag.details.quantization_level,
            }
        };
        let mut tags = self.ollama.models()?;
        // The page opens the first one, so the quickest to load goes first.
        tags.sort_by_key(|tag| tag.size);
        Ok(tags.into_iter().map(info).collect())
    }

    fn readiness(&self, tag: &Tag) -> Result<Readiness> {
        if let Ok(lesson) = self.shelf.load(&tag.digest)
            && self.shelf.weights(&lesson.about.file).exists()
        {
            return Ok(Readiness::Ready);
        }
        let card = self.ollama.card(&tag.name)?;
        if !card.chats {
            return Ok(Readiness::Unsupported("it does not chat".into()));
        }
        let here = self.shelf.weights(&card.file).exists();
        Ok(Readiness::NeedsSetup(if here { 0 } else { tag.size }))
    }

    fn setup(&self, choice: &Choice, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        *session = None; // makes room
        let mut said = String::new();
        lesson::learn(
            &self.shelf,
            &self.ollama,
            &choice.model,
            &mut |what, part| {
                if said != what {
                    said = what.into();
                    tell(Update::Status(format!("{what}…")))?;
                }
                tell(Update::Progress(part))
            },
        )?;
        tell(Update::Ready)
    }

    fn llama(&self) -> Result<Arc<Llama>> {
        let mut llama = self.llama.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(llama) = &*llama {
            return Ok(llama.clone());
        }
        let loaded = Arc::new(Llama::load(&self.shelf.engine())?);
        *llama = Some(loaded.clone());
        Ok(loaded)
    }

    /// Shows a model's anatomy, and loads it.
    fn open(&self, choice: &Choice, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let tags = self.ollama.models()?;
        let tag = tags.iter().find(|t| t.name == choice.model);
        let tag = tag.with_context(|| format!("Ollama has no model called {}", choice.model))?;
        let known = self.shelf.load(&tag.digest);
        let lesson = known.with_context(|| format!("{} is not set up", choice.model))?;
        let card = self.ollama.card(&choice.model)?;
        let probe = self.shelf.load_guard(&tag.digest, lesson.usual.len()).ok();
        let probe = probe.filter(|p| p.about.file == lesson.about.file);
        tell(anatomy(&choice.model, &lesson, &card, probe.as_ref()))?;
        if session.as_ref().is_none_or(|s| s.name != choice.model) {
            *session = None; // frees the memory first
            tell(Update::Status(format!("Loading {}…", choice.model)))?;
            let (replay, lesson) = lesson::open(&self.shelf, &self.llama()?, &tag.digest)?;
            let mut fresh = Session::new(choice.model.clone(), replay, lesson)?;
            fresh.guard = probe;
            *session = Some(fresh);
        }
        tell(Update::Ready)
    }

    /// Shows what each layer would have said for one word of the chat.
    fn lens(&self, through: &Through, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let llama = self.llama()?;
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let session = session.as_mut().context("no model is loaded")?;
        tell(Update::Status("Reading that word again…".into()))?;
        let file = {
            let (_, lesson, _) = session.parts();
            self.shelf.weights(&lesson.about.file)
        };
        let lens = lens::Lens::open(&llama, &file)?;
        let (streams, wanted, chance) = session.through(through.at as usize)?;
        tell(Update::Progress(0.5))?;
        let steps = lens.look(&llama, &streams, LIKELIEST, wanted)?;
        let steps = steps
            .into_iter()
            .map(|step| local::Step {
                best: (step.best.into_iter())
                    .map(|(token, chance)| (session.word(token), chance))
                    .collect(),
                // A word that is nowhere in the list is reported as nowhere, not as last.
                wanted: match step.wanted.0 {
                    u32::MAX => (0, 0.0),
                    rank => (rank, step.wanted.1),
                },
            })
            .collect::<Vec<_>>();
        let ours = steps.last().map_or(0.0, |step| step.wanted.1);
        let top = steps.last().and_then(|step| step.best.first().cloned());
        let agrees = top.is_some_and(|(word, _)| word == session.word(wanted));
        tell(Update::Lens(local::Lens {
            word: session.word(wanted),
            steps,
            chance,
            agrees,
            apart: (ours - chance).abs(),
        }))
    }

    /// Asks one question twice over, with one detail swapped.
    fn swap(&self, swapped: &Swapped, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let session = session.as_mut().context("no model is loaded")?;
        tell(Update::Status("Asking it both ways…".into()))?;
        let name = session.name.clone();
        let (replay, lesson, _) = session.parts();
        let found = swap::compare(
            &self.ollama,
            replay,
            lesson,
            &name,
            &swapped.question,
            &swapped.first,
            &swapped.second,
            &mut |part| tell(Update::Progress(part)),
        )?;
        tell(Update::Swap(found))
    }

    /// Asks one question several times over and marks the claims that do not hold.
    fn certainty(&self, again: &Again, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let session = session.as_mut().context("no model is loaded")?;
        tell(Update::Status("Asking it again, and again…".into()))?;
        let name = session.name.clone();
        let (replay, lesson, _) = session.parts();
        let found = certainty::measure(
            &self.ollama,
            replay,
            lesson,
            &name,
            &again.question,
            &mut |part| tell(Update::Progress(part)),
        )?;
        tell(Update::Certainty(found))
    }

    /// Learns the refusal probe, or tests where a refusal comes from.
    fn guard(&self, ask: &GuardAsk, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let Some(question) = ask.question.clone() else {
            let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
            *session = None; // makes room
            drop(session);
            tell(Update::Status(
                "Learning what its refusals look like…".into(),
            ))?;
            let learned = guard::learn(
                &self.shelf,
                &self.ollama,
                &self.llama()?,
                &ask.model,
                &mut |part| tell(Update::Progress(part)),
            )?;
            return tell(Update::Guard(GuardInfo {
                score: learned.about.score,
                declined: learned.about.declined,
                works: learned.about.works(),
            }));
        };
        let packed = self.ollama.card(&ask.model)?.system;
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let session = session.as_mut().context("no model is loaded")?;
        tell(Update::Status("Asking it both ways…".into()))?;
        let name = session.name.clone();
        let (replay, lesson, probe) = session.parts();
        let probe = probe.context("learn the refusal probe first")?.clone();
        let both = guard::source(
            &self.ollama,
            replay,
            lesson,
            &probe,
            &name,
            &question,
            packed.as_deref(),
        )?;
        let [plain, instructed] = both;
        tell(Update::GuardSource { plain, instructed })
    }

    /// Compares a model's weights with a known release. It needs no loaded model.
    fn origin(&self, ask: &Compare, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        tell(Update::Status("Comparing the weights…".into()))?;
        let card = self.ollama.card(&ask.model)?;
        let origin = self.shelf.origin(
            &*self.llama()?,
            (&ask.model, Some(&card)),
            ask.against.as_deref(),
            None,
            &mut |part| tell(Update::Progress(part)),
        )?;
        tell(Update::Origin(Box::new(origin)))
    }

    /// Checks every installed model, and keeps what it found for the next time.
    fn scan(&self, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let count = self.ollama.models()?.len() as u32;
        tell(Update::Status("Checking every model…".into()))?;
        let kept = self.shelf.root().join("scan.json");
        let before = scan::Scan::load(&kept)?;
        let llama = self.llama()?;
        let mut done = 0;
        let found = scan::scan(
            &self.shelf,
            &self.ollama,
            Some(&*llama),
            &[],
            None,
            before.as_ref(),
            &mut |one, _| {
                done += 1;
                tell(Update::Checked(Box::new(one.clone()), count))?;
                tell(Update::Progress(done as f32 / count.max(1) as f32))
            },
        )?;
        found.save(&kept)?;
        tell(Update::Scanned { gone: found.gone })
    }

    /// Asks this model and another the same questions, unless that was done before.
    fn behaviour(&self, ask: &Compare, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let known = ask.against.as_deref();
        let known = known.context("choose another installed model to compare it with")?;
        ensure!(known != ask.model, "a model always acts like itself");
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        *session = None; // makes room
        let llama = self.llama()?;
        let mut half = |model: &str, from: f32| {
            tell(Update::Status(format!("Asking {model}…")))?;
            let report = &mut |part: f32| tell(Update::Progress(from + part * 0.5));
            profile::ready(&self.shelf, &self.ollama, &llama, model, report)
        };
        let (known, other) = (half(known, 0.0)?, half(&ask.model, 0.5)?);
        tell(Update::Behaviour(Box::new(profile::behaviour(
            &known, &other,
        )?)))
    }

    fn ask(&self, ask: &Ask, tell: &mut dyn FnMut(Update) -> Result<()>) -> Result<()> {
        let ready = {
            let session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
            session.as_ref().is_some_and(|s| s.name == ask.model)
        };
        if !ready {
            // The server was started again since the page was opened, or another page changed it.
            let model = ask.model.clone();
            self.open(&Choice { model }, &mut |update| match update {
                Update::Ready | Update::Anatomy { .. } => Ok(()),
                update => tell(update),
            })?;
        }
        let mut session = self.session.lock().unwrap_or_else(PoisonError::into_inner);
        let session = session.as_mut().context("no model is loaded")?;
        ensure!(!ask.text.trim().is_empty(), "the message is empty");
        session.ask(&self.ollama, ask.chat, &ask.text, tell)
    }
}

struct Request {
    method: String,
    path: String,
    host: String,
    origin: Option<String>,
    body: Vec<u8>,
}

impl Request {
    fn read(reader: &mut impl BufRead) -> Result<Self> {
        // Nobody sends more than this before the body.
        let mut head = reader.take(16 << 10);
        let mut line = String::new();
        head.read_line(&mut line)?;
        let mut words = line.split_whitespace();
        let (Some(method), Some(path)) = (words.next(), words.next()) else {
            bail!("not a request");
        };
        let path = path.split(['?', '#']).next().unwrap_or_default();
        let mut request = Self {
            method: method.into(),
            path: path.into(),
            host: String::new(),
            origin: None,
            body: Vec::new(),
        };
        let mut length = 0;
        loop {
            let mut line = String::new();
            ensure!(head.read_line(&mut line)? > 0, "the request ends early");
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            let value = value.trim();
            match name.to_ascii_lowercase().as_str() {
                "host" => request.host = value.into(),
                "origin" => request.origin = Some(value.into()),
                "content-length" => length = value.parse()?,
                _ => {}
            }
        }
        ensure!(length <= LONGEST_BODY, "the request is too long");
        request.body = vec![0; length];
        head.into_inner().read_exact(&mut request.body)?;
        Ok(request)
    }
}

fn reply(mut stream: &TcpStream, status: &str, kind: &str, body: &[u8]) -> Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: {kind}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n",
        body.len()
    )?;
    Ok(stream.write_all(body)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn server() -> Server {
        let nowhere = PathBuf::from("no-such-folder");
        let shelf = Shelf::new(&nowhere);
        Server::new(
            nowhere,
            PathBuf::from("evidence"),
            shelf,
            Ollama::new("127.0.0.1:1"),
            7878,
        )
    }

    #[test]
    fn only_the_page_itself_is_answered() {
        let request = |head: &str| Request::read(&mut head.as_bytes()).unwrap();
        let ask = |host, origin| {
            let head = format!("POST /api/ask HTTP/1.1\r\nHost: {host}\r\n{origin}\r\n");
            server().is_own(&request(&head))
        };
        assert!(ask("127.0.0.1:7878", ""));
        assert!(ask("localhost:7878", "Origin: http://localhost:7878\r\n"));
        assert!(!ask("127.0.0.1:7878", "Origin: https://example.com\r\n"));
        assert!(!ask("example.com:7878", ""));
        assert!(!ask("", ""));
    }

    #[test]
    fn requests_are_read_with_their_body() {
        let text = "POST /a?b HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\n\r\nhi";
        let request = Request::read(&mut text.as_bytes()).unwrap();
        assert_eq!(
            (request.path.as_str(), request.body.as_slice()),
            ("/a", &b"hi"[..])
        );
        let long = "POST /a HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n";
        assert!(Request::read(&mut long.as_bytes()).is_err());
        assert!(Request::read(&mut "".as_bytes()).is_err());
    }
}
