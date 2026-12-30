//! What this needs from Ollama.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::Deserialize;
use serde_json::{Value, json};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::around::{Layout, Packed, messages, told_settings};
use crate::replay::CONTEXT;

#[derive(Clone)]
pub struct Ollama {
    address: String,
    agent: ureq::Agent,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Tag {
    pub name: String,
    pub size: u64,
    /// Changes when the model does.
    pub digest: String,
    pub details: Details,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Details {
    #[serde(default)]
    pub parameter_size: String,
    #[serde(default)]
    pub quantization_level: String,
}

/// More about one model.
pub struct Card {
    /// The checksum of its file of weights, taken from the name of that file.
    pub file: String,
    /// Where that file is.
    pub path: PathBuf,
    /// Further files that it runs with, such as one for reading pictures, and what each is.
    pub parts: Vec<(&'static str, PathBuf)>,
    /// What Ollama adds to the weights. The further files are not in it yet.
    pub packed: Packed,
    /// It thinks before it answers, unless told not to.
    pub thinks: bool,
    pub chats: bool,
    /// Instructions that the maker packed with it. Ollama puts them before every chat.
    pub system: Option<String>,
    /// How it is built: the design, the number of layers, and their width.
    pub build: (String, u64, u64),
}

/// A token that Ollama wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct Written {
    pub piece: Vec<u8>,
    pub chance: f32,
    /// The likeliest tokens in its place.
    pub next: Vec<(String, f32)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Said {
    Token(Written),
    Done { speed: f32, cut: bool },
}

pub struct Wish {
    pub model: String,
    /// Exactly what the model reads.
    pub prompt: String,
    pub most: usize,
    /// Set to get the same reply every time. Otherwise the model's own settings hold.
    pub seed: Option<usize>,
}

pub fn agent() -> ureq::Agent {
    let tls = TlsConfig::builder()
        .provider(TlsProvider::NativeTls)
        .root_certs(RootCerts::PlatformVerifier)
        .build();
    ureq::Agent::config_builder()
        .tls_config(tls)
        .timeout_connect(Some(Duration::from_secs(10)))
        .http_status_as_error(false)
        .build()
        .into()
}

/// What the further files of a model are for.
pub const PICTURES: &str = "the file for pictures and sound";
pub const ADAPTER: &str = "an adapter, which changes the weights as they run";

/// The checksum in the name of one of Ollama's files.
pub fn checksum_in(path: &str) -> Option<&str> {
    let end = path.rsplit_once("sha256")?.1.trim_start_matches([':', '-']);
    (end.len() == 64 && end.bytes().all(|b| b.is_ascii_hexdigit())).then_some(end)
}

/// The orders in Ollama's recipe that name a file. Skips what is quoted, because the packed
/// instructions or a license could hold a line that looks like one.
fn orders(recipe: &str) -> Vec<(&str, String)> {
    let mut found = Vec::new();
    let mut lines = recipe.lines();
    while let Some(line) = lines.next() {
        let Some((order, value)) = line.split_once(' ') else {
            continue;
        };
        if matches!(order, "FROM" | "ADAPTER") {
            found.push((order, value.trim().trim_matches('"').to_string()));
            continue;
        }
        let is_order = !order.is_empty() && order.bytes().all(|b| b.is_ascii_uppercase());
        let Some(at) = value.find('"').filter(|_| is_order) else {
            continue;
        };
        let end = match value[at..].starts_with("\"\"\"") {
            true => "\"\"\"",
            false => "\"",
        };
        let mut rest = &value[at + end.len()..];
        while !rest.trim_end().ends_with(end) {
            let Some(next) = lines.next() else { break };
            rest = next;
        }
    }
    found
}

/// What Ollama says it adds to the weights.
fn packed(reply: &Value) -> Packed {
    let text = |name: &str| reply[name].as_str().unwrap_or_default().to_string();
    Packed {
        layout: match reply["template_source"].as_str() {
            Some("gguf_chat_template") => Layout::Weights,
            Some("renderer_parser") => Layout::Built,
            // Older versions do not say where it is from.
            _ if text("template").is_empty() => Layout::Unknown,
            _ => Layout::Template(text("template")),
        },
        renderer: text("renderer"),
        parser: text("parser"),
        system: text("system"),
        settings: told_settings(&text("parameters")),
        messages: messages(&reply["messages"]),
        parts: Default::default(),
    }
}

impl Ollama {
    pub fn new(address: &str) -> Self {
        let address = address.trim_end_matches('/');
        let address = match address.contains("://") {
            true => address.into(),
            false => format!("http://{address}"),
        };
        Self {
            address,
            agent: agent(),
        }
    }

    fn ask(&self, path: &str, body: Option<Value>) -> Result<impl std::io::Read + use<>> {
        let url = format!("{}{path}", self.address);
        let sent = match body {
            Some(body) => self
                .agent
                .post(&url)
                .content_type("application/json")
                .send(body.to_string()),
            None => self.agent.get(&url).call(),
        };
        let response = sent.with_context(|| {
            format!("Ollama does not answer at {}. Start it first", self.address)
        })?;
        let status = response.status();
        let mut reader = response.into_body().into_reader();
        if !status.is_success() {
            let reply: Value = serde_json::from_reader(&mut reader).unwrap_or_default();
            let reason = reply["error"].as_str().unwrap_or("no reason given");
            bail!("Ollama refused ({}): {reason}", status.as_u16());
        }
        Ok(reader)
    }

    pub fn models(&self) -> Result<Vec<Tag>> {
        #[derive(Deserialize)]
        struct Tags {
            models: Vec<Tag>,
        }
        let tags: Tags = serde_json::from_reader(self.ask("/api/tags", None)?)?;
        Ok(tags.models)
    }

    pub fn card(&self, model: &str) -> Result<Card> {
        let reply = self.ask("/api/show", Some(json!({ "model": model })))?;
        let reply: Value = serde_json::from_reader(reply)?;
        let recipe = reply["modelfile"].as_str().unwrap_or_default();
        let mut files = orders(recipe).into_iter();
        let weights = (files.by_ref().find(|(order, _)| *order == "FROM"))
            .map(|(_, path)| path)
            .context("Ollama did not say which file it uses")?;
        // The path ends with the checksum.
        let file = checksum_in(&weights).context("Ollama did not say which file it uses")?;
        let parts = files.filter_map(|(order, path)| match order {
            "FROM" => Some((PICTURES, path.into())),
            "ADAPTER" => Some((ADAPTER, path.into())),
            _ => None,
        });
        let can = |what: &str| {
            let list = reply["capabilities"].as_array();
            list.is_some_and(|l| l.iter().any(|c| c == what))
        };
        let about = &reply["model_info"];
        let design = about["general.architecture"].as_str().unwrap_or_default();
        let number = |what| about[format!("{design}.{what}")].as_u64().unwrap_or(0);
        let system = reply["system"].as_str().map(str::trim);
        Ok(Card {
            system: system.filter(|s| !s.is_empty()).map(String::from),
            build: (
                design.into(),
                number("block_count"),
                number("embedding_length"),
            ),
            file: file.into(),
            parts: parts.collect(),
            packed: packed(&reply),
            path: weights.into(),
            thinks: can("thinking"),
            chats: can("completion"),
        })
    }

    /// Has a model carry on a text, and hands over each token. Stops early if `hear` returns
    /// `false`.
    pub fn write(&self, wish: &Wish, mut hear: impl FnMut(Said) -> bool) -> Result<()> {
        let mut options = json!({ "num_ctx": CONTEXT, "num_predict": wish.most });
        if let Some(seed) = wish.seed {
            options["seed"] = json!(seed);
            options["temperature"] = json!(0.7);
        }
        let body = json!({
            "model": wish.model,
            "prompt": wish.prompt,
            "raw": true,
            "stream": true,
            "logprobs": true,
            "top_logprobs": 5,
            "options": options,
        });
        for line in BufReader::new(self.ask("/api/generate", Some(body))?).lines() {
            for said in parse(&line.context("Ollama stopped answering")?)? {
                let done = matches!(said, Said::Done { .. });
                if !hear(said) || done {
                    return Ok(());
                }
            }
        }
        bail!("Ollama stopped in the middle of its reply")
    }
}

#[derive(Deserialize)]
struct Line {
    error: Option<String>,
    #[serde(default)]
    done: bool,
    done_reason: Option<String>,
    #[serde(default)]
    logprobs: Vec<Chance>,
    #[serde(default)]
    eval_count: f64,
    #[serde(default)]
    eval_duration: f64,
}

#[derive(Deserialize)]
struct Chance {
    token: String,
    logprob: f32,
    bytes: Option<Vec<u8>>,
    #[serde(default)]
    top_logprobs: Vec<Chance>,
}

fn parse(line: &str) -> Result<Vec<Said>> {
    let line: Line = serde_json::from_str(line).context("Ollama sent something unexpected")?;
    if let Some(error) = line.error {
        bail!("Ollama failed: {error}");
    }
    let tokens = line.logprobs.into_iter().map(|c| {
        let next = c.top_logprobs.into_iter();
        Said::Token(Written {
            piece: c.bytes.unwrap_or_else(|| c.token.into_bytes()),
            chance: c.logprob.exp(),
            next: next.map(|t| (t.token, t.logprob.exp())).collect(),
        })
    });
    let mut said: Vec<Said> = tokens.collect();
    if line.done {
        said.push(Said::Done {
            speed: (line.eval_count / (line.eval_duration / 1e9).max(1e-9)) as f32,
            cut: line.done_reason.as_deref() == Some("length"),
        });
    }
    Ok(said)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_real_orders_name_a_file() {
        let recipe = "# FROM a:1b\nFROM C:\\m\\blobs\\sha256-aa\nFROM /m/blobs/sha256-bb\n\
            TEMPLATE {{ .Prompt }}\nSYSTEM \"\"\"Hello\nADAPTER /m/fake\n\"\"\"\n\
            ADAPTER /m/real\nPARAMETER stop \"<|end|>\"\nLICENSE \"One\nFROM /m/fake\nTwo\"\n";
        let found: Vec<(&str, String)> = orders(recipe);
        let expected = [
            ("FROM", "C:\\m\\blobs\\sha256-aa"),
            ("FROM", "/m/blobs/sha256-bb"),
            ("ADAPTER", "/m/real"),
        ];
        assert_eq!(found, expected.map(|(o, p)| (o, p.to_string())));
        let sum = "ab".repeat(32);
        let name = format!("E:\\models\\blobs\\sha256-{sum}");
        assert_eq!(checksum_in(&name), Some(sum.as_str()));
        assert_eq!(checksum_in("E:\\models\\sha256-short"), None);
    }

    #[test]
    fn a_reply_is_understood() {
        let line = r#"{"response":"12","done":false,"logprobs":[{"token":"12","logprob":0.0,"bytes":[49,50],"top_logprobs":[{"token":"12","logprob":0.0,"bytes":[49,50]}]}]}"#;
        let expected = Said::Token(Written {
            piece: b"12".to_vec(),
            chance: 1.0,
            next: vec![("12".into(), 1.0)],
        });
        assert_eq!(parse(line).unwrap(), [expected]);
        let line = r#"{"response":"","done":true,"done_reason":"length","eval_count":20,"eval_duration":500000000}"#;
        let expected = Said::Done {
            speed: 40.0,
            cut: true,
        };
        assert_eq!(parse(line).unwrap(), [expected]);
        assert!(parse(r#"{"error":"no memory"}"#).is_err());
        assert!(parse("?").is_err());
    }
}
