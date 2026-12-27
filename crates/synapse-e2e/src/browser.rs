//! A small WebDriver client. `CHROMEDRIVER` and `CHROME` say where the programs are.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};

/// A running chromedriver, which several browsers can share.
pub struct Driver {
    process: Child,
    url: String,
    /// Browser profiles, removed when done.
    profiles: PathBuf,
}

#[derive(Default)]
pub struct Options<'a> {
    pub size: Option<(u32, u32)>,
    pub arguments: &'a [&'a str],
    /// A script to run in the page before its own.
    pub before: Option<&'a str>,
}

pub struct Browser {
    session: String,
}

impl Driver {
    pub fn start() -> Result<Self> {
        let program = std::env::var("CHROMEDRIVER").unwrap_or("chromedriver".into());
        let profiles = std::env::temp_dir().join(format!("synapse-e2e-{}", std::process::id()));
        std::fs::create_dir_all(&profiles)?;
        let mut process = Command::new(&program)
            .arg("--port=0")
            .env("LOCALAPPDATA", &profiles)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("could not start {program}: set CHROMEDRIVER"))?;
        let output = process
            .stdout
            .take()
            .context("chromedriver has no output")?;
        let mut lines = BufReader::new(output).lines();
        let port = loop {
            let line = lines.next().context("chromedriver ended early")??;
            if let Some((_, port)) = line.split_once("started successfully on port ") {
                break port.trim_end_matches('.').to_string();
            }
        };
        std::thread::spawn(move || lines.for_each(drop));
        Ok(Self {
            process,
            url: format!("http://127.0.0.1:{port}"),
            profiles,
        })
    }

    pub fn open(&self, name: &str, page: &str, options: &Options) -> Result<Browser> {
        let (width, height) = options.size.unwrap_or((1280, 900));
        let mut arguments = vec![
            "--headless=new".to_string(),
            "--no-first-run".into(),
            "--disable-crash-reporter".into(),
            // Without a graphics card, as on a build server, WebGL runs in software.
            "--enable-unsafe-swiftshader".into(),
            format!("--window-size={width},{height}"),
            format!("--user-data-dir={}", self.profiles.join(name).display()),
        ];
        arguments.extend(options.arguments.iter().map(|a| a.to_string()));
        let mut chrome = json!({ "args": arguments });
        if let Ok(binary) = std::env::var("CHROME") {
            chrome["binary"] = binary.into();
        }
        let session = call(
            "POST",
            &format!("{}/session", self.url),
            &json!({ "capabilities": { "alwaysMatch": {
                "browserName": "chrome",
                "goog:chromeOptions": chrome,
                "goog:loggingPrefs": { "browser": "ALL" },
            } } }),
        )?;
        let id = session["sessionId"].as_str().context("no session")?;
        let browser = Browser {
            session: format!("{}/session/{id}", self.url),
        };
        // The window has a smallest size, so narrow screens are emulated.
        browser.devtools(
            "Emulation.setDeviceMetricsOverride",
            json!({ "width": width, "height": height, "deviceScaleFactor": 1, "mobile": width < 600 }),
        )?;
        if let Some(source) = options.before {
            browser.devtools(
                "Page.addScriptToEvaluateOnNewDocument",
                json!({ "source": source }),
            )?;
        }
        browser.visit(page)?;
        Ok(browser)
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
        // Chrome can hold on to a file for a moment. What is left is only a temporary profile.
        let _ = std::fs::remove_dir_all(&self.profiles);
    }
}

impl Browser {
    fn post(&self, command: &str, body: &Value) -> Result<Value> {
        call("POST", &format!("{}/{command}", self.session), body)
    }

    fn devtools(&self, command: &str, parameters: Value) -> Result<Value> {
        self.post(
            "goog/cdp/execute",
            &json!({ "cmd": command, "params": parameters }),
        )
    }

    fn visit(&self, page: &str) -> Result<()> {
        // Chrome's own start page can replace the first visit.
        for _ in 0..20 {
            self.post("url", &json!({ "url": page }))?;
            std::thread::sleep(Duration::from_millis(200));
            if self.eval("location.href")? == page {
                return Ok(());
            }
        }
        bail!("the browser never opened {page}")
    }

    /// The value of a JavaScript expression.
    pub fn eval(&self, expression: &str) -> Result<Value> {
        let script = format!("return ({expression})");
        self.post("execute/sync", &json!({ "script": script, "args": [] }))
    }

    pub fn text(&self, selector: &str) -> Result<String> {
        let selector = json!(selector);
        let value = self.eval(&format!("document.querySelector({selector})?.textContent"))?;
        let text = value
            .as_str()
            .with_context(|| format!("there is no {selector}"))?;
        Ok(text.into())
    }

    /// Waits for an expression to become true.
    #[track_caller]
    pub fn wait(&self, expression: &str, limit: Duration) -> Result<()> {
        let caller = std::panic::Location::caller();
        let start = Instant::now();
        while self.eval(expression)? != true {
            if start.elapsed() > limit {
                let status = self.text("#status").unwrap_or_default();
                let log = self.text("#log").unwrap_or_default();
                bail!("{caller}: never true: {expression}\n  status: {status}\n  log: {log}");
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Ok(())
    }

    fn element(&self, selector: &str) -> Result<String> {
        let found = self.post(
            "element",
            &json!({ "using": "css selector", "value": selector }),
        )?;
        let id = found.as_object().and_then(|o| o.values().next()?.as_str());
        Ok(id
            .with_context(|| format!("there is no {selector}"))?
            .into())
    }

    /// A real mouse click in the middle of an element.
    pub fn click(&self, selector: &str) -> Result<()> {
        let id = self.element(selector)?;
        self.post(&format!("element/{id}/click"), &json!({}))
            .with_context(|| format!("clicking {selector}"))?;
        Ok(())
    }

    /// Real key presses. `\u{E014}` and similar are the special keys of the WebDriver standard.
    pub fn press(&self, selector: &str, keys: &str) -> Result<()> {
        let id = self.element(selector)?;
        self.post(&format!("element/{id}/value"), &json!({ "text": keys }))
            .with_context(|| format!("typing in {selector}"))?;
        Ok(())
    }

    /// Replaces the text in the message box and sends it. Set directly, because WebDriver cannot
    /// type emoji.
    pub fn send(&self, message: &str) -> Result<()> {
        let message = json!(message);
        self.eval(&format!(
            "(() => {{ const box = document.querySelector('#msg'); box.value = {message}; box.dispatchEvent(new Event('input', {{ bubbles: true }})); return true }})()"
        ))?;
        self.click("#send")
    }

    /// Errors and warnings from the console since the last call.
    pub fn problems(&self) -> Result<Vec<String>> {
        let entries = self.post("se/log", &json!({ "type": "browser" }))?;
        let entries = entries.as_array().cloned().unwrap_or_default();
        Ok(entries
            .iter()
            .filter(|e| e["level"] == "SEVERE" || e["level"] == "WARNING")
            .map(|e| e["message"].as_str().unwrap_or_default().to_string())
            // Chrome's own advice about speed, which it gives where there is no graphics card.
            .filter(|m| !m.contains("GL Driver Message (OpenGL, Performance"))
            .collect())
    }

    /// The whole page as a PNG, in base64.
    pub fn screenshot(&self) -> Result<String> {
        let image = self.devtools(
            "Page.captureScreenshot",
            json!({ "captureBeyondViewport": true }),
        )?;
        Ok(image["data"].as_str().unwrap_or_default().into())
    }
}

impl Drop for Browser {
    fn drop(&mut self) {
        let _ = call("DELETE", &self.session, &Value::Null);
    }
}

fn call(method: &str, url: &str, body: &Value) -> Result<Value> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(180)))
        .build()
        .into();
    let mut response = match method {
        "DELETE" => agent.delete(url).call()?,
        _ => agent
            .post(url)
            .header("Content-Type", "application/json")
            .send(body.to_string())?,
    };
    let text = response.body_mut().read_to_string()?;
    let mut answer: Value = serde_json::from_str(&text)?;
    let value = answer["value"].take();
    if let Some(error) = value["error"].as_str() {
        bail!("{error}: {}", value["message"].as_str().unwrap_or_default());
    }
    Ok(value)
}
