//! The page's end of the server.

use leptos::prelude::*;
use leptos::task::spawn_local;
use serde::Serialize;
use synapse_protocol::local::{Evidence, ModelInfo, Reader};
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::JsFuture;
use web_sys::{AbortController, ReadableStreamDefaultReader, RequestInit, Response};

use crate::viewer::{Request, Viewer};

#[derive(Serialize)]
struct Choice {
    model: String,
}

/// The page's state, and its open request.
#[derive(Clone, Copy)]
pub struct Scope {
    pub viewer: RwSignal<Viewer>,
    open: StoredValue<Option<AbortController>, LocalStorage>,
    /// Counts requests, so that a stopped one is not heard any more.
    count: StoredValue<u32>,
}

impl Scope {
    pub fn new(viewer: Viewer) -> Self {
        Self {
            viewer: RwSignal::new(viewer),
            open: StoredValue::new_local(None),
            count: StoredValue::new(0),
        }
    }

    pub fn read<T>(self, read: impl FnOnce(&Viewer) -> T) -> T {
        self.viewer.with(read)
    }

    pub fn update(self, change: impl FnOnce(&mut Viewer)) {
        self.viewer.update(change);
    }

    /// Changes the state, then does what that calls for.
    pub fn act(self, change: impl FnOnce(&mut Viewer) -> Vec<Request>) {
        for request in self.viewer.try_update(change).unwrap_or_default() {
            match request {
                Request::Open(model) => self.send("api/open", &Choice { model }),
                Request::Setup(model) => self.send("api/setup", &Choice { model }),
                Request::Ask(ask) => self.send("api/ask", &ask),
                Request::Compare(compare) => self.send("api/origin", &compare),
                Request::Scan => self.send("api/scan", &()),
                Request::Behave(compare) => self.send("api/behaviour", &compare),
                Request::Guard(ask) => self.send("api/guard", &ask),
                Request::Rethink(again) => self.send("api/certainty", &again),
                Request::Swap(swapped) => self.send("api/swap", &swapped),
                Request::Through(through) => self.send("api/lens", &through),
                Request::Stop => self.stop(),
                Request::Reload => {
                    let _ = window().location().reload();
                }
            }
        }
    }

    /// The server notices this at its next update.
    fn stop(self) {
        self.count.update_value(|n| *n += 1);
        if let Some(open) = self.open.try_update_value(Option::take).flatten() {
            open.abort();
        }
    }

    fn send(self, path: &'static str, body: &impl Serialize) {
        self.stop();
        let id = self.count.get_value();
        let body = serde_json::to_string(body).unwrap_or_default();
        spawn_local(async move {
            let result = self.listen(id, path, &body).await;
            if self.count.get_value() == id {
                let reason = match result {
                    Ok(()) => "it ended early".into(),
                    Err(error) => describe(&error),
                };
                self.update(|v| v.lost(&reason));
            }
        });
    }

    async fn listen(self, id: u32, path: &str, body: &str) -> Result<(), JsValue> {
        let abort = AbortController::new()?;
        let options = RequestInit::new();
        options.set_method("POST");
        options.set_body(&body.into());
        options.set_signal(Some(&abort.signal()));
        self.open.set_value(Some(abort));
        let sent = window().fetch_with_str_and_init(path, &options);
        let response: Response = JsFuture::from(sent).await?.dyn_into()?;
        let stream = response.body().ok_or("the answer was empty")?;
        let stream: ReadableStreamDefaultReader = stream.get_reader().dyn_into()?;
        let mut reader = Reader::default();
        loop {
            let piece = JsFuture::from(stream.read()).await?;
            if self.count.get_value() != id {
                return Ok(());
            }
            let get = |name: &str| js_sys::Reflect::get(&piece, &name.into());
            if get("done")?.is_truthy() {
                return Ok(());
            }
            let bytes: js_sys::Uint8Array = get("value")?.dyn_into()?;
            reader.add(&bytes.to_vec());
            while let Some(update) = reader.take_next().map_err(|e| e.to_string())? {
                self.act(|v| v.hear(update));
            }
        }
    }
}

pub async fn models() -> Result<Vec<ModelInfo>, String> {
    let get = async {
        let response = JsFuture::from(window().fetch_with_str("api/models")).await?;
        let response: Response = response.dyn_into()?;
        let text = JsFuture::from(response.text()?).await?;
        let text = text.as_string().unwrap_or_default();
        if !response.ok() {
            return Err(text.into());
        }
        serde_json::from_str(&text).map_err(|e| JsValue::from(e.to_string()))
    };
    get.await.map_err(|e: JsValue| describe(&e))
}

pub async fn evidence() -> Result<Evidence, String> {
    let get = async {
        let response = JsFuture::from(window().fetch_with_str("api/evidence")).await?;
        let response: Response = response.dyn_into()?;
        let text = JsFuture::from(response.text()?).await?;
        let text = text.as_string().unwrap_or_default();
        if !response.ok() {
            return Err(text.into());
        }
        serde_json::from_str(&text).map_err(|e| JsValue::from(e.to_string()))
    };
    get.await.map_err(|e: JsValue| describe(&e))
}

fn describe(error: &JsValue) -> String {
    let message = error.dyn_ref::<js_sys::Error>();
    let message = message.map(|e| String::from(e.message()));
    message
        .or_else(|| error.as_string())
        .unwrap_or_else(|| "the browser gave no reason".into())
}
