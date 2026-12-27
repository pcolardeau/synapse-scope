//! The page's end of the worker, and the browser features the page checks for.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use leptos::prelude::*;
use synapse_protocol::{Command, Event, from_js, to_js};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{ErrorEvent, MessageEvent, Worker, WorkerOptions, WorkerType};

use crate::viewer::{Effect as Action, Viewer};

/// The page's state, and the worker it talks to.
#[derive(Clone, Copy)]
pub struct Scope {
    pub viewer: RwSignal<Viewer>,
    connection: StoredValue<Option<Connection>, LocalStorage>,
}

#[derive(Clone)]
struct Connection {
    worker: Worker,
    listening: Rc<Cell<bool>>,
}

impl Scope {
    pub fn new(viewer: Viewer) -> Self {
        Self {
            viewer: RwSignal::new(viewer),
            connection: StoredValue::new_local(None),
        }
    }

    pub fn read<T>(self, read: impl FnOnce(&Viewer) -> T) -> T {
        self.viewer.with(read)
    }

    pub fn update(self, change: impl FnOnce(&mut Viewer)) {
        self.viewer.update(change);
    }

    /// Changes the state, then does what that calls for.
    pub fn act(self, change: impl FnOnce(&mut Viewer) -> Vec<Action>) {
        for action in self.viewer.try_update(change).unwrap_or_default() {
            let done = match action {
                Action::LoadModel => self.load(),
                Action::Send(command) => self.send(command),
            };
            if let Err(error) = done {
                self.drop_worker(&describe(&error));
            }
        }
    }

    fn send(self, command: Command) -> Result<(), JsValue> {
        let Some(connection) = self.connection.get_value() else {
            return Err("it is not running".into());
        };
        let packet = command.pack().map_err(|e| e.to_string())?;
        let (message, transfer) = to_js(&packet);
        connection
            .worker
            .post_message_with_transfer(&message, &transfer)
    }

    /// Asks for the model, once there is a worker that listens.
    fn load(self) -> Result<(), JsValue> {
        match self.connection.get_value() {
            Some(connection) if connection.listening.get() => self.send_load(),
            Some(_) => Ok(()),
            None => self.start_worker(),
        }
    }

    fn send_load(self) -> Result<(), JsValue> {
        let base = document().base_uri()?.unwrap_or_default();
        let base_url = web_sys::Url::new_with_base("model/", &base)?.href();
        let map = self.viewer.with_untracked(|v| (*v.map).clone());
        self.send(Command::Load { base_url, map })
    }

    fn start_worker(self) -> Result<(), JsValue> {
        let options = WorkerOptions::new();
        options.set_type(WorkerType::Module);
        let worker = Worker::new_with_options("./synapse-worker_loader.js", &options)?;
        let listening = Rc::new(Cell::new(false));

        let heard = listening.clone();
        let on_message = Closure::<dyn Fn(MessageEvent)>::new(move |message: MessageEvent| {
            match from_js(&message.data()).and_then(Event::unpack) {
                Ok(Event::Listening) => {
                    heard.set(true);
                    if let Err(error) = self.send_load() {
                        self.drop_worker(&describe(&error));
                    }
                }
                Ok(event) => self.act(|v| v.hear(event)),
                Err(error) => self.drop_worker(&error.to_string()),
            }
        });
        worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));

        // A worker file that does not load sends a plain event, which has no message.
        let on_error = Closure::<dyn Fn(web_sys::Event)>::new(move |event: web_sys::Event| {
            let reason = match event.dyn_ref::<ErrorEvent>() {
                Some(error) => error.message(),
                None => "its files did not load".into(),
            };
            self.drop_worker(&reason);
        });
        worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));

        // Both live as long as the page. A crash can come while one of them is running.
        on_message.forget();
        on_error.forget();
        self.connection
            .set_value(Some(Connection { worker, listening }));
        Ok(())
    }

    fn drop_worker(self, reason: &str) {
        if let Some(connection) = self.connection.get_value() {
            connection.worker.set_onmessage(None);
            connection.worker.set_onerror(None);
            connection.worker.terminate();
        }
        self.connection.set_value(None);
        self.viewer.update(|v| v.crashed(reason));
    }
}

fn describe(error: &JsValue) -> String {
    let message = error
        .dyn_ref::<js_sys::Error>()
        .map(|e| String::from(e.message()));
    message
        .or_else(|| error.as_string())
        .unwrap_or_else(|| "the browser gave no reason".into())
}

/// Whether the worker's code can run here at all.
pub fn has_simd() -> bool {
    // A module with one function that uses two SIMD instructions.
    const MODULE: [u8; 31] = [
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0,
        253, 15, 253, 98, 11,
    ];
    js_sys::WebAssembly::validate(&js_sys::Uint8Array::from(&MODULE[..])).unwrap_or(false)
}

pub fn prefers_less_motion() -> bool {
    let query = window().match_media("(prefers-reduced-motion: reduce)");
    query.ok().flatten().is_some_and(|q| q.matches())
}

/// Fetches a text file that belongs to the page.
pub async fn fetch_text(path: &str) -> Result<String, String> {
    let get = async {
        let response = wasm_bindgen_futures::JsFuture::from(window().fetch_with_str(path)).await?;
        let response: web_sys::Response = response.dyn_into()?;
        if !response.ok() {
            return Err(format!("the server answered {}", response.status()).into());
        }
        let text = wasm_bindgen_futures::JsFuture::from(response.text()?).await?;
        Ok(text.as_string().unwrap_or_default())
    };
    get.await.map_err(|e: JsValue| describe(&e))
}

/// Calls `run` whenever the element changes size, for as long as the page lives.
pub fn on_resize(element: &web_sys::Element, run: impl Fn() + 'static) {
    let callback = Closure::<dyn Fn()>::new(run);
    if let Ok(observer) = web_sys::ResizeObserver::new(callback.as_ref().unchecked_ref()) {
        observer.observe(element);
    }
    callback.forget();
}

/// How many canvas pixels to use for each CSS pixel.
pub fn pixel_ratio() -> f64 {
    window().device_pixel_ratio().clamp(1.0, 2.0)
}

/// State that several browser callbacks use.
pub type Shared<T> = Rc<RefCell<T>>;
