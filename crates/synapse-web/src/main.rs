//! The page. Milestone 0: starts the worker and shows that a message came back.

use leptos::prelude::*;
use synapse_protocol::{Command, Event};
use wasm_bindgen::{JsCast, prelude::*};
use web_sys::{ErrorEvent, MessageEvent, Worker, WorkerOptions, WorkerType};

const NONCE: u32 = 20_261_226;

fn hear(worker: &Worker, message: &MessageEvent) -> Result<Option<String>, String> {
    let text = message.data().as_string().unwrap_or_default();
    match serde_json::from_str(&text).map_err(|e| e.to_string())? {
        Event::Started => {
            let ping = serde_json::to_string(&Command::Ping { nonce: NONCE })
                .map_err(|e| e.to_string())?;
            worker
                .post_message(&JsValue::from_str(&ping))
                .map_err(|e| format!("{e:?}"))?;
            Ok(None)
        }
        Event::Pong { nonce } if nonce == NONCE => Ok(Some("The worker answered.".into())),
        Event::Pong { nonce } => Err(format!("unexpected reply {nonce}")),
    }
}

fn start_worker(set_status: WriteSignal<String>) -> Result<(), JsValue> {
    let options = WorkerOptions::new();
    options.set_type(WorkerType::Module);
    let worker = Worker::new_with_options("./synapse-worker_loader.js", &options)?;

    let inner = worker.clone();
    let on_message =
        Closure::<dyn Fn(MessageEvent)>::new(move |message| match hear(&inner, &message) {
            Ok(Some(text)) => set_status.set(text),
            Ok(None) => {}
            Err(error) => set_status.set(format!("The worker failed: {error}")),
        });
    worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
    on_message.forget(); // lives as long as the page

    // A worker file that does not load sends a plain event, which has no message.
    let on_error = Closure::<dyn Fn(web_sys::Event)>::new(move |event: web_sys::Event| {
        let reason = match event.dyn_ref::<ErrorEvent>() {
            Some(error) => error.message(),
            None => "its files did not load".into(),
        };
        set_status.set(format!("The worker failed: {reason}"));
    });
    worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
    on_error.forget();
    Ok(())
}

#[component]
fn App() -> impl IntoView {
    let (status, set_status) = signal(String::from("Starting the worker…"));
    if let Err(error) = start_worker(set_status) {
        set_status.set(format!("The worker did not start: {error:?}"));
    }
    view! {
        <main>
            <h1>"Synapse Scope"</h1>
            <p id="status" role="status">{status}</p>
        </main>
    }
}

fn main() {
    leptos::mount::mount_to_body(App);
}
