//! Fetches the model's parts side by side into one buffer, and checks the result.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use js_sys::{Array, Promise, Reflect, Uint8Array};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use synapse_core::model;
use wasm_bindgen::{JsCast, JsValue};
use wasm_bindgen_futures::{JsFuture, future_to_promise};
use web_sys::{
    AbortController, DedicatedWorkerGlobalScope, ReadableStreamDefaultReader, RequestInit, Response,
};

/// `model.json`, written by `cargo xtask split-model`.
#[derive(Deserialize)]
struct Manifest {
    total: usize,
    parts: Vec<Part>,
}

#[derive(Deserialize)]
struct Part {
    name: String,
    size: usize,
}

struct Download {
    /// The whole file. Every part writes to its own range, so there is never a second copy.
    bytes: RefCell<Vec<u8>>,
    received: Cell<usize>,
    progress: Box<dyn Fn(usize, usize)>,
}

/// Returns the verified file, or a message for the person.
pub async fn model(
    scope: &DedicatedWorkerGlobalScope,
    base_url: &str,
    progress: impl Fn(usize, usize) + 'static,
    checking: impl FnOnce(),
) -> Result<Vec<u8>, String> {
    let abort = AbortController::new().map_err(|e| describe(&e))?;
    let manifest: Manifest = {
        let response = get(scope, &format!("{base_url}model.json"), &abort).await?;
        let text = JsFuture::from(response.text().map_err(|e| describe(&e))?);
        let text = text.await.map_err(|e| describe(&e))?;
        serde_json::from_str(&text.as_string().unwrap_or_default())
            .map_err(|_| "the list of model files is damaged".to_string())?
    };
    let size: usize = manifest.parts.iter().map(|p| p.size).sum();
    if manifest.total != model::FILE_SIZE || size != model::FILE_SIZE {
        return Err("the model files are for a different version of this page".into());
    }

    let download = Rc::new(Download {
        bytes: RefCell::new(vec![0; size]),
        received: Cell::new(0),
        progress: Box::new(progress),
    });
    let promises = Array::new();
    let mut start = 0;
    for part in manifest.parts {
        let range = start..start + part.size;
        start = range.end;
        let (scope, abort, download) = (scope.clone(), abort.clone(), download.clone());
        let url = format!("{base_url}{}", part.name);
        promises.push(&future_to_promise(async move {
            let result = fetch_part(&scope, &url, &abort, &download, range).await;
            result
                .map(|()| JsValue::UNDEFINED)
                .map_err(|message| JsValue::from_str(&message))
        }));
    }
    let finished = JsFuture::from(Promise::all(&promises)).await;
    // After a failure this ends the other parts. After success there is nothing to end.
    abort.abort();
    finished.map_err(|e| describe(&e))?;

    checking();
    let bytes = download.bytes.take();
    let hash = Sha256::digest(&bytes);
    if hash.as_slice() != model::FILE_SHA256 {
        return Err("the model arrived damaged".into());
    }
    Ok(bytes)
}

async fn get(
    scope: &DedicatedWorkerGlobalScope,
    url: &str,
    abort: &AbortController,
) -> Result<Response, String> {
    let options = RequestInit::new();
    options.set_signal(Some(&abort.signal()));
    let response = JsFuture::from(scope.fetch_with_str_and_init(url, &options)).await;
    let response = response.and_then(|r| r.dyn_into::<Response>());
    match response {
        Ok(response) if response.ok() => Ok(response),
        Ok(response) => Err(format!(
            "the server answered {} for a model file",
            response.status()
        )),
        Err(_) => Err("a model file could not be reached".into()),
    }
}

async fn fetch_part(
    scope: &DedicatedWorkerGlobalScope,
    url: &str,
    abort: &AbortController,
    download: &Download,
    range: std::ops::Range<usize>,
) -> Result<(), String> {
    const CUT_SHORT: &str = "a model file was cut short";
    let response = get(scope, url, abort).await?;
    let body = response.body().ok_or(CUT_SHORT)?;
    let reader: ReadableStreamDefaultReader = body.get_reader().unchecked_into();
    let mut at = range.start;
    loop {
        let read = JsFuture::from(reader.read()).await;
        let read = read.map_err(|_| "the download was interrupted")?;
        let chunk = Reflect::get(&read, &"value".into()).unwrap_or_default();
        // The last read has no value.
        let Ok(chunk) = chunk.dyn_into::<Uint8Array>() else {
            break;
        };
        let end = at + chunk.length() as usize;
        if end > range.end {
            return Err("a model file is longer than expected".into());
        }
        let mut bytes = download.bytes.borrow_mut();
        chunk.copy_to(bytes.get_mut(at..end).ok_or(CUT_SHORT)?);
        at = end;
        let received = download.received.get() + chunk.length() as usize;
        download.received.set(received);
        (download.progress)(received, bytes.len());
    }
    if at == range.end {
        Ok(())
    } else {
        Err(CUT_SHORT.into())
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
