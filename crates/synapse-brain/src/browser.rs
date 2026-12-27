//! Browser features that the drawing needs.

use std::cell::RefCell;
use std::rc::Rc;

use leptos::prelude::*;
use wasm_bindgen::{JsCast, prelude::*};

/// State that several browser callbacks use.
pub type Shared<T> = Rc<RefCell<T>>;

pub fn prefers_less_motion() -> bool {
    let query = window().match_media("(prefers-reduced-motion: reduce)");
    query.ok().flatten().is_some_and(|q| q.matches())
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

pub fn listen(target: &web_sys::EventTarget, name: &str, run: impl Fn(web_sys::Event) + 'static) {
    let callback = Closure::<dyn Fn(web_sys::Event)>::new(run);
    let _ = target.add_event_listener_with_callback(name, callback.as_ref().unchecked_ref());
    callback.forget(); // lives as long as the page
}

/// Calls `run` before every repaint, for as long as the page lives.
pub fn every_frame(mut run: impl FnMut(f64) + 'static) {
    type Callback = Option<Closure<dyn FnMut(f64)>>;
    let own: Shared<Callback> = Rc::default();
    let next = own.clone();
    let request = move || {
        if let Some(callback) = &*next.borrow() {
            let _ = window().request_animation_frame(callback.as_ref().unchecked_ref());
        }
    };
    let again = request.clone();
    *own.borrow_mut() = Some(Closure::new(move |now| {
        run(now);
        again();
    }));
    request();
}
