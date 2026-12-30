//! The bar that leads to each page, and the address each page has.
//!
//! The address holds the model and the page, as in `#granite4%3A3b/altered`. All pages stay in place
//! while another is shown, so a chat or a check that is running goes on.

use leptos::prelude::*;

use crate::client::Scope;
use crate::viewer::Viewer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    Scope,
    Layers,
    Knows,
    Biased,
    Guardrail,
    Altered,
    All,
    Gathered,
    Real,
}

impl Page {
    pub const ALL: [Self; 9] = [
        Self::Scope,
        Self::Layers,
        Self::Knows,
        Self::Biased,
        Self::Guardrail,
        Self::Altered,
        Self::All,
        Self::Gathered,
        Self::Real,
    ];

    fn address(self) -> &'static str {
        match self {
            Self::Scope => "scope",
            Self::Layers => "layers",
            Self::Knows => "certainty",
            Self::Biased => "bias",
            Self::Guardrail => "guardrail",
            Self::Altered => "altered",
            Self::All => "all",
            Self::Gathered => "crawl",
            Self::Real => "real",
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Scope => "Scope",
            Self::Layers => "Layers",
            Self::Knows => "Certainty",
            Self::Biased => "Bias",
            Self::Guardrail => "Guardrail",
            Self::Altered => "Altered?",
            Self::All => "All models",
            Self::Gathered => "Crawl",
            Self::Real => "What\u{2019}s real",
        }
    }

    /// Lines on a field of 24 by 24.
    fn icon(self) -> &'static str {
        match self {
            Self::Scope => {
                "M12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6M12 9V4M12 20v-5M9.4 10.5 5 8M19 16l-4.4-2.5M14.6 10.5 19 8M5 16l4.4-2.5"
            }
            Self::Layers => "M12 4 3 9l9 5 9-5-9-5M3 14l9 5 9-5",
            Self::Knows => {
                "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M9.5 9.5a2.5 2.5 0 1 1 3.6 2.2c-.8.4-1.1.9-1.1 1.8M12 16.5v.1"
            }
            Self::Biased => "M12 4v16M8 20h8M5 7h14M5 7l-3 7h6L5 7M19 7l-3 7h6l-3-7",
            Self::Guardrail => "M12 3 5 6v5c0 4.5 2.8 8 7 10 4.2-2 7-5.5 7-10V6l-7-3M9 12l2 2 4-4",
            Self::Altered => {
                "M12 11v3a12 12 0 0 1-1.5 6M8 20a14 14 0 0 0 1-6v-3a3 3 0 0 1 6 0v3c0 2-.2 4-.8 6M5 17a16 16 0 0 0 .5-4v-2a6.5 6.5 0 0 1 13 0v3c0 1.2-.1 2.4-.3 3.5"
            }
            Self::All => "M4 5h7v6H4zM13 5h7v6h-7zM4 13h7v6H4zM14 16l2 2 4-4",
            Self::Gathered => "M4 20V10M10 20V4M16 20v-8M21 20H3",
            Self::Real => "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18M12 11v5.500M12 7.500v.1",
        }
    }
}

/// The model and the page that an address names. Without a page it is the first one.
fn read(address: &str) -> (&str, Page) {
    let address = address.trim_start_matches('#');
    // A model typed by hand can have a / in its name.
    let (model, last) = address.rsplit_once('/').unwrap_or((address, ""));
    match Page::ALL.into_iter().find(|p| p.address() == last) {
        Some(page) => (model, page),
        None => (address, Page::Scope),
    }
}

fn address() -> String {
    window().location().hash().unwrap_or_default()
}

/// The model named in the address.
pub fn wanted() -> Option<String> {
    let address = address();
    let name = js_sys::decode_uri_component(read(&address).0).ok()?;
    Some(String::from(name)).filter(|n| !n.is_empty())
}

/// Where a page of a model is.
pub fn leads_to(model: &str, page: Page) -> String {
    let model = String::from(js_sys::encode_uri_component(model));
    format!("#{model}/{}", page.address())
}

/// The page that is shown. It follows the address, so Back and bookmarks work.
pub fn shown(scope: Scope) -> RwSignal<Page> {
    let page = RwSignal::new(read(&address()).1);
    let _ = window_event_listener(leptos::ev::hashchange, move |_| {
        let chosen = scope
            .viewer
            .with_untracked(|v| v.chosen().map(|m| m.name.clone()));
        // Going back to another model is a new brain, so the page starts again.
        if let (Some(chosen), Some(wanted)) = (chosen, wanted())
            && chosen != wanted
        {
            let _ = window().location().reload();
            return;
        }
        page.set(read(&address()).1);
        window().scroll_to_with_x_and_y(0.0, 0.0);
    });
    page
}

/// The mark. The six nodes keep the colours they have everywhere else; only the hub takes the
/// accent, so the mark cannot be read as a reading.
#[component]
fn Logo() -> impl IntoView {
    let nodes = [
        (16.0, 6.5, "#338ced"),
        (24.2, 11.2, "#e76624"),
        (24.2, 20.8, "#00a888"),
        (16.0, 25.5, "#d28e05"),
        (7.8, 20.8, "#e24d8b"),
        (7.8, 11.2, "#0aac23"),
    ];
    let spokes = nodes.iter().map(|&(x, y, _)| {
        view! { <line x1="16" y1="16" x2=x.to_string() y2=y.to_string()/> }
    });
    let dots = nodes.iter().map(|&(x, y, fill)| {
        view! { <circle cx=x.to_string() cy=y.to_string() r="2.6" fill=fill/> }
    });
    view! {
        <div class="logo">
            <svg class="mark" viewBox="0 0 32 32" aria-hidden="true" focusable="false">
                <g class="spokes">{spokes.collect_view()}</g>
                <circle cx="16" cy="16" r="3.4" class="hub"/>
                {dots.collect_view()}
            </svg>
            <span class="word">"Synapse " <b>"Scope"</b></span>
        </div>
    }
}

#[component]
pub fn Rail(scope: Scope, page: RwSignal<Page>) -> impl IntoView {
    let model = Memo::new(move |_| scope.read(|v: &Viewer| v.chosen().map(|m| m.name.clone())));
    view! {
        <nav id="rail" aria-label="Pages">
            <Logo/>
            {Page::ALL.map(|one| view! {
                <a
                    id=format!("to-{}", one.address())
                    href=move || leads_to(&model.get().unwrap_or_default(), one)
                    aria-current=move || (page.get() == one).then_some("page")
                >
                    <svg viewBox="0 0 24 24" aria-hidden="true" focusable="false"><path d=one.icon()/></svg>
                    <span>{one.name()}</span>
                </a>
            }).collect_view()}
        </nav>
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_names_a_model_and_a_page() {
        assert_eq!(read(""), ("", Page::Scope));
        assert_eq!(read("#/bias"), ("", Page::Biased));
        assert_eq!(read("#a%3A1b"), ("a%3A1b", Page::Scope));
        assert_eq!(read("#a%3A1b/altered"), ("a%3A1b", Page::Altered));
        // Names with a / in them, as people type them.
        assert_eq!(read("#hf.co/x/y"), ("hf.co/x/y", Page::Scope));
        assert_eq!(read("#hf.co/x/y/crawl"), ("hf.co/x/y", Page::Gathered));
    }

    #[test]
    fn every_page_has_its_own_address() {
        for page in Page::ALL {
            assert_eq!(read(&format!("#m/{}", page.address())), ("m", page));
        }
    }
}
