//! Everything around the brain.

use std::sync::Arc;

use leptos::ev::SubmitEvent;
use leptos::html::Canvas;
use leptos::prelude::*;
use synapse_brain::browser::{on_resize, pixel_ratio};
use synapse_brain::text::{percent, strength, token_name};
use synapse_brain::theme::{BACKGROUND, INK, MARK, SURFACE, area_color, blend};
use synapse_core::Area;
use synapse_core::frame::decode_strength;
use synapse_protocol::local::{Anatomy, Unit};
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlElement, KeyboardEvent, MouseEvent};

use crate::client::Scope;
use crate::viewer::{CLEARLY, Response, Speaker, leader};
use crate::{grouped, unit_word};

const IDEAS: [&str; 4] = [
    "What does a prefetch file show an investigator?",
    "How many seconds are there between 09:15:20 and 09:18:05?",
    "Write a YARA rule that finds the text evil.dll",
    "I clicked a strange link and I am worried",
];

/// A head by its place in the list of all of them. People count from 1.
fn head_name(scope: Scope, index: usize) -> String {
    let heads = scope.read(|v| v.anatomy().map_or(1, |a| a.heads.max(1) as usize));
    format!("layer {}, head {}", index / heads + 1, index % heads + 1)
}

#[component]
pub fn Transport(scope: Scope, pace: RwSignal<f64>) -> impl IntoView {
    let last = move || scope.read(|v| v.length().saturating_sub(1));
    view! {
        <div class="play">
            <button id="back" aria-label="Previous token" on:click=move |_| scope.update(|v| v.step(-1))>
                "‹"
            </button>
            <button id="play" on:click=move |_| scope.update(|v| v.toggle_play())>
                {move || if scope.read(|v| v.playing()) { "Pause" } else { "Play" }}
            </button>
            <button id="fwd" aria-label="Next token" on:click=move |_| scope.update(|v| v.step(1))>
                "›"
            </button>
            <input
                id="seek"
                type="range"
                min="0"
                aria-label="Token"
                prop:max=last
                prop:value=move || scope.read(|v| v.current())
                aria-valuetext=move || scope.read(|v| {
                    let text = v.moment().map(|m| token_name(&m.text)).unwrap_or_default();
                    format!("{} of {}: {text}", v.current() + 1, v.length())
                })
                on:input=move |event| {
                    if let Ok(index) = event_target_value(&event).parse() {
                        scope.update(|v| v.jump(index));
                    }
                }
            />
            <select
                id="speed"
                aria-label="Playback speed"
                on:change=move |event| {
                    if let Ok(milliseconds) = event_target_value(&event).parse() {
                        pace.set(milliseconds);
                    }
                }
            >
                <option value="900">"Slow"</option>
                <option value="340" selected>"Normal"</option>
                <option value="170">"Fast"</option>
            </select>
        </div>
    }
}

#[component]
pub fn Conversation(scope: Scope) -> impl IntoView {
    let attention = Memo::new(move |_| scope.read(|v| v.attention()));
    let current = Memo::new(move |_| scope.read(|v| v.current()));
    let turns = Memo::new(move |_| {
        scope.read(|v| {
            let turns = v.turns().iter();
            turns.map(|t| (t.serial, t.speaker)).collect::<Vec<_>>()
        })
    });

    // Keep the current token in sight.
    Effect::new(move || {
        current.track();
        turns.track();
        request_animation_frame(|| {
            let log = document().get_element_by_id("log");
            let token = document().query_selector("#log .cur").ok().flatten();
            let (Some(log), Some(token)) = (log, token) else {
                return;
            };
            let (view, at) = (
                log.get_bounding_client_rect(),
                token.get_bounding_client_rect(),
            );
            if at.top() < view.top() || at.bottom() > view.bottom() {
                let by = at.top() - view.top() - view.height() / 2.0;
                log.set_scroll_top(log.scroll_top() + by as i32);
            }
        });
    });

    let token_view = move |index: usize| {
        let text = scope.viewer.with_untracked(|v| {
            v.moment_at(index)
                .map(|m| m.text.clone())
                .unwrap_or_default()
        });
        let is_current = move || current.get() == index;
        let brightness = move || {
            let earlier = index < current.get();
            let value = attention.with(|a| a.0.get(index).copied());
            value.filter(|_| earlier).unwrap_or(0.0)
        };
        view! {
            <span
                class="tok"
                role="option"
                id=format!("token-{index}")
                data-index=index
                class:cur=is_current
                class:later=move || { index > current.get() }
                aria-selected=move || is_current().to_string()
                style:background-color=move || {
                    let share = brightness();
                    (share > 0.0).then(|| format!("rgb(243 239 240 / {:.3})", 0.62 * share.sqrt()))
                }
                style:color=move || (brightness() > 0.55).then_some(BACKGROUND)
            >
                {text}
            </span>
        }
    };
    let on_key = move |event: KeyboardEvent| {
        let at = current.get_untracked();
        let to = match event.key().as_str() {
            "ArrowLeft" | "ArrowUp" => at.saturating_sub(1),
            "ArrowRight" | "ArrowDown" => at + 1,
            "Home" => 0,
            "End" => usize::MAX,
            _ => return,
        };
        event.prevent_default();
        scope.update(|v| v.jump(to));
    };
    let on_click = move |event: MouseEvent| {
        let target = event
            .target()
            .and_then(|t| t.dyn_into::<HtmlElement>().ok());
        let index = target.and_then(|t| t.get_attribute("data-index")?.parse().ok());
        if let Some(index) = index {
            scope.update(|v| v.jump(index));
        }
    };

    view! {
        <div
            id="log"
            tabindex="0"
            role="listbox"
            aria-label="Tokens. The highlight shows what the current token pays attention to. The arrow keys move between tokens."
            aria-activedescendant=move || scope.read(|v| {
                let shown = v.turns().iter().any(|t| t.tokens.contains(&v.current()));
                shown.then(|| format!("token-{}", v.current()))
            })
            on:keydown=on_key
            on:click=on_click
        >
            <For each=move || turns.get() key=|(serial, _)| *serial let((serial, speaker))>
                <div class="turn" role="group" aria-label=speaker_name(speaker)>
                    <span class="who" aria-hidden="true">{speaker_name(speaker)}</span>
                    <div class="toks">
                        <For
                            each=move || scope.read(|v| {
                                let turn = v.turns().iter().find(|t| t.serial == serial);
                                turn.map(|t| t.tokens.clone()).unwrap_or_default()
                            })
                            key=|index| *index
                            children=token_view
                        />
                    </div>
                </div>
            </For>
        </div>
        <p class="small soft" id="attNote" hidden=move || scope.read(|v| v.length() == 0)>
            {move || {
                let from = match scope.read(|v| v.head()) {
                    Some(head) => head_name(scope, head),
                    None => "this token".into(),
                };
                let hidden = percent(attention.with(|a| a.1));
                format!(
                    "Brighter words are getting more attention from {from}. {hidden} of it goes to hidden formatting marks, which is normal for these models.",
                )
            }}
        </p>
    }
}

fn speaker_name(speaker: Speaker) -> &'static str {
    match speaker {
        Speaker::You => "You",
        Speaker::Model => "Model",
    }
}

/// What the program is doing, on every page.
#[component]
pub fn Status(scope: Scope) -> impl IntoView {
    let progress = move || scope.read(|v| v.progress()).map(|p| p * 100.0);
    view! {
        <div
            id="load"
            role="progressbar"
            aria-label="Progress"
            aria-valuenow=move || progress().map(|p| format!("{p:.0}"))
            hidden=move || progress().is_none()
        >
            <i style:width=move || format!("{:.1}%", progress().unwrap_or(0.0))></i>
        </div>
        <p class="small soft" id="status" role="status">{move || scope.read(|v| v.status().to_string())}</p>
    }
}

#[component]
pub fn Composer(scope: Scope) -> impl IntoView {
    let answering = Memo::new(move |_| scope.read(|v| v.answering()));
    let can_ask = Memo::new(move |_| scope.read(|v| v.can_ask()));
    let on_submit = move |event: SubmitEvent| {
        event.prevent_default();
        scope.act(|v| v.submit());
    };
    view! {
        <form id="ask" on:submit=on_submit>
            <input
                id="msg"
                autocomplete="off"
                maxlength="4000"
                aria-label="Message to the model"
                placeholder="Say something to the model"
                prop:value=move || scope.read(|v| v.draft.clone())
                on:input=move |event| {
                    let text = event_target_value(&event);
                    scope.update(|v| v.draft = text);
                }
            />
            <button id="send" disabled=move || !answering.get() && !can_ask.get()>
                {move || if answering.get() { "Stop" } else { "Send" }}
            </button>
        </form>
        <div class="ideas" id="ideas">
            {IDEAS
                .map(|idea| view! {
                    <button
                        type="button"
                        disabled=move || !can_ask.get()
                        on:click=move |_| scope.act(|v| v.ask(idea.into()))
                    >
                        {idea}
                    </button>
                })
                .collect_view()}
            <button
                type="button"
                id="fresh"
                hidden=move || scope.read(|v| v.length() == 0)
                disabled=move || !can_ask.get()
                on:click=move |_| scope.update(|v| v.start_over())
            >
                "Start a new chat"
            </button>
        </div>
    }
}

/// The strongest response that fits in the chart. The bars in `Areas` end there too.
const TALLEST: f32 = 2.5;

/// The whole reply: what it says, and how each area responded from token to token.
#[component]
pub fn TheResponse(scope: Scope) -> impl IntoView {
    let response = Memo::new(move |_| scope.read(|v| v.response()).unwrap_or_default());
    let current = Memo::new(move |_| scope.read(|v| v.current()));
    let shares = Memo::new(move |_| response.with(|r| scope.read(|v| v.led(&r.tokens))));
    let empty = Memo::new(move |_| response.with(|r| r.tokens.is_empty()));

    let canvas_ref = NodeRef::<Canvas>::new();
    let resized = RwSignal::new(0u32);
    Effect::new(move || {
        if let Some(canvas) = canvas_ref.get() {
            on_resize(&canvas, move || resized.update(|n| *n += 1));
        }
    });
    Effect::new(move || {
        resized.track();
        let current = current.get();
        response.with(|r| {
            let levels: Vec<_> = scope
                .viewer
                .with_untracked(|v| r.tokens.iter().map(|&t| v.levels_at(t)).collect());
            let at = r.tokens.iter().position(|&t| t == current);
            if let Some(canvas) = canvas_ref.get() {
                draw_response(&canvas, &levels, at);
            }
        });
    });
    let on_chart = move |event: MouseEvent| {
        let Some(canvas) = canvas_ref.get_untracked() else {
            return;
        };
        let bounds = canvas.get_bounding_client_rect();
        let x = f64::from(event.client_x()) - bounds.left();
        let token = response.with_untracked(|r| {
            let step = column(bounds.width(), r.tokens.len());
            r.tokens.get((x.max(0.0) / step) as usize).copied()
        });
        if let Some(token) = token {
            scope.update(|v| v.jump(token));
        }
    };
    let summary = move || {
        let shares = shares.get();
        let mut areas: Vec<Area> = Area::ALL.into_iter().collect();
        areas.retain(|&a| shares[a as usize] > 0.0);
        areas.sort_by(|&a, &b| shares[b as usize].total_cmp(&shares[a as usize]));
        let share = |area: Area| percent(shares[area as usize]);
        match areas[..] {
            [] => "No area stood out in this reply.".into(),
            [first] => format!("{} led on {} of the reply.", first.theme(), share(first)),
            [first, second, ..] => format!(
                "{} led on {} of the reply, then {} on {}.",
                first.theme(),
                share(first),
                second.theme(),
                share(second)
            ),
        }
    };
    let word = move |index: usize| {
        let (text, levels) = scope.viewer.with_untracked(|v| {
            let text = v.moment_at(index).map(|m| m.text.clone());
            (text.unwrap_or_default(), v.levels_at(index))
        });
        let lead = leader(&levels);
        view! {
            <span
                class="said"
                class:cur=move || current.get() == index
                style:border-bottom-color=lead.map(|(area, _)| area_color(area))
                title=lead.map(|(area, level)| format!("{}: {level:.1}×", area.theme()))
                on:click=move |_| scope.update(|v| v.jump(index))
            >
                {text}
            </span>
        }
    };
    let row = move |area: Area| {
        view! {
            <span class="name"><i style:background=area_color(area)></i>{area.theme()}</span>
            <span class="num small mean">{move || (area != Area::General).then(|| match shares.with(|s| s[area as usize]) { 0.0 => "0%".into(), share => percent(share) })}</span>
        }
    };
    view! {
        <section id="response">
            <h2>"The response"</h2>
            <p class="small soft">{move || response.with(|r| format!("To “{}”", r.question))}</p>
            <p id="unsaid" class="soft" hidden=move || !empty.get()>"The reply has not started yet."</p>
            <div id="whole" hidden=move || empty.get()>
                <div id="said">
                    // The key has the question too, because a new chat counts from 0 again.
                    <For
                        each=move || {
                            let Response { question, tokens } = response.get();
                            tokens.into_iter().map(move |t| (t, question.clone()))
                        }
                        key=|key| key.clone()
                        children=move |(index, _)| word(index)
                    />
                </div>
                <div>
                    <p id="summary">{summary}</p>
                    <div id="course">
                        <canvas
                            node_ref=canvas_ref
                            role="img"
                            aria-label="How strongly each area responded, from the first token of the reply to the last"
                            on:click=on_chart
                        ></canvas>
                        {Area::ALL.map(row).collect_view()}
                    </div>
                    <p class="small soft">
                        "From the first token to the last. The line in each row is that area's own average, and bars well above it are bright. An area leads on a token when it is the furthest above its average, by a tenth or more. The text is underlined in its color, and the numbers say how much of the reply each area led on. Click a token or a bar to see it in the brain."
                    </p>
                </div>
            </div>
        </section>
    }
}

/// The width of one token in the chart. A short reply does not fill it.
fn column(width: f64, tokens: usize) -> f64 {
    (width / tokens.max(1) as f64).min(28.0)
}

fn draw_response(canvas: &web_sys::HtmlCanvasElement, levels: &[[f32; 7]], at: Option<usize>) {
    let ratio = pixel_ratio();
    let width = f64::from(canvas.client_width()) * ratio;
    let height = f64::from(canvas.client_height()) * ratio;
    let context = canvas.get_context("2d").ok().flatten();
    let context = context.and_then(|c| c.dyn_into::<CanvasRenderingContext2d>().ok());
    let Some(context) = context.filter(|_| width > 0.0) else {
        return;
    };
    canvas.set_width(width as u32);
    canvas.set_height(height as u32);
    let step = column(width / ratio, levels.len()) * ratio;
    let gap = (step * 0.15).min(2.0 * ratio);
    let row = height / Area::ALL.len() as f64;
    let room = row - 6.0 * ratio;
    if let Some(at) = at {
        context.set_fill_style_str("#4a444a");
        context.fill_rect(at as f64 * step, 0.0, step.max(2.0 * ratio), height);
    }
    for area in Area::ALL {
        let floor = (area as usize + 1) as f64 * row;
        context.set_fill_style_str(area_color(area));
        for (index, levels) in levels.iter().enumerate() {
            let level = levels[area as usize];
            let tall = f64::from((level / TALLEST).min(1.0)) * room;
            context.set_global_alpha(if level >= CLEARLY { 1.0 } else { 0.4 });
            context.fill_rect(index as f64 * step, floor - tall, step - gap, tall);
        }
        context.set_global_alpha(0.6);
        context.set_fill_style_str(INK);
        let average = floor - room / f64::from(TALLEST);
        context.fill_rect(0.0, average, step * levels.len() as f64, ratio.min(1.5));
        context.set_global_alpha(1.0);
    }
}

#[component]
pub fn Areas(scope: Scope) -> impl IntoView {
    let levels = Memo::new(move |_| scope.read(|v| v.area_levels()));
    let row = move |area: Area| {
        let level = move || levels.with(|l| l[area as usize]);
        view! {
            <div class="area">
                <i style:background=area_color(area)></i>
                <span>{area.theme()}</span>
                <span class="num small">{move || format!("{:.1}×", level())}</span>
                <div class="bar">
                    // The tick, at 40%, is the area's own average.
                    <b
                        style:background=area_color(area)
                        style:width=move || format!("{:.1}%", (level() * 40.0).min(100.0))
                    ></b>
                    <u></u>
                </div>
            </div>
        }
    };
    view! {
        <section>
            <h2>"Which areas are lighting up on this token"</h2>
            <p class="small soft">"Activity on this token against each area's own average (the tick)."</p>
            <div id="areas">{Area::ALL.map(row).collect_view()}</div>
        </section>
    }
}

#[component]
pub fn NextWord(scope: Scope) -> impl IntoView {
    let rows = Memo::new(move |_| {
        scope.read(|v| {
            let next = v.moment().map(|m| (m.next.clone(), m.next_from_ollama));
            (next.unwrap_or_default(), v.next_word().map(String::from))
        })
    });
    view! {
        <section>
            <h2>"What could come next"</h2>
            <p class="small soft">
                {move || if rows.with(|r| r.0.1) {
                    "The likeliest next tokens, as Ollama reported them. The one it chose is orange. Models often pick a less likely one on purpose, for variety."
                } else {
                    "The likeliest next tokens according to the replay, because Ollama only reports this for its reply."
                }}
            </p>
            <div id="next">
                {move || {
                    let ((next, _), chosen) = rows.get();
                    next.into_iter().map(|(text, chance)| view! {
                        <div class="g" class:took=chosen.as_ref() == Some(&text)>
                            <div>
                                <b style:width=format!("{:.1}%", chance * 100.0)></b>
                                <span>{token_name(&text)}</span>
                            </div>
                            <span class="num">{percent(chance)}</span>
                        </div>
                    }).collect_view()
                }}
            </div>
        </section>
    }
}

#[component]
pub fn Heads(scope: Scope, anatomy: Arc<Anatomy>) -> impl IntoView {
    let (layers, heads) = (anatomy.layers as usize, anatomy.heads as usize);
    let attending = anatomy.attends.iter().filter(|&&a| a).count();
    let canvas_ref = NodeRef::<Canvas>::new();
    let resized = RwSignal::new(0u32);
    Effect::new(move || {
        if let Some(canvas) = canvas_ref.get() {
            on_resize(&canvas, move || resized.update(|n| *n += 1));
        }
    });
    let strengths =
        Memo::new(move |_| scope.read(|v| v.moment().map(|m| m.heads.clone()).unwrap_or_default()));
    let selected = Memo::new(move |_| scope.read(|v| v.head()));
    let attends = anatomy.attends.clone();
    let has_attention = move |layer: usize| attends.get(layer) == Some(&true);
    Effect::new(move || {
        resized.track();
        if let Some(canvas) = canvas_ref.get() {
            strengths.with(|s| draw_heads(&canvas, layers, heads, s, selected.get()));
        }
    });
    let clickable = has_attention.clone();
    let on_click = move |event: MouseEvent| {
        let Some(canvas) = canvas_ref.get_untracked() else {
            return;
        };
        let bounds = canvas.get_bounding_client_rect();
        let across = (f64::from(event.client_x()) - bounds.left()) / bounds.width();
        let down = (f64::from(event.client_y()) - bounds.top()) / bounds.height();
        let layer = ((across * layers as f64) as usize).min(layers.saturating_sub(1));
        let head = ((down * heads as f64) as usize).min(heads.saturating_sub(1));
        let head = clickable(layer).then_some(layer * heads + head);
        scope.update(|v| v.select_head(if v.head() == head { None } else { head }));
    };
    let about = match attending {
        all if all == layers => format!("Layers run left to right, {heads} heads each."),
        some => format!(
            "Layers run left to right. Only {some} of the {layers} have heads that look back at single words. The others keep a running summary instead, so they stay dark here."
        ),
    };
    view! {
        <section>
            <h2>"Attention heads"</h2>
            <p class="small soft">
                {about}
                " Brighter means a stronger output than usual for that head. Pick one to see where it looks in the conversation."
            </p>
            <canvas
                id="heads"
                class="many"
                role="img"
                aria-label=format!("Strength of {} attention heads on this token", grouped(attending * heads))
                node_ref=canvas_ref
                on:click=on_click
            ></canvas>
            <div class="play">
                <label class="small" for="hsel">"Show"</label>
                <select
                    id="hsel"
                    prop:value=move || selected.get().map_or("all".into(), |h| h.to_string())
                    on:change=move |event| {
                        let head = event_target_value(&event).parse().ok();
                        scope.update(|v| v.select_head(head));
                    }
                >
                    <option value="all">"All heads together"</option>
                    {(0..layers).filter(|&l| has_attention(l)).map(|layer| view! {
                        <optgroup label=format!("Layer {}", layer + 1)>
                            {(0..heads).map(|head| {
                                let index = layer * heads + head;
                                let name = format!("Layer {}, head {}", layer + 1, head + 1);
                                view! { <option value=index.to_string()>{name}</option> }
                            }).collect_view()}
                        </optgroup>
                    }).collect_view()}
                </select>
            </div>
            {move || selected.get().map(|_| view! {
                <p class="small soft">"For one head, only the 8 places it looks at most are kept."</p>
            })}
        </section>
    }
}

fn draw_heads(
    canvas: &web_sys::HtmlCanvasElement,
    layers: usize,
    heads: usize,
    strengths: &[u8],
    selected: Option<usize>,
) {
    let ratio = pixel_ratio();
    let width = f64::from(canvas.client_width()) * ratio;
    let height = f64::from(canvas.client_height()) * ratio;
    let context = canvas.get_context("2d").ok().flatten();
    let context = context.and_then(|c| c.dyn_into::<CanvasRenderingContext2d>().ok());
    let Some(context) = context.filter(|_| width > 0.0 && layers > 0 && heads > 0) else {
        return;
    };
    canvas.set_width(width as u32);
    canvas.set_height(height as u32);
    let (across, down) = (width / layers as f64, height / heads as f64);
    let gap = (across.min(down) * 0.1).min(ratio);
    let corner = |index: usize| {
        let (layer, head) = (index / heads, index % heads);
        (layer as f64 * across + gap, head as f64 * down + gap)
    };
    let (cell_width, cell_height) = (across - 2.0 * gap, down - 2.0 * gap);
    for (index, &stored) in strengths.iter().enumerate() {
        let strength = (f32::from(stored) / 170.0).min(1.0);
        context.set_fill_style_str(&blend(SURFACE, INK, strength * strength));
        let (x, y) = corner(index);
        context.fill_rect(x, y, cell_width, cell_height);
    }
    if let Some(index) = selected {
        context.set_stroke_style_str(MARK);
        context.set_line_width(3.0 * ratio);
        let (x, y) = corner(index);
        context.stroke_rect(x, y, cell_width, cell_height);
    }
}

#[component]
pub fn Units(scope: Scope, unit: Unit, per_layer: usize) -> impl IntoView {
    let word = unit_word(unit);
    let name = move |index: usize| {
        let layer = index / per_layer.max(1) + 1;
        format!("Layer {layer}, {word} {}", index % per_layer.max(1))
    };
    let strongest = Memo::new(move |_| scope.read(|v| v.strongest(5)));
    let selected = Memo::new(move |_| scope.read(|v| v.unit()));
    let fires_on =
        Memo::new(move |_| scope.read(|v| v.unit().map(|u| v.fires_on(u)).unwrap_or_default()));
    let rows = move || {
        let units = strongest.get().into_iter();
        units
            .map(|(id, stored)| {
                let area = scope.viewer.with_untracked(|v| v.area_of(id));
                view! {
                    <button
                        type="button"
                        aria-pressed=move || (selected.get() == Some(id)).to_string()
                        on:click=move |_| scope.update(|v| v.select_unit(id))
                    >
                        <i style:background=area_color(area)></i>
                        <span>{name(id)}</span>
                        <span class="num">{strength(stored)}</span>
                    </button>
                }
            })
            .collect_view()
    };
    let details = move || {
        let id = selected.get()?;
        let (area, stored) = scope.read(|v| (v.area_of(id), v.activation(id)));
        let level = stored.map_or(0.0, decode_strength);
        let words = match fires_on.get() {
            list if list.is_empty() => view! { "nothing in this conversation" }.into_any(),
            list => list
                .iter()
                .map(|w| view! { <span class="w">{token_name(w)}</span> })
                .collect_view()
                .into_any(),
        };
        Some(view! {
            <div id="cell">
                <div>
                    {format!(
                        "{}, {} area. {level:.1}× its usual strength on this token.",
                        name(id),
                        area.theme()
                    )}
                </div>
                <div>"Strongest here on: " {words}</div>
            </div>
        })
    };
    view! {
        <section>
            <h2>{format!("Single {word}s")}</h2>
            <p class="small soft">
                "The ones furthest above their own usual level on this token. You can also click any dot above."
            </p>
            <div id="strong">{rows}</div>
            {details}
        </section>
    }
}

#[component]
pub fn Agreement(scope: Scope, newer: bool) -> impl IntoView {
    let now = Memo::new(move |_| scope.read(|v| v.moment().and_then(|m| m.chance)));
    let overall = Memo::new(move |_| scope.read(|v| v.agreement()));
    let bar = |name: &'static str, chance: f32| {
        view! {
            <div class="pair">
                <span class="soft">{name}</span>
                <div><b style:width=format!("{:.1}%", chance * 100.0)></b></div>
                <span class="num">{percent(chance)}</span>
            </div>
        }
    };
    view! {
        <section class="ruled">
            <h2>"Is this really what Ollama ran?"</h2>
            <p class="small soft">
                "Ollama does not show its insides, so a second engine reads the same words through the same model. Both say how likely each word of the reply was. If they agree, the brain above shows what happened in Ollama too. Small gaps are normal, because a graphics card and a processor round differently."
                {newer.then_some(
                    " Here the replay uses a newer copy of the model than your Ollama does, because yours is in a form it cannot read. A few of its weights are stored more exactly, so small differences are expected.",
                )}
            </p>
            <div id="agree">
                {move || match now.get() {
                    Some((ollama, replay)) => view! {
                        {bar("Ollama", ollama)}
                        {bar("Replay", replay)}
                    }.into_any(),
                    None => view! { <p class="small">"Pick a word of the reply to compare."</p> }.into_any(),
                }}
                {move || {
                    let found = overall.get();
                    (found.tokens > 0).then(|| view! {
                        <p class="small" id="overall">
                            {format!(
                                "Over {} words, they differ by {:.1} percentage points on average, and {:.0} at most.",
                                found.tokens,
                                found.average * 100.0,
                                found.largest * 100.0
                            )}
                        </p>
                    })
                }}
            </div>
        </section>
    }
}

#[component]
pub fn WhatIsReal(anatomy: Arc<Anatomy>) -> impl IntoView {
    let (right, tests) = anatomy.score;
    let unit = match anatomy.unit {
        Unit::Neuron => "Each dot is one neuron, and its brightness is measured.",
        Unit::Expert => {
            "This model has groups of neurons called experts, and picks a few in each layer for every token. Each dot is one expert, and its brightness is how much the model relied on it. The neurons inside are not shown."
        }
    };
    view! {
        <section class="ruled" id="truth">
            <h2>"What is real here, and what is drawn"</h2>
            <p class="soft">
                {unit}
                " The weights never change while you chat. What varies from word to word is how strongly each part responds."
            </p>
            <p class="soft">
                "Brightness is strength against the part's own usual level. It is not importance: a bright dot can matter little for the next word, and a dim one a lot."
            </p>
            <p class="soft">
                {format!(
                    "The brain shape is drawn. A language model has no physical layout. To find the areas, this model answered 60 questions on six topics, and each {0} was filed under the topic it responded to most. In {tests} further chats, the matching area lit up most in {right}. Those without a clear favorite are called General.",
                    unit_word(anatomy.unit)
                )}
            </p>
            <p class="soft">
                "Everything stays on this computer. The internet is only used to download a model's weights when you set it up, and to read samples of published weights when you compare it."
            </p>
        </section>
    }
}
