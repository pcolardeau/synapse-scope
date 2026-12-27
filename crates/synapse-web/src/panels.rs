//! Everything around the brain.

use leptos::ev::SubmitEvent;
use leptos::html::Canvas;
use leptos::prelude::*;
use synapse_brain::browser::{on_resize, pixel_ratio};
use synapse_brain::theme::{BACKGROUND, INK, MARK, SURFACE, area_color, blend};
use synapse_core::Area;
use synapse_core::dims::{ALL_HEADS, HEADS, LAYERS};
use synapse_core::frame::decode_strength;
use wasm_bindgen::JsCast;
use web_sys::{CanvasRenderingContext2d, HtmlElement, KeyboardEvent, MouseEvent};

use crate::client::Scope;
use crate::text::{head_name, neuron_name, percent, strength, token_name, visible};
use crate::viewer::{ModelState, Speaker, Token, area_names};

const IDEAS: [&str; 4] = [
    "I feel nervous about my new job",
    "What is 12 plus 30?",
    "Write a Python loop that counts to 5",
    "Tell me a story about a whale in Paris",
];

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
                    let text = v.frame().map(|f| token_name(&f.text)).unwrap_or_default();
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

    let token_view = move |token: Token| {
        let index = token.index;
        let text = scope.viewer.with_untracked(|v| {
            v.frame_at(index)
                .map(|f| f.text.clone())
                .unwrap_or_default()
        });
        let is_current = move || current.get() == index;
        let brightness = move || {
            let earlier = index < current.get();
            let value = attention.with(|a| a.brightness.get(index).copied());
            value.filter(|_| earlier).unwrap_or(0.0)
        };
        view! {
            <span
                class="tok"
                role="option"
                id=format!("token-{}", token.serial)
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
                let mut tokens = v.turns().iter().flat_map(|t| &t.tokens);
                let token = tokens.find(|t| t.index == v.current())?;
                Some(format!("token-{}", token.serial))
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
                            key=|token| token.serial
                            children=token_view
                        />
                    </div>
                </div>
            </For>
        </div>
        <p class="small soft" id="attNote">
            {move || {
                let from = match scope.read(|v| v.head()) {
                    Some(head) => head_name(head),
                    None => "this token".into(),
                };
                let hidden = percent(attention.with(|a| a.hidden));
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

#[component]
pub fn Composer(scope: Scope) -> impl IntoView {
    let busy = Memo::new(move |_| scope.read(|v| v.busy()));
    let loaded = move || {
        scope.read(|v| match v.model() {
            ModelState::Loading { received, total } => {
                Some(received as f64 / total.max(1) as f64 * 100.0)
            }
            ModelState::Checking => Some(100.0),
            ModelState::Absent | ModelState::Ready => None,
        })
    };
    let on_submit = move |event: SubmitEvent| {
        event.prevent_default();
        scope.act(|v| v.submit());
    };
    view! {
        <form id="ask" on:submit=on_submit>
            <input
                id="msg"
                autocomplete="off"
                maxlength="600"
                aria-label="Message to the model"
                placeholder="Say something to the model"
                prop:value=move || scope.read(|v| v.draft.clone())
                on:input=move |event| {
                    let text = event_target_value(&event);
                    scope.update(|v| v.draft = text);
                }
            />
            <button id="send">{move || if busy.get() { "Stop" } else { "Send" }}</button>
        </form>
        <div
            id="load"
            role="progressbar"
            aria-label="Loading the model"
            aria-valuenow=move || loaded().map(|p| format!("{p:.0}"))
            hidden=move || loaded().is_none()
        >
            <i style:width=move || format!("{:.1}%", loaded().unwrap_or(0.0))></i>
        </div>
        <p class="small soft" id="status" role="status">{move || scope.read(|v| v.status().to_string())}</p>
        <div class="ideas" id="ideas">
            {IDEAS
                .map(|idea| view! {
                    <button
                        type="button"
                        disabled=move || busy.get()
                        on:click=move |_| scope.act(|v| v.ask(idea.into()))
                    >
                        {idea}
                    </button>
                })
                .collect_view()}
        </div>
    }
}

#[component]
pub fn Areas(scope: Scope, base: [f32; 7]) -> impl IntoView {
    let levels = Memo::new(move |_| scope.read(|v| v.area_levels(&base)));
    let row = move |area: Area| {
        let level = move || levels.with(|l| l[area as usize]);
        let silenced = Memo::new(move |_| scope.read(|v| v.silenced().contains(&area)));
        let button = (area != Area::General).then(|| {
            view! {
                <button
                    aria-pressed=move || silenced.get().to_string()
                    aria-label=format!("Silence {}", area.name())
                    on:click=move |_| scope.update(|v| v.toggle_silence(area))
                >
                    {move || if silenced.get() { "Silenced" } else { "Silence" }}
                </button>
            }
        });
        view! {
            <div class="area">
                <i style:background=area_color(area)></i>
                <span>{area.name()}</span>
                <span class="num small">{move || format!("{:.1}×", level())}</span>
                <div class="bar">
                    // The tick, at 40%, is the area's own average.
                    <b
                        style:background=area_color(area)
                        style:width=move || format!("{:.1}%", (level() * 40.0).min(100.0))
                    ></b>
                    <u></u>
                </div>
                {button}
            </div>
        }
    };
    let before = move || {
        scope.read(|v| {
            let before = v.before()?;
            let set = match before.silenced.as_slice() {
                [] => "nothing silenced".into(),
                areas => format!("{} silenced", area_names(areas)),
            };
            let reply = match before.reply.trim() {
                "" => "no words".into(),
                reply => reply.to_string(),
            };
            Some((format!("Reply before this change ({set}): "), reply))
        })
    };
    view! {
        <section>
            <div class="head">
                <div>
                    <h2>"Which areas are lighting up"</h2>
                    <p class="small soft">
                        "Activity on this token against each area's own average (the tick). Silence switches off an area's most specialized neurons, 1 to 3% of all neurons. Ask again and any change in the reply comes from that."
                    </p>
                </div>
                <button
                    id="again"
                    disabled=move || !scope.read(|v| v.can_ask_again())
                    on:click=move |_| scope.act(|v| v.ask_again())
                >
                    "Ask again"
                </button>
            </div>
            <div id="areas">{Area::ALL.map(row).collect_view()}</div>
            {move || before().map(|(label, reply)| view! {
                <p id="before" class="small"><span class="soft">{label}</span>{reply}</p>
            })}
        </section>
    }
}

#[component]
pub fn NextWord(scope: Scope) -> impl IntoView {
    let rows =
        Memo::new(move |_| scope.read(|v| v.frame().map(|f| f.lens.clone()).unwrap_or_default()));
    view! {
        <section>
            <h2>"How the next word takes shape"</h2>
            <p class="small soft">
                "The model's best guess if it had to stop after each layer. Recently used words are then marked down to avoid loops, so the reply sometimes takes the runner-up."
            </p>
            <div id="lens">
                {move || rows.get().into_iter().map(|row| {
                    let depth = match usize::from(row.depth) {
                        LAYERS => "Final".into(),
                        depth => format!("Layer {depth}"),
                    };
                    let word = match visible(&row.text).trim() {
                        "" => "space".to_string(),
                        word => word.into(),
                    };
                    view! {
                        <div class="g">
                            <span class="soft num">{depth}</span>
                            <div>
                                <b style:width=format!("{:.1}%", row.probability * 100.0)></b>
                                <span>{word}</span>
                            </div>
                            <span class="num">{percent(row.probability)}</span>
                        </div>
                    }
                }).collect_view()}
            </div>
        </section>
    }
}

#[component]
pub fn Heads(scope: Scope) -> impl IntoView {
    let canvas_ref = NodeRef::<Canvas>::new();
    let resized = RwSignal::new(0u32);
    Effect::new(move || {
        if let Some(canvas) = canvas_ref.get() {
            on_resize(&canvas, move || resized.update(|n| *n += 1));
        }
    });
    let strengths =
        Memo::new(move |_| scope.read(|v| v.frame().map(|f| f.heads.clone()).unwrap_or_default()));
    let selected = Memo::new(move |_| scope.read(|v| v.head()));
    Effect::new(move || {
        resized.track();
        if let Some(canvas) = canvas_ref.get() {
            strengths.with(|s| draw_heads(&canvas, s, selected.get()));
        }
    });
    let on_click = move |event: MouseEvent| {
        let Some(canvas) = canvas_ref.get_untracked() else {
            return;
        };
        let bounds = canvas.get_bounding_client_rect();
        let across = (f64::from(event.client_x()) - bounds.left()) / bounds.width();
        let down = (f64::from(event.client_y()) - bounds.top()) / bounds.height();
        let layer = ((across * LAYERS as f64) as usize).min(LAYERS - 1);
        let head = ((down * HEADS as f64) as usize).min(HEADS - 1);
        let head = Some(layer * HEADS + head);
        scope.update(|v| v.select_head(if v.head() == head { None } else { head }));
    };
    view! {
        <section>
            <h2>"Attention heads"</h2>
            <p class="small soft">
                "Layers run left to right, nine heads each. Brighter means a stronger output than usual for that head. Pick one to see where it looks in the conversation."
            </p>
            <canvas
                id="heads"
                role="img"
                aria-label="Strength of 270 attention heads on this token"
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
                    {(0..LAYERS).map(|layer| view! {
                        <optgroup label=format!("Layer {}", layer + 1)>
                            {(0..HEADS).map(|head| {
                                let index = layer * HEADS + head;
                                let name = format!("Layer {}, head {}", layer + 1, head + 1);
                                view! { <option value=index.to_string()>{name}</option> }
                            }).collect_view()}
                        </optgroup>
                    }).collect_view()}
                </select>
            </div>
        </section>
    }
}

fn draw_heads(canvas: &web_sys::HtmlCanvasElement, strengths: &[u8], selected: Option<usize>) {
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
    let (across, down) = (width / LAYERS as f64, height / HEADS as f64);
    let corner = |index: usize| {
        let (layer, head) = (index / HEADS, index % HEADS);
        (layer as f64 * across + ratio, head as f64 * down + ratio)
    };
    let (cell_width, cell_height) = (across - 2.0 * ratio, down - 2.0 * ratio);
    for (index, &stored) in strengths.iter().take(ALL_HEADS).enumerate() {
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
pub fn Neurons(scope: Scope) -> impl IntoView {
    let strongest = Memo::new(move |_| scope.read(|v| v.strongest(5)));
    let selected = Memo::new(move |_| scope.read(|v| v.neuron()));
    let rows = move || {
        let neurons = strongest.get().into_iter();
        neurons
            .map(|(id, stored)| {
                let area = scope.viewer.with_untracked(|v| v.area_of(id));
                view! {
                    <button
                        type="button"
                        aria-pressed=move || (selected.get() == Some(id)).to_string()
                        on:click=move |_| scope.act(|v| v.select_neuron(id))
                    >
                        <i style:background=area_color(area)></i>
                        <span>{neuron_name(id)}</span>
                        <span class="num">{strength(stored)}</span>
                    </button>
                }
            })
            .collect_view()
    };
    view! {
        <section>
            <h2>"Single neurons"</h2>
            <p class="small soft">
                "The ones furthest above their own usual level on this token. You can also click any dot above."
            </p>
            <div id="strong">{rows}</div>
            {move || selected.get().map(|_| view! { <NeuronDetails scope/> })}
        </section>
    }
}

fn words(list: &[String]) -> impl IntoView + use<> {
    let names = list.iter().map(|w| token_name(w));
    names
        .map(|name| view! { <span class="w">{name}</span> })
        .collect_view()
}

#[component]
fn NeuronDetails(scope: Scope) -> impl IntoView {
    let summary = move || {
        scope.read(|v| {
            let id = v.neuron()?;
            let stored = v.activation(id)?;
            Some(format!(
                "{}, {} area. {:.1}× its usual strength on this token.",
                neuron_name(id),
                v.area_of(id).name(),
                decode_strength(stored)
            ))
        })
    };
    let fires_on =
        Memo::new(move |_| scope.read(|v| v.neuron().map(|id| v.fires_on(id)).unwrap_or_default()));
    let pushes = Memo::new(move |_| {
        scope.read(|v| {
            let pushes = v.pushes()?;
            // A negative activation turns the push around.
            let negative = v.activation(pushes.neuron)? < 0;
            let (toward, away) = (pushes.toward.clone(), pushes.away.clone());
            Some(if negative {
                (away, toward)
            } else {
                (toward, away)
            })
        })
    });
    let model = Memo::new(move |_| {
        scope.read(|v| match v.model() {
            ModelState::Loading { .. } => ModelState::Checking,
            other => other,
        })
    });
    view! {
        <div id="cell">
            <div>{summary}</div>
            <div>
                "Fires hardest here on: "
                {move || match fires_on.get().as_slice() {
                    [] => "nothing in this conversation".into_any(),
                    list => words(list).into_any(),
                }}
            </div>
            {move || match (pushes.get(), model.get()) {
                (Some((toward, away)), _) => view! {
                    <div>"Right now it nudges the next word toward: " {words(&toward)}</div>
                    <div>"And away from: " {words(&away)}</div>
                }.into_any(),
                (None, ModelState::Ready) => ().into_any(),
                (None, state) => view! {
                    <button
                        class="small"
                        disabled=state != ModelState::Absent || !scope.read(|v| v.can_run())
                        on:click=move |_| scope.act(|v| v.load_model())
                    >
                        {if state == ModelState::Absent {
                            "Load the model to see which words it pushes"
                        } else {
                            "Loading the model…"
                        }}
                    </button>
                }.into_any(),
            }}
        </div>
    }
}

#[component]
pub fn WhatIsReal(note: String) -> impl IntoView {
    view! {
        <section class="ruled" id="truth">
            <h2>"What is real here, and what is drawn"</h2>
            <p class="soft">
                "The activations, attention and guesses come straight from the model as it runs. Its weights never change: all of them are used on every token, and what varies is how strongly each neuron activates. Each of the 46,080 neurons stands for 1,728 of those weights."
            </p>
            <p class="soft">
                "Brightness is a neuron's strength against its own usual level. It is not importance: a bright neuron can matter little for the next word, and a dim one a lot."
            </p>
            <p class="soft">
                "The brain shape is drawn. A language model has no physical layout. "
                {note}
            </p>
            <p class="soft">
                "Silencing an area is a small experiment, not proof of what it does. In a test of one prompt for each area, silencing Code, Numbers and Feelings removed the matching skill, while the same number of random neurons mostly did not. The effect was weak for Places and for Body and nature. None of this carries over to other models."
            </p>
            <p class="soft">
                "SmolLM2-135M is tiny next to the assistants people use daily, so it gets facts wrong. The same machinery is at work in larger ones. Your messages stay in this page."
            </p>
            <p class="small soft">
                "Model: "
                <a href="https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct">
                    "SmolLM2-135M-Instruct"
                </a>
                " by Hugging Face, Apache 2.0, 4-bit weights."
            </p>
        </section>
    }
}
