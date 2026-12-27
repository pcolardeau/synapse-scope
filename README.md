# Synapse Scope

Chat with a small language model that runs inside a web page, and watch its 46,080 neurons and 270 attention heads work on every word.

![The page: a brain-shaped cloud of colored dots, with a conversation beside it](docs/screenshot.png)

The page opens with a recording. Send a message, and it downloads the model once (98 MB) and runs it in your browser. There is no server and no tracking: your messages never leave the page.

## What it shows

- **The brain.** One dot for each neuron. Each token sweeps through the 30 layers in order.
- **The conversation.** One element for each token. Earlier words light up by how much attention the current one pays them.
- **Areas.** Seven groups of neurons, each compared with its own average. Six can be silenced, to see how the reply changes.
- **How the next word takes shape.** The model's best guess after 5, 10, 15, 20, 25, 28 and 30 layers.
- **Attention heads.** All 270, and where each one looks.
- **Single neurons.** What each one fires on, and which words it pushes toward and away from.
- **What drove this word.** How much each neuron and layer raised or lowered the score of the word that came next.

## What is real, and what is not

- The weights are fixed, and all of them are used on every token. What varies is the **activations**, and those are what the page shows. Each neuron stands for 1,728 weights.
- Brightness is a neuron's strength compared with its own usual level. **It is not importance.**
- "What drove this word" does estimate influence, but only the direct effect. A neuron can also matter by feeding later layers, which it does not count.
- The brain shape is drawn. A language model has no physical layout.
- The areas come from running 60 chats on six topics and filing each neuron under the topic it responded to most. In 24 further chats, the matching area lit up most every time. About half the neurons (23,063) showed no clear favorite and are called General.
- Silencing an area turns off its most specialized neurons, 0.74% to 3.15% of all neurons. In a small test of one prompt for each area, silencing Code, Numbers and Feelings removed the matching skill, while the same number of random neurons mostly did not. The effect was weak for Places and for Body and nature.
- Findings about single neurons do not carry over to other models.

## Known limits

- The model is tiny and often wrong. Try the example prompts first.
- It remembers 512 tokens, about 350 words. A longer chat starts over, and a very long message is cut. The page says so when either happens.
- Replies stop at 120 tokens.
- There is no randomness, so one build always gives the same reply. Two builds can differ: rounding decides near ties.
- It needs WebAssembly SIMD, and WebGL2 for the brain. Without them, the rest of the page still works.
- The loaded model takes about 125 MB of memory, and a full chat up to 60 MB more. Phones have not been tested.

## Build it

You need [Rust](https://rustup.rs) (the right version installs itself), [Trunk](https://trunkrs.dev) 0.22.3 or later, and about 2 GB of disk space.

```sh
cargo xtask dist                      # download the model and build the page into dist/
cargo xtask fetch-model               # only download the model, for the tests
cargo test --workspace                # test everything except the page
cargo xtask browser-test              # test both pages in Chrome; needs chromedriver and build-local
```

To work on the page, run `cargo xtask fetch-model` and `cargo xtask split-model` once, then `trunk serve --release` in `crates/synapse-web`.

There is a command-line tool as well:

```sh
cargo run --release -p synapse-cli -- chat "What is 12 plus 30?" --silence numbers
cargo run --release -p synapse-cli -- inspect "What is 12 plus 30?"
cargo run --release -p synapse-cli -- --help
```

## Look inside your own models

A second version does the same for the models that [Ollama](https://ollama.com) runs on your computer. Llama 3.1 8B, for example, has 458,752 neurons and 1,024 heads.

On Windows, start Ollama and double-click `Synapse Scope.cmd`. It builds the program the first time, then opens your browser. Pick a model and press **Set it up**. That takes a few minutes for each model, once.

Ollama does not reveal what happens inside a model, only the words and how likely each one was. So this version works in two steps:

1. Ollama writes the reply.
2. [llama.cpp](https://github.com/ggml-org/llama.cpp) reads the same words through the same weights, on the processor, and the program copies out every activation.

Both say how likely each word was, and the page shows the two numbers side by side. When they agree, what you see is what happened in Ollama too.

Below the brain, **The response** shows the whole reply, underlined in the color of the area that responded most to each token, with a chart of all areas from the first token to the last.

What to expect:

- **Disk space.** Each model needs a second copy of its weights, downloaded from Ollama's library into `models/local/`. If Ollama's own copy is in a form that llama.cpp cannot read, the current one from the library is used, and the page says so.
- **Memory.** The second copy is read straight from the file, so the system can let go of it when memory runs short. A 35-billion-weight model (21 GB) was tested next to Ollama on a computer with 64 GB. With less memory, large models get slow.
- **Which models.** Those from Ollama's library that chat in the Llama 3 or ChatML style, such as Llama 3 and Qwen. Setting up any other model ends with a message that says why it cannot be shown.
- **Mixture-of-experts models** have too many neurons to draw. Each dot is a whole expert instead, lit by how much the model relied on it.
- **Limits.** A chat holds 4,096 tokens and a reply 250. Thinking is switched off. Areas cannot be silenced.
- **Privacy.** The program only listens on your own computer, and only answers its own page. The internet is used to set a model up, and for nothing else.

The same from a terminal:

```sh
cargo xtask build-local                          # build it into dist-local/
dist-local/synapse-local setup llama3.1:8b       # set a model up
dist-local/synapse-local check llama3.1:8b       # compare Ollama with the replay, word by word
dist-local/synapse-local                         # open the page
```

Only Windows on x86-64 downloads llama.cpp by itself. Elsewhere, the program says which release to put where. That has not been tested.

## How it works

| Crate | What it does |
|---|---|
| `synapse-core` | Reads the model file, runs it, and records every activation. No web code. |
| `synapse-worker` | Runs the core in a Web Worker, with SIMD. Downloads and checks the model. |
| `synapse-web` | The page: Leptos for the panels, WebGL2 for the brain. |
| `synapse-brain` | The brain itself, which both pages share. |
| `synapse-protocol` | The messages between a page and its engine. |
| `synapse-local` | Chats through Ollama, replays through llama.cpp, and serves the page. |
| `synapse-local-web` | The page for your own models. |
| `synapse-cli` | The same engine in a terminal, and the tools that made the area map. |
| `synapse-e2e` | Tests of the finished page in a real browser. |
| `xtask` | Downloads the model and builds the page. |

The engine is checked against numbers measured from an earlier C version and from llama.cpp, both natively and in Chrome. [SPEC.md](SPEC.md) has the details.

## Credits

The model is [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by Hugging Face, under Apache 2.0. The font is [Hanken Grotesk](https://github.com/marcologous/hanken-grotesk). See [NOTICE](NOTICE). The code here is under the [MIT License](LICENSE).
