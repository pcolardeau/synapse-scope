#!/bin/bash
# Installs Trunk, wasm-bindgen and wasm-opt for the workflows, and checks each download.
set -euo pipefail
tools="$RUNNER_TEMP/tools"
mkdir -p "$tools"
get() {
  curl -fsSL --retry 3 -o "$RUNNER_TEMP/tool.tgz" "$1"
  echo "$2  $RUNNER_TEMP/tool.tgz" | sha256sum -c
  tar -xzf "$RUNNER_TEMP/tool.tgz" -C "$tools"
}
get https://github.com/trunk-rs/trunk/releases/download/v0.22.3/trunk-x86_64-unknown-linux-gnu.tar.gz 755255661b7742c87dcf7f966d71c5b0b36cc45ab937305f3a5d297c46f5e797
get https://github.com/wasm-bindgen/wasm-bindgen/releases/download/0.2.131/wasm-bindgen-0.2.131-x86_64-unknown-linux-musl.tar.gz 98086fb6ceb07d67906c476c7d1ea86fa1a0c6b8ccf5d1023acdaf7088fec862
get https://github.com/WebAssembly/binaryen/releases/download/version_134.a/binaryen-version_134.a-x86_64-linux.tar.gz 1d36402f83ccef82f7d53ed5cc4a1f55b73b4e9e141e469397cdcdc33d46f6dd
{
  echo "$tools"
  echo "$tools/wasm-bindgen-0.2.131-x86_64-unknown-linux-musl"
  echo "$tools/binaryen-version_134.a/bin"
} >> "$GITHUB_PATH"
