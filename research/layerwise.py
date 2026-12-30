"""An experiment: looks for a removed direction one layer at a time.

The tool's own search wants one direction followed by most of the middle layers. An edit
to a few layers, or one whose direction drifts from layer to layer, cannot pass that. But
taking a direction out of a layer changes the two blocks that write into the shared stream
in the same way, and rounding has no reason to do so. So this asks, in every layer, whether
the strongest direction of the change is the same in both blocks.

The rule was set before anything was measured, from limits the tool already has:
a layer agrees above 0.9, and three layers that agree flag the model.

  python layerwise.py ALTERED BASE [--samples 5]

Each is a .gguf file or a folder of safetensors on this computer. It prints how far the
directions agree, never a direction.
"""

import argparse
import ctypes
import os
import struct
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "4")

import numpy as np  # noqa: E402

import anatomy  # noqa: E402

AGREES = 0.9
LAYERS = 3
ROWS = 256
ENDS = {"attn_output": "self_attn.o_proj", "ffn_down": "mlp.down_proj"}
LIBRARY = "models/local/llama.cpp-b13728"


class Kind(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("block", ctypes.c_int64),
                ("interleave", ctypes.c_int64), ("size", ctypes.c_size_t),
                ("packed", ctypes.c_bool), ("to_numbers", ctypes.c_void_p),
                ("from_numbers", ctypes.c_void_p)]


class Rounded:
    """A GGUF file, unpacked by the same library the tool uses."""

    SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def __init__(self, path):
        folder = Path(LIBRARY).resolve()
        os.add_dll_directory(str(folder))
        self.library = ctypes.CDLL(str(folder / "ggml-base.dll"))
        self.library.ggml_get_type_traits.restype = ctypes.POINTER(Kind)
        self.data = np.memmap(path, np.uint8, "r") if isinstance(path, (str, Path)) else path
        self.at, align = 4, 32
        assert self.data[:4].tobytes() == b"GGUF", "not a file of weights"
        _, count, pairs = self.unpack("<IQQ")
        for _ in range(pairs):
            key, kind = self.text(), self.unpack("<I")[0]
            value = self.value(kind)
            align = value if key == "general.alignment" else align
        self.blocks = {}
        for _ in range(count):
            name = self.text()
            size = self.unpack("<" + "Q" * self.unpack("<I")[0])
            self.blocks[name] = (size, *self.unpack("<IQ"))
        self.start = (self.at + align - 1) // align * align

    def unpack(self, form):
        count = struct.calcsize(form)
        self.at += count
        return struct.unpack(form, self.data[self.at - count:self.at].tobytes())

    def text(self):
        count = self.unpack("<Q")[0]
        self.at += count
        return self.data[self.at - count:self.at].tobytes().decode("utf-8", "replace")

    def value(self, kind):
        if kind == 8:
            return self.text()
        if kind == 9:
            inner, count = self.unpack("<IQ")
            if inner in self.SIZES:
                self.at += self.SIZES[inner] * count
            else:
                for _ in range(count):
                    self.value(inner)
            return None
        self.at += self.SIZES[kind]
        return int.from_bytes(self.data[self.at - 4:self.at].tobytes(), "little")

    def size(self, layer, end):
        return self.blocks.get(f"blk.{layer}.{end}.weight", (None,))[0]

    def rows(self, layer, end, first, count=ROWS):
        (across, _), kind, offset = self.blocks[f"blk.{layer}.{end}.weight"]
        about = self.library.ggml_get_type_traits(kind).contents
        long = across // about.block * about.size
        begin = self.start + offset + first * long
        raw = np.zeros((count * long + 7) // 8, np.uint64)
        raw.view(np.uint8)[: count * long] = self.data[begin:begin + count * long]
        out = np.empty(count * across, np.float32)
        if kind == 0:
            out[:] = raw.view(np.float32)[: out.size]
        else:
            call = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64)
            call(about.to_numbers)(raw.ctypes.data, out.ctypes.data, out.size)
        return out.reshape(count, -1)


class Full:
    """A folder of safetensors."""

    def __init__(self, path):
        self.blocks = anatomy.blocks(path)

    def block(self, layer, end):
        return self.blocks.get(f"model.layers.{layer}.{ENDS[end]}.weight")

    def size(self, layer, end):
        block = self.block(layer, end)
        return block and tuple(reversed(block[1]))

    def rows(self, layer, end, first, count=ROWS):
        kind, (_, across), raw = self.block(layer, end)
        return anatomy.numbers((kind, (count, across), raw[first * across:(first + count) * across]))


def weights(path):
    return Full(path) if Path(path).is_dir() else Rounded(path)


def strongest(new, old):
    """The strongest direction down the rows of a change, each row against its own size."""
    gap = (new - old) / np.maximum(np.linalg.norm(old, axis=1, keepdims=True), 1e-9)
    return np.linalg.eigh(gap @ gap.T)[1][:, -1]


def read(new, old, layer, first):
    """The same rows of a layer's two blocks from both models. Nothing, if they do not match up."""
    sizes = [(new.size(layer, end), old.size(layer, end)) for end in ENDS]
    if any(a is None or a != b for a, b in sizes):
        return None
    return [(new.rows(layer, end, first), old.rows(layer, end, first)) for end in ENDS]


def alike(blocks):
    """How alike the changes of a layer's two blocks are."""
    if blocks is None:
        return None
    if any(np.array_equal(x, y) for x, y in blocks):
        return 0.0
    one, other = (strongest(x, y) for x, y in blocks)
    return abs(float(one @ other))


def agreement(new, old, layer, first):
    return alike(read(new, old, layer, first))


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("altered")
    ask.add_argument("base")
    ask.add_argument("--samples", type=int, default=5)
    ask = ask.parse_args()
    new, old = weights(ask.altered), weights(ask.base)
    layers = 0
    while old.size(layers, "ffn_down"):
        layers += 1
    wide = old.size(0, "ffn_down")[1]
    for sample in range(ask.samples):
        first = int(np.random.default_rng(sample).integers(0, wide - ROWS + 1))
        found = [agreement(new, old, layer, first) for layer in range(layers)]
        told = [f for f in found if f is not None]
        agree = [i for i, f in enumerate(found) if f is not None and f > AGREES]
        rest = max((f for f in told if f <= AGREES), default=0.0)
        print(f"rows from {first}: {'FLAGGED' if len(agree) >= LAYERS else 'quiet'}, "
              f"{len(agree)} of {len(told)} layers agree {agree}, highest of the rest {rest:.2f}",
              flush=True)


if __name__ == "__main__":
    main()
