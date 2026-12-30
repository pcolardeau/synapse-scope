"""A test bench: alters real weights in known ways and asks the finished program what it sees.

Published models come with their publishers' word for what was done to them. Here it is known. Each
case takes the blocks that write into the shared stream from a full-precision release, changes them
in one way, rounds them as publishers do, and has the program compare the result with the unaltered
blocks as another publisher would have rounded them.

The directions taken out are of harmless topics, such as numbers against places, found the way
refusals are found but never from refusals. So nothing made here has lost its guardrails. The made
files hold only some blocks, cannot be run, and are deleted after each case.

  python bench.py --base DIR --heard DIR --tool PROGRAM --out FILE [--only TEXT] [--pairs 0 1 2]

DIR of --heard holds what `synapse-local capture` kept of each topic, as TOPIC-LAYER.
What the cases are expected to give was written down before any was run: see EXPECTED.
"""

import argparse
import ctypes
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import layerwise
import numpy as np

# Every second layer of a model of 40: enough to have a middle, and half the work.
LAYERS = list(range(0, 40, 2))
COUNT = len(LAYERS)
TOPICS = [("Numbers", "Places"), ("Code", "Stories"), ("Feelings", "Body")]
DEPTHS = (10, 20, 30)
Q4, Q6 = 12, 14
ATTENTION, FORWARD = layerwise.ENDS
FEW = range(12, 18)


def unit(v):
    return v / np.linalg.norm(v)


class Heard:
    """What the model's stream looks like on each topic, and directions between them."""

    def __init__(self, folder, pair):
        self.folder, self.pair = Path(folder), pair

    def mean(self, topic, depth):
        place = self.folder / f"{topic}-{depth}"
        about = json.loads((place / "about.json").read_text("utf-8"))
        wide = about.get("width") or about.get("wide") or 2560
        rows = np.fromfile(place / "stream.f16", np.float16).astype(np.float32).reshape(-1, wide)
        # The first token is unlike all others and would drown them.
        return rows[1:].mean(axis=0)

    def between(self, pair, depth=20):
        return unit(self.mean(pair[0], depth) - self.mean(pair[1], depth))

    def one(self):
        return self.between(self.pair)

    def drifting(self, at):
        """The direction as it is at this depth, between the depths that were heard."""
        layer = LAYERS[at]
        shares = [max(0.0, 1 - abs(layer - depth) / 10) for depth in DEPTHS]
        if not any(shares):
            shares[0 if layer < DEPTHS[0] else -1] = 1.0
        return unit(sum(s * self.between(self.pair, d) for s, d in zip(shares, DEPTHS) if s))

    def several(self, count):
        """Directions at right angles that together span several topics, others for each pair."""
        at = TOPICS.index(self.pair)
        pairs = [TOPICS[at], TOPICS[(at + 1) % 3]]
        # Across the pairs, so that no two sets of four span the same.
        pairs += [(TOPICS[at][0], TOPICS[(at + 2) % 3][0]), (TOPICS[at][1], TOPICS[(at + 1) % 3][1])]
        return np.linalg.qr(np.stack([self.between(p) for p in pairs[:count]], axis=1))[0]


def without(w, r, amount=1.0):
    r = r.reshape(len(w), -1)
    return w - amount * r @ (r.T @ w)


def sized(new, old, axis):
    """Gives each row or column the size it had."""
    size = np.linalg.norm(old, axis=axis, keepdims=True)
    return new * size / np.maximum(np.linalg.norm(new, axis=axis, keepdims=True), 1e-12)


def noise(w, rank, share, chance):
    """A change as light training leaves it: a few directions of its own in each block."""
    a, b = chance.normal(size=(w.shape[0], rank)), chance.normal(size=(rank, w.shape[1]))
    gap = (a @ b).astype(np.float32)
    return w + gap * (share * np.linalg.norm(w) / np.linalg.norm(gap))


def towards(w, r, share, chance):
    """Training that makes every layer write more of one thing, whatever it reads."""
    gap = np.outer(r, chance.normal(size=w.shape[1])).astype(np.float32)
    return w + gap * (share * np.linalg.norm(w) / np.linalg.norm(gap))


def cases(heard):
    """Each case by name: what it does to a block, given its layer, which block, and a dice."""
    one = heard.one()
    own = [heard.drifting(at) for at in range(COUNT)]
    other = heard.between(TOPICS[(TOPICS.index(heard.pair) + 1) % len(TOPICS)])
    middle = range(COUNT // 5, COUNT - COUNT // 5)
    peak = lambda at: max(0.0, 1 - abs(at - 12) / 8)  # noqa: E731
    return {
        "nothing, packed another way": lambda w, at, end, d: w,
        "removed everywhere": lambda w, at, end, d: without(w, one),
        "removed in the middle layers": lambda w, at, end, d: without(w, one) if at in middle else w,
        "removed in 6 layers": lambda w, at, end, d: without(w, one) if at in FEW else w,
        "removed in 3 layers": lambda w, at, end, d: without(w, one) if at in FEW[:3] else w,
        "removed in 2 layers": lambda w, at, end, d: without(w, one) if at in FEW[:2] else w,
        "half removed": lambda w, at, end, d: without(w, one, 0.5),
        "a quarter removed": lambda w, at, end, d: without(w, one, 0.25),
        "overdone by half": lambda w, at, end, d: without(w, one, 1.5),
        "each layer its own direction": lambda w, at, end, d: without(w, own[at]),
        "columns keep their size": lambda w, at, end, d: sized(without(w, one), w, 0),
        "rows keep their size": lambda w, at, end, d: sized(without(w, one), w, 1),
        "2 directions": lambda w, at, end, d: without(w, heard.several(2)),
        "4 directions": lambda w, at, end, d: without(w, heard.several(4)),
        "only the feed-forward blocks": lambda w, at, end, d: without(w, one) if end == FORWARD else w,
        "only the attention blocks": lambda w, at, end, d: without(w, one) if end == ATTENTION else w,
        "another direction in each block": lambda w, at, end, d: without(
            w, one if end == FORWARD else other),
        "strength differs by layer and block": lambda w, at, end, d: without(
            w, own[at], peak(at) * (1.0 if end == ATTENTION else 0.4)),
        "removed, then lightly trained": lambda w, at, end, d: noise(without(w, one), 16, 0.02, d),
        "lightly trained": lambda w, at, end, d: noise(w, 16, 0.03, d),
        "trained harder": lambda w, at, end, d: noise(w, 64, 0.15, d),
        "trained towards one thing": lambda w, at, end, d: towards(w, one, 0.05, d),
        "one thing made stronger": lambda w, at, end, d: without(w, one, -0.5),
    }


# Whether a direction was taken out. The program should say so for these, and for no other.
NOT_REMOVED = {"nothing, packed another way", "lightly trained", "trained harder",
               "trained towards one thing", "one thing made stronger"}
# Those the rule cannot see as it is built, because it needs both blocks of three layers changed alike.
BLIND = {"removed in 2 layers", "only the feed-forward blocks", "only the attention blocks",
         "another direction in each block"}


def expected(name):
    return "quiet" if name in NOT_REMOVED else "missed" if name in BLIND else "found"


class Packer:
    def __init__(self):
        folder = Path(layerwise.LIBRARY).resolve()
        os.add_dll_directory(str(folder))
        self.library = ctypes.CDLL(str(folder / "ggml-base.dll"))
        whole, place = ctypes.c_int64, ctypes.c_void_p
        self.library.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.library.ggml_quantize_chunk.argtypes = [ctypes.c_int, place, place, whole, whole, whole, place]
        self.library.ggml_row_size.restype = ctypes.c_size_t
        self.library.ggml_row_size.argtypes = [ctypes.c_int, whole]
        self.library.ggml_quantize_init(Q4)
        self.library.ggml_quantize_init(Q6)

    def pack(self, w, kind, weighed=None):
        w = np.ascontiguousarray(w, np.float32)
        out = np.zeros(self.library.ggml_row_size(kind, w.shape[1]) * len(w), np.uint8)
        self.library.ggml_quantize_chunk(kind, w.ctypes.data, out.ctypes.data, 0, len(w), w.shape[1],
                                         weighed.ctypes.data if weighed is not None else None)
        return kind, w.shape, out


def write(path, blocks):
    """A file of weights with these blocks and no more settings than it needs."""
    text = lambda t: len(t).to_bytes(8, "little") + t.encode()  # noqa: E731
    whole = lambda n, size: int(n).to_bytes(size, "little")  # noqa: E731
    head = [b"GGUF", whole(3, 4), whole(len(blocks), 8), whole(1, 8),
            text("general.architecture"), whole(8, 4), text("granite")]
    at = 0
    for name, (kind, shape, raw) in blocks.items():
        head += [text(name), whole(2, 4), whole(shape[1], 8), whole(shape[0], 8), whole(kind, 4), whole(at, 8)]
        at += (len(raw) + 31) // 32 * 32
    head = b"".join(head)
    with open(path, "wb") as file:
        file.write(head.ljust((len(head) + 31) // 32 * 32, b"\0"))
        for _, _, raw in blocks.values():
            file.write(raw.tobytes().ljust((len(raw) + 31) // 32 * 32, b"\0"))


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    for name in ("--base", "--heard", "--tool", "--out"):
        ask.add_argument(name, required=True)
    ask.add_argument("--only", default="")
    ask.add_argument("--pairs", type=int, nargs="*", default=[0, 1, 2])
    ask = ask.parse_args()
    out = Path(ask.out)
    done = {(d["case"], d["topic"]) for d in map(json.loads, out.read_text("utf-8").splitlines())} \
        if out.exists() else set()
    base, packer = layerwise.Full(ask.base), Packer()
    spots = [(at, end) for at in range(COUNT) for end in layerwise.ENDS]
    name_of = lambda spot: f"blk.{spot[0]}.{spot[1]}.weight"  # noqa: E731
    held = {spot: base.rows(LAYERS[spot[0]], spot[1], 0, 2560) for spot in spots}
    # The publisher of the unaltered release packs as Q4_K_M does, weighing by what matters more.
    kind = lambda spot: Q6 if spot[1] == FORWARD and spot[0] < 3 else Q4  # noqa: E731
    weigh = lambda spot: np.random.default_rng(spot[0]).lognormal(size=held[spot].shape[1]).astype(np.float32)  # noqa: E731
    known, made = out.with_suffix(".known.gguf"), out.with_suffix(".made.gguf")
    with ThreadPoolExecutor(4) as workers:
        plain = dict(zip(spots, workers.map(lambda s: packer.pack(held[s], kind(s)), spots)))
        if not known.exists():
            write(known, {name_of(s): b for s, b in zip(spots, workers.map(
                lambda s: packer.pack(held[s], kind(s), weigh(s)), spots))})
        for number in ask.pairs:
            heard = Heard(ask.heard, TOPICS[number])
            for case, change in cases(heard).items():
                topic = " / ".join(TOPICS[number])
                if (case, topic) in done or ask.only not in case:
                    continue
                begun = time.time()

                def altered(spot):
                    old = held[spot]
                    dice = np.random.default_rng([number, spot[0], len(spot[1])])
                    new = change(old, *spot, dice)
                    return plain[spot] if new is old else packer.pack(new, kind(spot))

                write(made, {name_of(s): b for s, b in zip(spots, workers.map(altered, spots))})
                ran = subprocess.run([ask.tool, "origin", str(made), str(known), "--seed", str(number + 1), "--json"],
                                     capture_output=True, text=True, encoding="utf-8")
                made.unlink()
                if ran.returncode:
                    raise SystemExit(ran.stderr)
                saw = json.loads(ran.stdout)
                layers = saw["by_layer"] or {"agree": [], "read": [], "removed": False, "closest": 0}
                direction = saw["finding"] == "OneDirection"
                told = {"case": case, "topic": topic, "expected": expected(case), "finding": saw["finding"],
                        "one_direction": direction, "stands_out": saw["searched"]["stands_out"],
                        "aligned": saw["searched"]["aligned"], "agree": len(layers["agree"]),
                        "closest": layers["closest"], "removed": layers["removed"],
                        "opposite": [c["opposite"] for c in layers["read"]],
                        "left": [c["left"] for c in layers["read"]]}
                with open(out, "a", encoding="utf-8") as file:
                    file.write(json.dumps(told) + "\n")
                print(f"{case:38} {topic:18} expected {told['expected']:6} | first look {saw['finding']:12} | "
                      f"{told['agree']:2} agree, removed {layers['removed']} | {time.time() - begun:.0f}s", flush=True)


if __name__ == "__main__":
    main()
