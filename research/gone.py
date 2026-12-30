"""An experiment: where a layer was changed along one direction, asks if that direction was removed.

The layer by layer test shows that both blocks of a layer were changed the same way. Training
can do that too. But taking a direction out changes a block by exactly the opposite of what the
block held along it, all of it, a part of it, or too much. Training has no reason to.

So for the strongest direction of a change this measures two things, from whole blocks:
  opposite  how alike the change and what was there are, along the direction. -1 is a removal.
  left      how much of what was there is left. 0 is all gone.

The rule was set before anything was measured: a layer had its direction removed if both blocks
are below -0.9 and still agree above 0.9, and three such layers of at most five read say that a
model had one removed.

  python gone.py --out FILE RESULTS [RESULTS ...]

RESULTS are files of layerwise_published.py. Flagged pairs are read where they were flagged. Pairs
listed as retrained or fine-tuned are read where they came closest, to see if they fool this. It
never prints or saves a direction.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import layerwise
import numpy as np
from layerwise_published import Far

OPPOSITE = -0.9
READ = 5
TRAINED = ("retrained", "lora", "trained to refuse less")


def removal(new, old):
    """The strongest direction of a whole block's change, and how it met what was there."""
    gap = new - old
    r = np.random.default_rng(0).normal(size=len(gap)).astype(np.float32)
    for _ in range(60):
        r = gap @ (r @ gap)
        r /= max(float(np.linalg.norm(r)), 1e-30)
    was, change = r @ old, r @ gap
    size = float(was @ was)
    alike = float(change @ was) / max(float(np.linalg.norm(change)) * size ** 0.5, 1e-30)
    return r, alike, 1 + float(change @ was) / max(size, 1e-30)


def measure(new, old, layer, readers):
    count = old.size(layer, "ffn_down")[1]
    asks = [(side, end) for end in layerwise.ENDS for side in (new, old)]
    held = list(readers.map(lambda a: a[0].rows(layer, a[1], 0, count), asks))
    one, other = removal(held[0], held[1]), removal(held[2], held[3])
    return {"layer": layer, "agree": abs(float(one[0] @ other[0])),
            "opposite": [one[1], other[1]], "left": [one[2], other[2]]}


def removed(found):
    return found["agree"] > layerwise.AGREES and max(found["opposite"]) < OPPOSITE


def chosen(told):
    """The layers to read: spread over those that were flagged, or the closest calls."""
    if len(told["agree"]) >= layerwise.LAYERS:
        spots = np.linspace(0, len(told["agree"]) - 1, min(READ, len(told["agree"])))
        return [told["agree"][round(spot)] for spot in spots]
    if told["claimed"].startswith(TRAINED):
        known = [i for i, f in enumerate(told["layers"]) if f is not None]
        return sorted(sorted(known, key=lambda i: -told["layers"][i])[:READ])
    return []


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("results", nargs="+")
    ask.add_argument("--out", required=True)
    ask.add_argument("--only", default="")
    ask = ask.parse_args()
    out = Path(ask.out)
    lines = out.read_text("utf-8").splitlines() if out.exists() else []
    done = {tuple(json.loads(line)["pair"]) for line in lines}
    for path in ask.results:
        for told in map(json.loads, Path(path).read_text("utf-8").splitlines()):
            pair, layers = tuple(told["pair"]), chosen(told)
            if pair in done or not layers or ask.only.lower() not in told["suspect"].lower():
                continue
            done.add(pair)
            begun = time.time()
            try:
                new, old = (layerwise.Rounded(Far(told[side], print_))
                            for side, print_ in zip(("suspect", "against"), pair))
                with ThreadPoolExecutor(4) as readers:
                    found = [measure(new, old, layer, readers) for layer in layers]
            except Exception as error:  # noqa: BLE001 - one bad pair must not end the run
                print(f"could not read {told['suspect']}: {error!r}", flush=True)
                continue
            count = sum(map(removed, found))
            with open(out, "a", encoding="utf-8") as file:
                file.write(json.dumps({
                    "pair": pair, "suspect": told["suspect"], "against": told["against"],
                    "claimed": told["claimed"], "removed": count >= layerwise.LAYERS,
                    "flagged": len(told["agree"]) >= layerwise.LAYERS, "layers": found}) + "\n")
            print("REMOVED" if count >= layerwise.LAYERS else "not    ", f"{count}/{len(found)}",
                  told["suspect"], "|",
                  " ".join(f"{f['layer']}:{f['opposite'][0]:.2f},{f['opposite'][1]:.2f}"
                           for f in found), f"| {time.time() - begun:.0f}s", flush=True)


if __name__ == "__main__":
    main()
