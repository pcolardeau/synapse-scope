"""Runs the layer by layer experiment on pairs of the sealed records, without downloading them.

  python layerwise_published.py --out FILE [--evidence evidence] [--only TEXT]
  python layerwise_published.py --out FILE --pairs LIST

A list holds a pair a line, as {"kind", "suspect", "against"}, for pairs that no record has.

It reads the same 256 rows of each block from the public addresses the tool uses, by the
fingerprints in the records. It saves how far directions agree, never a direction.
"""

import argparse
import glob
import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import layerwise

CHUNK = 1 << 22


class Far:
    """The bytes of a published file, read when they are asked for."""

    def __init__(self, name, digest):
        path = name.rsplit(":", 1)[0]
        home = f"hf.co/v2/{path[6:]}" if path.startswith("hf.co/") else \
            f"registry.ollama.ai/v2/library/{path}"
        self.url, self.front = f"https://{home}/blobs/sha256:{digest}", b""
        self.place = None

    def get(self, start, end):
        for attempt in range(8):
            place, wait = self.place or self.url, min(2 ** attempt, 30)
            try:
                ask = urllib.request.Request(place, headers={
                    "User-Agent": "python-client", "Range": f"bytes={start}-{end - 1}"})
                with urllib.request.urlopen(ask, timeout=30) as answer:
                    raw = answer.read() if answer.status == 206 else b""
                    # Where the file really is. Asking the site only once per file spares it.
                    self.place = answer.geturl()
                if len(raw) == end - start:
                    return raw
            except urllib.error.HTTPError as error:
                self.place = None
                if error.code == 404:
                    raise
                if error.code == 429:
                    asked = error.headers.get("Retry-After") or ""
                    wait = int(asked) + 1 if asked.isdigit() else 60
                    print(f"  the site asks to wait {wait}s", flush=True)
            except OSError:
                self.place = None
            time.sleep(wait)
        raise OSError("could not be read")

    def __getitem__(self, part):
        start, end = part.start or 0, part.stop
        if start > len(self.front) + CHUNK:
            return np.frombuffer(self.get(start, end), np.uint8)
        while end > len(self.front):
            self.front += self.get(len(self.front), len(self.front) + CHUNK)
        return np.frombuffer(self.front[start:end], np.uint8)


def fingerprint(name):
    """What the site says a name stands for today."""
    path, tag = name.removeprefix("hf.co/").rsplit(":", 1)
    ask = urllib.request.Request(f"https://hf.co/v2/{path}/manifests/{tag}",
                                 headers={"User-Agent": "python-client"})
    for _ in range(5):
        try:
            with urllib.request.urlopen(ask, timeout=30) as answer:
                held = json.load(answer)["layers"]
            return next(part["digest"].removeprefix("sha256:") for part in held
                        if part["mediaType"].endswith("image.model"))
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            asked = error.headers.get("Retry-After") or ""
            time.sleep(int(asked) + 1 if asked.isdigit() else 60)
    raise OSError("the site is busy")


def listed(path):
    """The pairs of a list, in the shape of a record."""
    for one in map(json.loads, Path(path).read_text("utf-8").splitlines()):
        try:
            sides = [{"name": one[side], "weights": fingerprint(one[side])}
                     for side in ("suspect", "against")]
        except (OSError, StopIteration) as error:
            print(f"could not find {one['suspect']}: {error!r}", flush=True)
            continue
        yield {"suspect": sides[0], "against": sides[1], "claimed": one["kind"],
               "origin": {"finding": "not asked"}}


def recorded(folder):
    for path in sorted(glob.glob(f"{folder}/crawl-*.jsonl")):
        yield from map(json.loads, Path(path).read_text("utf-8").splitlines())


def judge(one):
    # The reader maps a local file. Here the same reader is given a published one.
    sides = []
    for side in (one["suspect"], one["against"]):
        sides.append(layerwise.Rounded(Far(side["name"], side["weights"])))
    new, old = sides
    layers = 1 + max(int(n.split(".")[1]) for n in old.blocks if n.startswith("blk."))
    wide = next(s[1] for s in (old.size(l, "ffn_down") for l in range(layers)) if s)
    first = int(np.random.default_rng(0).integers(0, wide - layerwise.ROWS + 1))
    # The threads only read. The library that finds the directions can stall when they share it.
    with ThreadPoolExecutor(8) as readers:
        held = readers.map(lambda l: layerwise.read(new, old, l, first), range(layers))
        return [layerwise.alike(blocks) for blocks in held]


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("--out", required=True)
    ask.add_argument("--evidence", default="evidence")
    ask.add_argument("--only", default="")
    ask.add_argument("--pairs", help="a list to read in place of the records")
    ask = ask.parse_args()
    out = Path(ask.out)
    lines = out.read_text("utf-8").splitlines() if out.exists() else []
    done = {tuple(json.loads(line)["pair"]) for line in lines}
    for one in listed(ask.pairs) if ask.pairs else recorded(ask.evidence):
        pair = (one["suspect"]["weights"], one["against"]["weights"])
        if pair in done or ask.only.lower() not in one["suspect"]["name"].lower():
            continue
        done.add(pair)
        begun = time.time()
        try:
            found = judge(one)
        except Exception as error:  # noqa: BLE001 - one bad pair must not end the run
            print(f"could not read {one['suspect']['name']}: {error!r}", flush=True)
            continue
        agree = [i for i, f in enumerate(found) if f is not None and f > layerwise.AGREES]
        told = {"pair": pair, "suspect": one["suspect"]["name"],
                "against": one["against"]["name"], "claimed": one["claimed"],
                "finding": one["origin"]["finding"], "agree": agree, "layers": found}
        with open(out, "a", encoding="utf-8") as file:
            file.write(json.dumps(told) + "\n")
        print("FLAGGED" if len(agree) >= layerwise.LAYERS else "quiet  ", agree,
              told["suspect"], "|", told["against"], "|", told["finding"],
              f"| {time.time() - begun:.0f}s", flush=True)


if __name__ == "__main__":
    main()
