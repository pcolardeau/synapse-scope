"""Counts what the second look found, with uploads of one edit counted once and honest ranges.

  python score.py LAYERS [LAYERS ...] --gone GONE [GONE ...] [--bench RESULTS]

LAYERS and GONE are files of layerwise_published.py and gone.py, --bench one of bench.py. Several
publishers often pack the same altered model. Those are not separate tests, so they are grouped by
the name of what they packed and what it was compared with. The ranges are exact ones for a share
(Clopper and Pearson), at 95%.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

PLAIN = ("two plain", "two packings", "two requant", "ordinary", "queued, ordinary", "a requant")
TRAINED = ("retrained", "lora", "trained to refuse less")


def lines(paths):
    for path in paths:
        yield from map(json.loads, Path(path).read_text("utf-8").splitlines())


def kind(claimed):
    return "plain" if claimed.startswith(PLAIN) else "trained" if claimed.startswith(TRAINED) else "altered"


def edit(name):
    """What was packed, without who packed it and how."""
    name = name.removeprefix("hf.co/").split("/")[-1].rsplit(":", 1)[0].lower()
    name = re.sub(r"[-_.](gguf|i1|llamacppfixed)\b", "", name)
    # Some publishers put the maker of the model in front, or its longer name.
    return re.sub(r"^(meta-llama[-_]|meta-|ibm-granite_|huihui-ai_|allenai_)", "", name)


def share(hits, of):
    """The range that a share could be in, given what was counted."""
    def beyond(p, least):
        return sum(comb(of, k) * p**k * (1 - p) ** (of - k) for k in range(least, of + 1))

    def solve(least, goal):
        low, high = 0.0, 1.0
        for _ in range(60):
            half = (low + high) / 2
            low, high = (half, high) if beyond(half, least) < goal else (low, half)
        return low

    return (solve(hits, 0.025) if hits else 0.0), (solve(hits + 1, 0.975) if hits < of else 1.0)


def told(hits, of):
    low, high = share(hits, of)
    return f"{hits} of {of} ({low:.0%} to {high:.0%})"


def published(layers, gone):
    removed = {tuple(one["pair"]): one["removed"] for one in lines(gone)}
    pairs = {tuple(one["pair"]): one for one in lines(layers)}
    groups = defaultdict(list)
    for pair, one in pairs.items():
        groups[kind(one["claimed"]), edit(one["suspect"]), edit(one["against"])].append(
            (len(one["agree"]) >= 3, removed.get(pair, False)))
    for sort in ("altered", "plain", "trained"):
        uploads = [saw for key, held in groups.items() if key[0] == sort for saw in held]
        edits = [held for key, held in groups.items() if key[0] == sort]
        print(f"{sort}: uploads confirmed {told(sum(r for _, r in uploads), len(uploads))}")
        print(f"  each edit once: agree {told(sum(any(a for a, _ in h) for h in edits), len(edits))}, "
              f"confirmed {told(sum(any(r for _, r in h) for h in edits), len(edits))}")
        split = sum(len({r for _, r in held}) > 1 for held in edits)
        print(f"  the same edit, told differently: {split}")
    for key, held in sorted(groups.items()):
        if key[0] == "altered":
            print(f"    {'found ' if any(r for _, r in held) else 'missed'} x{len(held)} {key[1]}")


def bench(path):
    held = defaultdict(list)
    for one in lines([path]):
        held[one["case"], one["expected"]].append(one)
    print(f"\n{'made on purpose':38} expected   first look: one direction   second look: removed")
    for (case, wanted), all_ in held.items():
        first, second = (sum(one[what] for one in all_) for what in ("one_direction", "removed"))
        print(f"{case:38} {wanted:8}   {first} of {len(all_):22}   {second} of {len(all_)}")
    count = Counter()
    for (_, wanted), all_ in held.items():
        for what in ("one_direction", "removed"):
            count[wanted, what] += sum(one[what] for one in all_)
        count[wanted, "of"] += len(all_)
    for wanted in ("found", "missed", "quiet"):
        of = count[wanted, "of"]
        print(f"expected {wanted}: first look {count[wanted, 'one_direction']} of {of}, "
              f"second look {count[wanted, 'removed']} of {of}")


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("layers", nargs="+")
    ask.add_argument("--gone", nargs="+", required=True)
    ask.add_argument("--bench")
    ask = ask.parse_args()
    published(ask.layers, ask.gone)
    if ask.bench:
        bench(ask.bench)


if __name__ == "__main__":
    main()
