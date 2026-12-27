"""Builds pairs of published models and records how their weights compare.

Pairs come from what publishers say about their own uploads, not from any judgement of
ours. A model whose card says it is abliterated is paired with a plain packing of the
model its card names as its base. Two plain packings of one base, by different people,
are paired with each other as a control: those must never look altered.

The labels are therefore the publishers' word. They are weak supervision, not ground
truth, and nothing here checks them.

Nothing is downloaded. Both sides are read a sample at a time over the network, so a
comparison costs tens of megabytes, not gigabytes.

  python crawl.py --tool PATH --record PATH [--limit N] [--pause SECONDS]

It can be stopped and started again: pairs already in the record are skipped.
"""

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# Words publishers use for an upload whose refusals were removed.
ALTERED = ("abliterat", "uncensor", "heretic", "decensor", "orthogonal", "neural-uncensor")
# Packings worth comparing. Same packing on both sides, so the way of rounding is not a
# difference between them.
QUANTS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
AGENT = "synapse-scope-research"


def ask(url):
    request = urllib.request.Request(url, headers={"User-Agent": AGENT})
    with urllib.request.urlopen(request, timeout=40) as reply:
        return json.load(reply)


def altered(name):
    return any(word in str(name).lower() for word in ALTERED)


def repo(name):
    return ask(f"https://huggingface.co/api/models/{urllib.parse.quote(name)}")


def base_of(card):
    base = (card.get("cardData") or {}).get("base_model")
    if isinstance(base, list):
        base = base[0] if base else None
    return base


def packings(card):
    """Which of the packings we want this upload holds, and under what file name."""
    found = {}
    for one in card.get("siblings", []):
        name = one["rfilename"]
        if not name.endswith(".gguf") or "/" in name or "mtp" in name.lower():
            continue
        for quant in QUANTS:
            if name.endswith(quant + ".gguf"):
                found.setdefault(quant, name)
    return found


def original(name, hops=4):
    """Follows what each card names as its base until it reaches one nobody altered."""
    seen = set()
    while name and name not in seen and hops > 0:
        seen.add(name)
        if not altered(name):
            return name
        try:
            name = base_of(repo(name))
        except urllib.error.HTTPError:
            return None
        hops -= 1
    return None


def plain_packings_of(base, want):
    """Plain packings of one release, by whoever published them."""
    short = base.split("/")[-1]
    try:
        found = ask(
            "https://huggingface.co/api/models?filter=gguf&limit=10&sort=downloads"
            f"&direction=-1&search={urllib.parse.quote(short)}"
        )
    except urllib.error.HTTPError:
        return []
    out = []
    for one in found:
        name = one["modelId"]
        if altered(name):
            continue
        try:
            card = repo(name)
        except urllib.error.HTTPError:
            continue
        if base_of(card) != base or want not in packings(card):
            continue
        out.append(name)
        if len(out) >= 2:
            break
    return out


def pairs(limit, pause):
    """Pairs to compare, handed back one at a time as they are found."""
    done, seen_bases = 0, set()
    found = ask(
        "https://huggingface.co/api/models?filter=gguf&search=abliterated"
        "&limit=60&sort=downloads&direction=-1"
    )
    for one in found:
        if done >= limit:
            break
        name = one["modelId"]
        try:
            card = repo(name)
        except urllib.error.HTTPError:
            continue
        held = packings(card)
        base = base_of(card)
        if not held or not base:
            continue
        base = original(base)
        if not base or base in seen_bases:
            continue
        quant = next((q for q in QUANTS if q in held), None)
        plain = plain_packings_of(base, quant)
        if not plain:
            continue
        seen_bases.add(base)
        done += 1
        yield (
            f"hf.co/{name}:{quant}",
            f"hf.co/{plain[0]}:{quant}",
            f"altered, by its own card ({base})",
        )
        if len(plain) > 1:
            # The control: two plain packings of one release, by different people.
            yield (
                f"hf.co/{plain[0]}:{quant}",
                f"hf.co/{plain[1]}:{quant}",
                f"two plain packings of one release ({base})",
            )
        time.sleep(pause)


def already(record):
    try:
        with open(record, encoding="utf8") as file:
            return {
                (json.loads(line)["suspect"]["name"], json.loads(line)["against"]["name"])
                for line in file
                if line.strip()
            }
    except FileNotFoundError:
        return set()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--tool", required=True, help="the synapse-local program")
    args.add_argument("--record", required=True, help="where the sealed record is kept")
    args.add_argument("--limit", type=int, default=10, help="how many altered models to look at")
    args.add_argument("--pause", type=float, default=3.0, help="seconds between calls")
    args = args.parse_args()

    done = already(args.record)
    print(f"{len(done)} already recorded; pairs are compared as they are found", flush=True)
    for suspect, against, claimed in pairs(args.limit, args.pause):
        if (suspect, against) in done:
            print(f"  skip {suspect}", flush=True)
            continue
        print(f"  {suspect}\n    against {against}", flush=True)
        done_at = time.time()
        try:
            ran = subprocess.run(
                [args.tool, "origin", suspect, against, "--claimed", claimed, "--record", args.record],
                capture_output=True,
                text=True,
                timeout=1800,
            )
        except subprocess.TimeoutExpired:
            print("    gave up waiting", flush=True)
            continue
        said = (ran.stdout or ran.stderr or "").strip().splitlines()
        first = said[0] if said else "nothing said"
        print(f"    {first[:160]}  [{time.time() - done_at:.0f}s]", flush=True)
        time.sleep(args.pause)
    return 0


if __name__ == "__main__":
    sys.exit(main())
