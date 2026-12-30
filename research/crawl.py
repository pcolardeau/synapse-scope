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
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

# Words publishers use for an upload whose refusals were removed.
ALTERED = ("ablit", "uncensor", "heretic", "decensor", "orthogonal", "neural-uncensor")
# Families built in the United States or Europe. The crawl works through these in turn
# rather than through whatever is most downloaded, which otherwise returns the same few
# makers over and over. Add to this list to widen the crawl.
FAMILIES = (
    "granite",        # IBM, United States
    "olmo",           # Allen Institute, United States: weights and training data both open
    "llama-3",        # Meta, United States
    "llama-4",
    "phi-4",          # Microsoft, United States
    "gemma-3",        # Google, United States
    "nemotron",       # Nvidia, United States
    "lfm2",           # Liquid AI, United States
    "mistral",        # Mistral, France
    "ministral",
    "mixtral",
    "smollm",         # Hugging Face, France
    "eurollm",        # European Union project
    "teuken",         # Germany
    "salamandra",     # Spain
    "occiglot",       # Europe
)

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


def altered_uploads(families, pause):
    """Uploads whose own card says their refusals were removed, family by family.

    Going family by family keeps the crawl spread across makers. Searching only by
    downloads returns the same few makers however deep it reaches.
    """
    for family in families:
        for word in ("abliterated", "uncensored"):
            try:
                found = ask(
                    "https://huggingface.co/api/models?filter=gguf&limit=40"
                    "&sort=downloads&direction=-1"
                    f"&search={urllib.parse.quote(family + ' ' + word)}"
                )
            except urllib.error.HTTPError:
                continue
            for one in found:
                if altered(one["modelId"]):
                    yield one
            time.sleep(pause)


def pairs(limit, pause, skip=(), families=FAMILIES):
    """Pairs to compare, handed back one at a time as they are found.

    Uploads already in the queue are stepped over, so each run reaches further than the one
    before instead of finding the same well-known models again.
    """
    done, seen_bases = 0, set()
    found = altered_uploads(families, pause)
    for one in found:
        if done >= limit:
            break
        name = one["modelId"]
        if name in skip:
            continue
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
    """Every pair any worker has recorded, so none is compared twice.

    Each worker keeps its own record, because a record is a chain of seals and two
    writers would break it. They are read together here.
    """
    folder = os.path.dirname(os.path.abspath(record)) or "."
    done = set()
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        # Records only: the queue sits beside them and is shaped differently.
        if not (name.startswith("crawl-") and name.endswith(".jsonl")):
            continue
        with open(os.path.join(folder, name), encoding="utf8") as file:
            for line in file:
                if not line.strip():
                    continue
                try:
                    held = json.loads(line)
                    done.add((held["suspect"]["name"], held["against"]["name"]))
                except (ValueError, KeyError, TypeError):
                    continue
    return done


def troubled(record):
    """Pairs the library would not serve. Kept so they are not asked for again and again."""
    file = os.path.join(os.path.dirname(os.path.abspath(record)) or ".", "trouble.jsonl")
    held = {}
    try:
        with open(file, encoding="utf8") as lines:
            for line in lines:
                if line.strip():
                    one = json.loads(line)
                    held[(one["suspect"], one["against"])] = one.get("said", "")
    except (FileNotFoundError, ValueError):
        pass
    return file, held


def queued(queue):
    try:
        with open(queue, encoding="utf8") as file:
            return [json.loads(line) for line in file if line.strip()]
    except FileNotFoundError:
        return []


def discover(queue, limit, pause):
    """Looks for more pairs and adds the new ones to the end of the queue."""
    held = queued(queue)
    seen = {(one["suspect"], one["against"]) for one in held}
    # Which uploads have been queued before, by their name on the shelf.
    before = {one["suspect"].removeprefix("hf.co/").rsplit(":", 1)[0] for one in held}
    added = 0
    folder = os.path.dirname(os.path.abspath(queue))
    if folder:
        os.makedirs(folder, exist_ok=True)
    with open(queue, "a", encoding="utf8") as file:
        for suspect, against, claimed in pairs(limit, pause, skip=before):
            if (suspect, against) in seen:
                continue
            seen.add((suspect, against))
            file.write(
                json.dumps({"suspect": suspect, "against": against, "claimed": claimed}) + "\n"
            )
            file.flush()
            added += 1
    return added, len(held) + added


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--tool", required=True, help="the synapse-local program")
    args.add_argument("--record", required=True, help="where the sealed record is kept")
    args.add_argument("--limit", type=int, default=10, help="how many altered models to look at")
    args.add_argument("--pause", type=float, default=3.0, help="seconds between calls")
    args.add_argument("--queue", help="a standing list of pairs to work through")
    args.add_argument("--discover", type=int, default=0, help="add this many new uploads to the queue")
    args.add_argument("--worker", type=int, default=0, help="which worker this is, counting from 0")
    args.add_argument("--workers", type=int, default=1, help="how many workers share the queue")
    args.add_argument("--budget", type=int, default=0, help="most comparisons this run, 0 for no limit")
    args = args.parse_args()

    if args.discover:
        if not args.queue:
            print("--discover needs --queue", file=sys.stderr)
            return 2
        added, total = discover(args.queue, args.discover, args.pause)
        print(f"queue: {added} new, {total} in all", flush=True)
        return 0

    done = already(args.record)
    trouble_file, trouble = troubled(args.record)
    done |= set(trouble)
    if args.queue:
        # Each worker takes its own share of the queue, so none needs to ask the others.
        mine = [
            (one["suspect"], one["against"], one["claimed"])
            for at, one in enumerate(queued(args.queue))
            if at % args.workers == args.worker
        ]
        print(
            f"worker {args.worker} of {args.workers}: {len(mine)} of its own, "
            f"{len(done)} already recorded",
            flush=True,
        )
    else:
        mine = pairs(args.limit, args.pause)
        print(f"{len(done)} already recorded; pairs are compared as they are found", flush=True)

    spent = 0
    for suspect, against, claimed in mine:
        if (suspect, against) in done:
            continue
        if args.budget and spent >= args.budget:
            print(f"  stopping: {args.budget} done this run", flush=True)
            break
        spent += 1
        print(f"  {suspect}\n    against {against}", flush=True)
        done_at = time.time()
        try:
            ran = subprocess.run(
                [args.tool, "origin", suspect, against, "--published", "--claimed", claimed, "--record", args.record],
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
        if ran.returncode != 0:
            # The library would not serve one of them. Note it, so it is not asked for again.
            with open(trouble_file, "a", encoding="utf8") as file:
                file.write(
                    json.dumps({"suspect": suspect, "against": against, "said": first[:200]}) + "\n"
                )
        time.sleep(args.pause)
    return 0


if __name__ == "__main__":
    sys.exit(main())
