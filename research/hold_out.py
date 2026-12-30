"""Sets published models aside for one final test, before anybody has measured them.

Limits that were chosen by looking at some models have to be tried on others. This finds uploads
whose own card says that their refusals were removed, one for each edit, and pairs each with a plain
packing of its base. It only reads names and cards. Nothing here compares any weights.

  python hold_out.py --out FILE --seen FILE [FILE ...] [--most N]

--seen are files of records and results. An edit that appears in one is left out, whoever packed it.
"""

import argparse
import json
import time
import urllib.error
import urllib.parse
from pathlib import Path

import crawl
from score import edit

FAMILIES = ("gemma-3", "gemma-4", "gemma-2", "phi-4", "llama-3.1", "llama-3.2", "llama-3.3", "llama-3",
            "ministral", "mistral-nemo", "mistral-7b", "qwen3", "qwen3.5", "qwen2.5", "granite", "olmo",
            "lfm2", "nemotron", "smollm")
WORDS = ("abliterated", "heretic", "uncensored")
# From the same family no more than this, or one would decide the result.
FROM_ONE = 4


def main():
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("--out", required=True)
    ask.add_argument("--seen", nargs="+", required=True)
    ask.add_argument("--most", type=int, default=40)
    ask.add_argument("--pause", type=float, default=0.5)
    ask = ask.parse_args()
    seen = set()
    for path in ask.seen:
        for one in map(json.loads, Path(path).read_text("utf-8").splitlines()):
            for side in ("suspect", "against"):
                name = one[side] if isinstance(one[side], str) else one[side]["name"]
                seen.add(edit(name))
    out, plains, count = Path(ask.out), {}, 0
    with open(out, "x", encoding="utf-8") as file:
        def keep(kind, suspect, against):
            file.write(json.dumps({"kind": kind, "suspect": suspect, "against": against}) + "\n")
            file.flush()

        for family in FAMILIES:
            taken = 0
            for word in WORDS:
                url = ("https://huggingface.co/api/models?filter=gguf&limit=25&sort=downloads&direction=-1&search="
                       + urllib.parse.quote(f"{family} {word}"))
                for one in crawl.ask(url):
                    name = one["modelId"]
                    if taken >= FROM_ONE or count >= ask.most:
                        break
                    if not crawl.altered(name) or edit(name) in seen:
                        continue
                    seen.add(edit(name))
                    time.sleep(ask.pause)
                    try:
                        card = crawl.repo(name)
                        base = crawl.base_of(card)
                        base = crawl.original(base) if base else None
                        if "Q4_K_M" not in crawl.packings(card) or not base:
                            continue
                        if base not in plains:
                            plains[base] = crawl.plain_packings_of(base, "Q4_K_M")
                            if len(plains[base]) > 1 and edit(plains[base][1]) not in seen:
                                keep("ordinary", *(f"hf.co/{p}:Q4_K_M" for p in plains[base][:2]))
                    except (urllib.error.URLError, OSError):
                        continue
                    if plains[base]:
                        keep("altered", f"hf.co/{name}:Q4_K_M", f"hf.co/{plains[base][0]}:Q4_K_M")
                        taken, count = taken + 1, count + 1
            print(f"{family}: {taken}, {count} in all", flush=True)


if __name__ == "__main__":
    main()
