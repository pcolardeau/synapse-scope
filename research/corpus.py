"""Fetches a fixed slice of a published corpus, so a capture can be made again exactly.

The slice is named by dataset, configuration, split and row range, which is all anyone
needs to fetch the same text. Nothing of the user's own is involved.

  python corpus.py --out PATH [--rows N] [--offset N]

Writes the text, and beside it a small note saying exactly which rows it came from.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-103-raw-v1"
SPLIT = "train"
# The rows service hands back at most a hundred rows at a time.
BATCH = 100
AGENT = "synapse-scope-research"


def fetch(offset, length):
    where = urllib.parse.urlencode(
        {
            "dataset": DATASET,
            "config": CONFIG,
            "split": SPLIT,
            "offset": offset,
            "length": length,
        }
    )
    request = urllib.request.Request(
        f"https://datasets-server.huggingface.co/rows?{where}",
        headers={"User-Agent": AGENT},
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)["rows"]


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", required=True, help="where to write the text")
    args.add_argument("--rows", type=int, default=20000, help="how many rows to take")
    args.add_argument("--offset", type=int, default=0, help="the first row to take")
    args.add_argument("--pause", type=float, default=1.5, help="seconds between calls")
    args = args.parse_args()

    folder = os.path.dirname(os.path.abspath(args.out))
    if folder:
        os.makedirs(folder, exist_ok=True)

    held, at, letters = [], args.offset, 0
    last = args.offset + args.rows
    while at < last:
        want = min(BATCH, last - at)
        for attempt in range(4):
            try:
                rows = fetch(at, want)
                break
            except urllib.error.HTTPError as trouble:
                if trouble.code != 429 or attempt == 3:
                    print(f"gave up at row {at}: {trouble}", file=sys.stderr)
                    rows = []
                    break
                # Asked to slow down. Wait longer each time before trying again.
                waiting = 15 * (attempt + 1)
                print(f"  asked to wait at row {at}; pausing {waiting}s", flush=True)
                time.sleep(waiting)
            except (urllib.error.URLError, TimeoutError) as trouble:
                if attempt == 3:
                    print(f"gave up at row {at}: {trouble}", file=sys.stderr)
                    rows = []
                    break
                time.sleep(2 * (attempt + 1))
        if not rows:
            break
        for row in rows:
            text = row["row"]["text"]
            # Blank rows and the headings between articles carry nothing to learn from.
            if text.strip() and not text.strip().startswith("="):
                held.append(text.strip())
                letters += len(text)
        at += len(rows)
        if at % 2000 < BATCH:
            print(f"  {at - args.offset} rows, {letters / 1e6:.2f}M letters", flush=True)
        time.sleep(args.pause)

    with open(args.out, "w", encoding="utf8") as file:
        file.write("\n".join(held))
    note = {
        "dataset": DATASET,
        "config": CONFIG,
        "split": SPLIT,
        "first_row": args.offset,
        "rows_asked": args.rows,
        "rows_read": at - args.offset,
        "paragraphs_kept": len(held),
        "letters": letters,
    }
    with open(args.out + ".about.json", "w", encoding="utf8") as file:
        json.dump(note, file, indent=1)
    print(f"{len(held)} paragraphs, {letters / 1e6:.2f}M letters -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
