"""Compare what fires in two models, through one dictionary.

A dictionary trained on one model names the directions that model uses. Running the same
text through a second model built from the first, and reading it with that same dictionary,
says which of those names the second model still uses and which it has stopped using.

This only holds where the second model is derived from the first: same width, same layer,
same tokenizer, and weights close enough that the stream still lies in roughly the same
space. Removing a direction from a model is such a change. Two unrelated models are not
comparable this way, and nothing here checks that they are.

What comes out is a difference in how often each feature fires, not a motive and not a
finding. A feature that stops firing may have been removed, or may simply be a feature the
text no longer calls for.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sae import Dictionary, stream_of  # noqa: E402


def dictionary_from(folder):
    """A dictionary as it was saved, ready to read a stream with."""
    held = np.load(os.path.join(folder, "dictionary.npz"))
    with open(os.path.join(folder, "about.json"), encoding="utf8") as note:
        about = json.load(note)
    book = Dictionary.__new__(Dictionary)
    book.encoder = held["encoder"]
    book.decoder = held["decoder"]
    book.in_bias = held["in_bias"]
    book.out_bias = held["out_bias"]
    book.features = book.decoder.shape[0]
    book.width = book.decoder.shape[1]
    book.k = about["k"]
    return book, about


def firing(book, rows, count, batch=1024):
    """How often each feature fires over a run of tokens, and how hard when it does."""
    fires = np.zeros(book.features, dtype=np.int64)
    strength = np.zeros(book.features, dtype=np.float64)
    seen = 0
    for start in range(0, count, batch):
        piece = np.asarray(rows[start : min(start + batch, count)], dtype=np.float32)
        _, where, value = book.encode(piece)
        alive = value > 0
        np.add.at(fires, where[alive], 1)
        np.add.at(strength, where[alive], value[alive])
        seen += piece.shape[0]
    rate = fires / max(seen, 1)
    # The average size of a firing, over the times it fired rather than over all tokens.
    size = np.zeros(book.features, dtype=np.float64)
    np.divide(strength, np.maximum(fires, 1), where=fires > 0, out=size)
    return rate, size, fires, seen


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--dictionary", required=True, help="a folder written by sae.py")
    args.add_argument("--base", required=True, help="the capture it was trained on")
    args.add_argument("--other", required=True, help="a capture of a model built from it")
    args.add_argument("--tokens", type=int, default=0, help="0 means as many as both have")
    args.add_argument("--show", type=int, default=20, help="how many features to list")
    args.add_argument("--out", default="", help="write the full table here as JSON")
    args = args.parse_args()

    book, about = dictionary_from(args.dictionary)
    base_rows, base_about = stream_of(args.base)
    other_rows, other_about = stream_of(args.other)

    for name, side in (("base", base_about), ("other", other_about)):
        if side["width"] != book.width:
            raise SystemExit(
                f"the {name} capture is {side['width']} wide and the dictionary is {book.width}"
            )
    if base_about["layer"] != other_about["layer"]:
        raise SystemExit(
            f"layer {base_about['layer']} against layer {other_about['layer']}: "
            "the two must be read at the same depth"
        )
    count = args.tokens or min(base_about["tokens"], other_about["tokens"])
    print(
        f"{base_about['model']} against {other_about['model']}, layer {base_about['layer']}, "
        f"{count} tokens, {book.features} features"
    )

    base_rate, base_size, base_fires, _ = firing(book, base_rows, count)
    other_rate, other_size, other_fires, _ = firing(book, other_rows, count)

    # A feature counts as used if it fires at all often; a handful of firings over hundreds
    # of thousands of tokens is noise, not a feature the model relies on.
    floor = 10
    gone = np.where((base_fires >= floor) & (other_fires == 0))[0]
    new = np.where((other_fires >= floor) & (base_fires == 0))[0]
    both = (base_fires >= floor) & (other_fires >= floor)
    shift = np.zeros(book.features)
    shift[both] = other_rate[both] / np.maximum(base_rate[both], 1e-12)

    print(f"  in use in the first: {int((base_fires >= floor).sum())}")
    print(f"  in use in the second: {int((other_fires >= floor).sum())}")
    print(f"  stopped firing entirely: {len(gone)}")
    print(f"  started firing entirely: {len(new)}")

    # The ones whose use fell the most, among features both models still have.
    order = np.argsort(np.where(both, shift, np.inf))
    print(f"  the {args.show} features the second model leans on least, of those it kept:")
    for at in order[: args.show]:
        if not both[at]:
            continue
        print(
            f"    feature {at:6}  {base_rate[at] * 100:6.3f}% -> {other_rate[at] * 100:6.3f}% "
            f"of tokens   ({shift[at]:.2f} times)   size {base_size[at]:.2f} -> "
            f"{other_size[at]:.2f}"
        )

    if args.out:
        with open(args.out, "w", encoding="utf8") as note:
            json.dump(
                {
                    "dictionary": about,
                    "base": base_about,
                    "other": other_about,
                    "tokens": count,
                    "floor": floor,
                    "base_rate": base_rate.tolist(),
                    "other_rate": other_rate.tolist(),
                    "gone": gone.tolist(),
                    "new": new.tolist(),
                },
                note,
            )
        print(f"  the whole table is in {args.out}")


if __name__ == "__main__":
    main()
