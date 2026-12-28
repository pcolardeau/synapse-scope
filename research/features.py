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

from sae import Dictionary, measure, stream_of, usual_size  # noqa: E402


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


class Tally:
    """How often each feature fired over a run of tokens, and how hard when it did."""

    def __init__(self, features):
        self.fires = np.zeros(features, dtype=np.int64)
        self.strength = np.zeros(features, dtype=np.float64)
        self.seen = 0

    def add(self, book, piece):
        _, where, value = book.encode(piece)
        alive = value > 0
        np.add.at(self.fires, where[alive], 1)
        np.add.at(self.strength, where[alive], value[alive])
        self.seen += piece.shape[0]

    def rates(self):
        rate = self.fires / max(self.seen, 1)
        # The average size of a firing, over the times it fired and not over all tokens.
        size = np.zeros(self.fires.shape, dtype=np.float64)
        np.divide(self.strength, np.maximum(self.fires, 1), where=self.fires > 0, out=size)
        return rate, size, self.fires


def firing_pair(book, base_rows, other_rows, count, ceilings, batch=1024):
    """Both models over the same tokens, read in step.

    The two are walked together, and a token is left out of both whenever it is enormous in
    either. The first token of a context window is hundreds of times the length of an
    ordinary one in both models, and squared size aside, such a token fires its own small
    set of features every time; counting it in one model and not the other would show up as
    a difference between the models when it is nothing of the sort. Leaving it out of both
    keeps the two counts over the very same tokens, which is the only way the rates compare.
    """
    base_tally, other_tally = Tally(book.features), Tally(book.features)
    left_out = 0
    for start in range(0, count, batch):
        stop = min(start + batch, count)
        base = np.asarray(base_rows[start:stop], dtype=np.float32)
        other = np.asarray(other_rows[start:stop], dtype=np.float32)
        keep = (np.linalg.norm(base, axis=1) <= ceilings[0]) & (
            np.linalg.norm(other, axis=1) <= ceilings[1]
        )
        left_out += int((~keep).sum())
        if not keep.any():
            continue
        base_tally.add(book, base[keep])
        other_tally.add(book, other[keep])
    return base_tally.rates(), other_tally.rates(), left_out


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--dictionary", required=True, help="a folder written by sae.py")
    args.add_argument("--base", required=True, help="the capture it was trained on")
    args.add_argument("--other", required=True, help="a capture of a model built from it")
    args.add_argument("--tokens", type=int, default=0, help="0 means as many as both have")
    args.add_argument("--show", type=int, default=20, help="how many features to list")
    args.add_argument("--out", default="", help="write the full table here as JSON")
    args.add_argument(
        "--outlier",
        type=float,
        default=20.0,
        help="leave out tokens this many times longer than a middling one",
    )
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

    ceilings = (
        usual_size(base_rows, count) * args.outlier,
        usual_size(other_rows, count) * args.outlier,
    )
    (base_rate, base_size, base_fires), (other_rate, other_size, other_fires), left_out = (
        firing_pair(book, base_rows, other_rows, count, ceilings)
    )
    print(
        f"  left out {left_out} enormous tokens, counted in neither "
        f"(over {ceilings[0]:.0f} and {ceilings[1]:.0f})"
    )

    # A feature counts as used if it fires at all often; a handful of firings over hundreds
    # of thousands of tokens is noise, not a feature the model relies on.
    floor = 10
    gone = np.where((base_fires >= floor) & (other_fires == 0))[0]
    new = np.where((other_fires >= floor) & (base_fires == 0))[0]
    both = (base_fires >= floor) & (other_fires >= floor)
    shift = np.zeros(book.features)
    shift[both] = other_rate[both] / np.maximum(base_rate[both], 1e-12)

    # How much of each stream this dictionary accounts for at all. It was trained on one
    # model, and if it fits the other far worse then a difference between the two features
    # may be the dictionary's poor fit to the second rather than anything the model did.
    held = min(8192, count // 4)
    base_fit, base_used = measure(book, base_rows, count - held, held, 1024, ceilings[0])
    other_fit, other_used = measure(book, other_rows, count - held, held, 1024, ceilings[1])
    print(f"  of the first it rebuilds  {base_fit * 100:.1f}% of the spread, {base_used} features")
    print(f"  of the second it rebuilds {other_fit * 100:.1f}% of the spread, {other_used} features")
    if abs(base_fit - other_fit) > 0.05:
        print("  THESE DIFFER BY MORE THAN FIVE POINTS: the dictionary suits one better than")
        print("  the other, so read any difference below as partly its own misfit")

    print(f"  in use in the first: {int((base_fires >= floor).sum())}")
    print(f"  in use in the second: {int((other_fires >= floor).sum())}")
    print(f"  stopped firing entirely: {len(gone)}")
    print(f"  started firing entirely: {len(new)}")

    # Keeping the k largest means every token fires exactly k features, so the rates sum to k
    # in both models whatever either does. A feature firing less is therefore not a loss but a
    # move: the same firing has gone somewhere else. Both sides are reported, because showing
    # only what fell is showing one side of a ledger that must balance.
    moved = float(np.sum(np.abs(other_rate - base_rate)) / 2.0 / base_rate.sum())
    print(f"  both sets of rates sum to {base_rate.sum():.3f} and {other_rate.sum():.3f}")
    print(f"  share of all firing that moved from one feature to another: {moved * 100:.2f}%")
    middle = float(np.median(shift[both]))
    low, high = np.percentile(shift[both], [1, 99])
    print(f"  of the {int(both.sum())} features both kept, the middling one fires {middle:.3f}")
    print(f"  times as often; a hundredth are under {low:.3f} and a hundredth over {high:.3f}")

    def show(order, what):
        print(f"  the {args.show} features the second model {what}, of those it kept:")
        for at in order[: args.show]:
            if not both[at]:
                continue
            print(
                f"    feature {at:6}  {base_rate[at] * 100:6.3f}% -> "
                f"{other_rate[at] * 100:6.3f}% of tokens   ({shift[at]:.2f} times)   "
                f"size {base_size[at]:.2f} -> {other_size[at]:.2f}"
            )

    show(np.argsort(np.where(both, shift, np.inf)), "leans on least")
    show(np.argsort(np.where(both, -shift, np.inf)), "leans on most")

    if args.out:
        with open(args.out, "w", encoding="utf8") as note:
            json.dump(
                {
                    "dictionary": about,
                    "base": base_about,
                    "other": other_about,
                    "tokens": count,
                    "floor": floor,
                    "left_out": left_out,
                    "outlier": args.outlier,
                    "base_rate": base_rate.tolist(),
                    "other_rate": other_rate.tolist(),
                    "moved": moved,
                    "base_rebuilt": base_fit,
                    "other_rebuilt": other_fit,
                    "gone": gone.tolist(),
                    "new": new.tolist(),
                },
                note,
            )
        print(f"  the whole table is in {args.out}")


if __name__ == "__main__":
    main()
