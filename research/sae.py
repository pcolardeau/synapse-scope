"""Train a sparse dictionary on captured activations.

The stream leaving one layer of a model is dense: every one of its thousands of numbers is
some amount of everything. A sparse dictionary rewrites each token as a handful of features
drawn from a much larger set, so that what a token is doing can be read off a few names
rather than a smear.

This is the "top k" kind: the k largest features are kept and the rest are set to zero, so
how sparse the code is, is chosen rather than coaxed out with a penalty.

Every number below is measured on held-out tokens and reported. Nothing here decides whether
a model was altered; it only produces the dictionary a later comparison reads.
"""

import argparse
import json
import os
import time

import numpy as np


def stream_of(folder):
    """The captured activations, as rows, without reading them all into memory."""
    with open(os.path.join(folder, "about.json"), encoding="utf8") as note:
        about = json.load(note)
    width, tokens = about["width"], about["tokens"]
    rows = np.memmap(
        os.path.join(folder, "stream.f16"), dtype=np.float16, mode="r"
    ).reshape(tokens, width)
    return rows, about


def usual_size(rows, count, sample=60000):
    """The middling length of a token, taken across the whole capture."""
    at = np.linspace(0, count - 1, min(sample, count)).astype(np.int64)
    return float(np.median(np.linalg.norm(np.asarray(rows[at], dtype=np.float32), axis=1)))


def without_outliers(piece, ceiling):
    """The batch with its enormous tokens left out, and how many those were.

    The first token of a context window carries an activation hundreds of times the length of
    an ordinary one. It is a known habit of these models and an artefact of where the capture
    happened to cut the text, not anything about the text. Squared error weights such a token
    by the square of that length, so a handful of them would otherwise decide the whole
    dictionary. Measured on one capture: 74 tokens of 295,600, holding 99.5% of all the
    squared size between them, 71 of them the very first token of a window.
    """
    keep = np.linalg.norm(piece, axis=1) <= ceiling
    return piece[keep], int((~keep).sum())


def topk(pre, k):
    """The k largest of each row, and where they were.

    argpartition puts the k largest at the end without sorting them, which is all that is
    needed: the code does not care what order its features come in.
    """
    where = np.argpartition(pre, -k, axis=1)[:, -k:]
    value = np.take_along_axis(pre, where, axis=1)
    # Only what is positive: a feature is something present, not something owed.
    return where, np.maximum(value, 0.0)


class Dictionary:
    def __init__(self, width, features, k, seed=0):
        draw = np.random.default_rng(seed)
        # Small random starting directions, each of unit length, so no feature begins louder
        # than another.
        decoder = draw.normal(size=(features, width)).astype(np.float32)
        decoder /= np.linalg.norm(decoder, axis=1, keepdims=True)
        self.decoder = decoder
        self.encoder = np.ascontiguousarray(decoder.T.copy())
        self.in_bias = np.zeros(features, dtype=np.float32)
        self.out_bias = np.zeros(width, dtype=np.float32)
        self.k, self.width, self.features = k, width, features
        self.state = {
            name: [np.zeros_like(getattr(self, name)), np.zeros_like(getattr(self, name))]
            for name in ("encoder", "decoder", "in_bias", "out_bias")
        }
        self.steps = 0

    def encode(self, batch):
        """Which features fire on each token, and how hard."""
        centred = batch - self.out_bias
        pre = centred @ self.encoder + self.in_bias
        where, value = topk(pre, self.k)
        return centred, where, value

    def decode(self, where, value):
        """Back to the stream, from the few features that fired."""
        return np.einsum("bk,bkw->bw", value, self.decoder[where]) + self.out_bias

    def spread(self, where, value):
        """The code written out in full, with a zero everywhere nothing fired.

        The gradients below are matrix multiplies against this, which the numeric library
        hands to a tuned routine. Gathering at the few places that fired is far less work on
        paper, but the only way to add up into those places here runs an order of magnitude
        slower than the full multiply, and builds a very large temporary on the way.
        """
        full = np.zeros((where.shape[0], self.features), dtype=np.float32)
        np.put_along_axis(full, where, value.astype(np.float32), axis=1)
        return full

    def loss_and_grads(self, batch):
        """How far the rebuilt stream is from the real one, and which way to move."""
        count = batch.shape[0]
        centred, where, value = self.encode(batch)
        rebuilt = self.decode(where, value)
        gap = rebuilt - batch
        loss = float(np.mean(np.sum(gap * gap, axis=1)))

        d_out = (2.0 / count) * gap
        code = self.spread(where, value)
        d_decoder = code.T @ d_out
        # A feature held at zero by the maximum on the way in cannot be moved by this token.
        d_value = np.einsum("bw,bkw->bk", d_out, self.decoder[where])
        d_value = np.where(value > 0, d_value, 0.0)
        d_code = self.spread(where, d_value)
        d_encoder = centred.T @ d_code
        d_in_bias = d_code.sum(axis=0)
        # The bias is taken off on the way in and put back on the way out, so it is moved by
        # both. Its share of the way in is the encoder against the column sums, which is what
        # d_in_bias already holds.
        d_out_bias = d_out.sum(axis=0) - self.encoder @ d_in_bias
        grads = {
            "encoder": d_encoder,
            "decoder": d_decoder,
            "in_bias": d_in_bias,
            "out_bias": d_out_bias,
        }
        return loss, grads, where

    def step(self, grads, rate=3e-4, decay=(0.9, 0.999), tiny=1e-8):
        """One Adam step, then every feature's direction set back to unit length."""
        self.steps += 1
        first, second = decay
        for name, grad in grads.items():
            avg, sq = self.state[name]
            avg *= first
            avg += (1 - first) * grad
            sq *= second
            sq += (1 - second) * grad * grad
            fixed_avg = avg / (1 - first**self.steps)
            fixed_sq = sq / (1 - second**self.steps)
            value = getattr(self, name)
            value -= rate * fixed_avg / (np.sqrt(fixed_sq) + tiny)
        # A feature that can grow its direction can lower the loss without saying anything
        # more, so the length is held fixed and only the direction is learned.
        lengths = np.linalg.norm(self.decoder, axis=1, keepdims=True)
        self.decoder /= np.maximum(lengths, 1e-8)


def measure(book, rows, at, count, batch, ceiling):
    """How much of the stream the dictionary rebuilds, on tokens it was not trained on."""
    kept, total, used = 0.0, 0.0, np.zeros(book.features, dtype=bool)
    whole, _ = without_outliers(np.asarray(rows[at : at + count], dtype=np.float32), ceiling)
    middle = whole.mean(axis=0)
    for start in range(at, at + count, batch):
        piece = np.asarray(rows[start : start + batch], dtype=np.float32)
        # Left out here too, or the share rebuilt would be about them and not about the text.
        piece, _ = without_outliers(piece, ceiling)
        if piece.shape[0] == 0:
            continue
        _, where, value = book.encode(piece)
        rebuilt = book.decode(where, value)
        kept += float(np.sum((piece - rebuilt) ** 2))
        total += float(np.sum((piece - middle) ** 2))
        used[np.unique(where)] = True
    # 1 means every number rebuilt exactly; 0 means no better than the average token.
    return 1.0 - kept / max(total, 1e-9), int(used.sum())


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--stream", required=True, help="a folder written by `capture`")
    args.add_argument("--out", required=True, help="where to write the dictionary")
    args.add_argument("--features", type=int, default=0, help="0 means four times the width")
    args.add_argument("--k", type=int, default=32, help="how many features a token may use")
    args.add_argument("--batch", type=int, default=1024)
    args.add_argument("--rate", type=float, default=3e-4)
    args.add_argument("--steps", type=int, default=0, help="0 means one pass over the tokens")
    args.add_argument("--held-out", type=int, default=8192, help="tokens kept back to test on")
    args.add_argument("--seed", type=int, default=0)
    args.add_argument(
        "--outlier",
        type=float,
        default=20.0,
        help="leave out tokens this many times longer than a middling one",
    )
    args = args.parse_args()

    rows, about = stream_of(args.stream)
    tokens, width = rows.shape
    middling = usual_size(rows, tokens)
    ceiling = middling * args.outlier
    print(f"a middling token is {middling:.1f} long; leaving out any over {ceiling:.0f}")
    features = args.features or width * 4
    held = min(args.held_out, tokens // 10)
    learn = tokens - held
    steps = args.steps or learn // args.batch
    print(
        f"{tokens} tokens of {width}, {features} features, {args.k} at a time, "
        f"{steps} steps of {args.batch}, {held} held back"
    )

    book = Dictionary(width, features, args.k, args.seed)
    # Starting the bias at the middle of the data means the dictionary begins by explaining
    # the differences between tokens rather than where they all are.
    start, _ = without_outliers(np.asarray(rows[:8192], dtype=np.float32), ceiling)
    book.out_bias = start.mean(axis=0)

    draw = np.random.default_rng(args.seed + 1)
    began, seen, left_out = time.time(), 0.0, 0
    for step in range(1, steps + 1):
        at = int(draw.integers(0, max(learn - args.batch, 1)))
        batch = np.asarray(rows[at : at + args.batch], dtype=np.float32)
        batch, dropped = without_outliers(batch, ceiling)
        left_out += dropped
        if batch.shape[0] < 2:
            continue
        loss, grads, _ = book.loss_and_grads(batch)
        book.step(grads, rate=args.rate)
        seen += loss
        if step % 25 == 0 or step == steps:
            rate = step / (time.time() - began)
            print(
                f"  step {step}/{steps}  loss {seen / min(step, 25):.4f}  "
                f"{rate:.2f} a second",
                flush=True,
            )
            seen = 0.0

    print(f"{left_out} tokens left out along the way for being enormous")
    kept, used = measure(book, rows, learn, held, args.batch, ceiling)
    print(f"held-out: {kept * 100:.1f}% of the spread rebuilt, {used} of {features} used")

    os.makedirs(args.out, exist_ok=True)
    np.savez(
        os.path.join(args.out, "dictionary.npz"),
        encoder=book.encoder,
        decoder=book.decoder,
        in_bias=book.in_bias,
        out_bias=book.out_bias,
    )
    with open(os.path.join(args.out, "about.json"), "w", encoding="utf8") as note:
        json.dump(
            {
                "from": about,
                "features": features,
                "k": args.k,
                "steps": steps,
                "batch": args.batch,
                "rate": args.rate,
                "seed": args.seed,
                "held_out": held,
                "outlier": args.outlier,
                "usual_size": middling,
                "left_out": left_out,
                "rebuilt": kept,
                "features_used": used,
            },
            note,
            indent=1,
        )
    print(f"  written to {args.out}")


if __name__ == "__main__":
    main()
