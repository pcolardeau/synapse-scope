"""Checks that removing a direction from a model is what the comparison reports.

The comparison is the point of the whole exercise, so it is tested against a case where the
answer is known: a stream is built from a handful of directions, a dictionary is trained on
it, and then one of those directions is taken out of the stream. The feature standing for
the direction that was taken out should stop firing, and the rest should carry on.
"""

import json
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features import dictionary_from, firing_pair  # noqa: E402
from sae import Dictionary, stream_of  # noqa: E402

WIDTH, FEATURES, PARTS, TOKENS = 24, 64, 8, 6000


def write_capture(folder, rows, layer=4):
    """A capture folder of the shape `capture` writes, so the readers can be tested."""
    os.makedirs(folder, exist_ok=True)
    rows.astype(np.float16).tofile(os.path.join(folder, "stream.f16"))
    with open(os.path.join(folder, "about.json"), "w", encoding="utf8") as note:
        json.dump(
            {
                "model": os.path.basename(folder),
                "layer": layer,
                "width": rows.shape[1],
                "tokens": rows.shape[0],
                "weights": "0" * 64,
                "engine": "test",
                "tool": "test",
                "stored": "f16",
                "at": "2026-01-01T00:00:00Z",
            },
            note,
        )


def streams():
    """A stream built from known directions, and the same stream with one taken out."""
    draw = np.random.default_rng(19)
    parts = draw.normal(size=(PARTS, WIDTH)).astype(np.float32)
    parts /= np.linalg.norm(parts, axis=1, keepdims=True)
    # Each token uses a few of the directions, so the stream is sparse in them.
    amounts = (draw.random((TOKENS, PARTS)) < 0.25) * draw.random((TOKENS, PARTS)) * 4
    amounts = amounts.astype(np.float32)
    base = amounts @ parts
    removed = 3
    without = amounts.copy()
    without[:, removed] = 0.0
    return base, without @ parts, removed, parts


def train(rows, k=4, steps=600):
    book = Dictionary(WIDTH, FEATURES, k, seed=2)
    book.out_bias = rows[:512].mean(axis=0)
    draw = np.random.default_rng(5)
    for _ in range(steps):
        at = int(draw.integers(0, rows.shape[0] - 512))
        _, grads, _ = book.loss_and_grads(rows[at : at + 512])
        book.step(grads, rate=5e-3)
    return book


def test_the_direction_that_was_removed_is_the_one_reported():
    base, other, removed, parts = streams()
    book = train(base)

    big = (1e9, 1e9)
    (base_rate, _, base_fires), (other_rate, _, other_fires), _ = firing_pair(
        book, base, other, TOKENS, big
    )

    # Which features stand for the direction that was taken out: the ones whose own
    # direction points along it.
    points_at = book.decoder @ parts[removed]
    its_own = np.argsort(-np.abs(points_at))[:3]

    alive = base_fires >= 10
    assert alive.sum() > 4, f"only {alive.sum()} features learned anything"

    # Every feature standing for the removed direction should fall away sharply.
    for at in its_own:
        if base_fires[at] < 10:
            continue
        assert other_rate[at] < base_rate[at] * 0.5, (
            f"feature {at} stands for the removed direction but went "
            f"{base_rate[at]:.4f} -> {other_rate[at]:.4f}"
        )

    # And the fall should be concentrated there rather than spread over everything.
    fell = [
        at
        for at in np.where(alive)[0]
        if other_rate[at] < base_rate[at] * 0.5
    ]
    assert len(fell) < alive.sum() * 0.6, (
        f"{len(fell)} of {alive.sum()} features fell away: the change is not specific"
    )


def test_an_enormous_token_is_counted_in_neither_model():
    base, other, _, _ = streams()
    book = train(base, steps=60)
    # One token made enormous in the first model only. Left in, it would fire its own few
    # features there and not here, and read as a difference between the two models.
    loud_base, loud_other = base.copy(), other.copy()
    loud_base[7] *= 800

    middling = float(np.median(np.linalg.norm(base, axis=1)))
    ceilings = (middling * 20, middling * 20)
    (_, _, plain_fires), _, none_out = firing_pair(book, base, other, TOKENS, (1e9, 1e9))
    (_, _, with_loud), _, left_out = firing_pair(
        book, loud_base, loud_other, TOKENS, ceilings
    )
    assert none_out == 0, none_out
    # Exactly the one token, and dropped from both sides, not just the one it was loud in.
    assert left_out == 1, left_out
    # What remains is the same tally as before, less that single token's firings.
    assert int(plain_fires.sum()) - int(with_loud.sum()) <= book.k, (
        plain_fires.sum(),
        with_loud.sum(),
    )


def test_a_capture_survives_being_written_and_read():
    folder = tempfile.mkdtemp(prefix="synapse-test-", dir="D:/dev/.toolchain/tmp")
    try:
        rows = np.random.default_rng(1).normal(size=(64, WIDTH)).astype(np.float32)
        write_capture(os.path.join(folder, "one"), rows)
        back, about = stream_of(os.path.join(folder, "one"))
        assert about["width"] == WIDTH and about["tokens"] == 64
        # Half precision, so what comes back is close rather than equal.
        assert np.allclose(np.asarray(back, dtype=np.float32), rows, atol=1e-2)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def test_a_dictionary_survives_being_saved_and_loaded():
    folder = tempfile.mkdtemp(prefix="synapse-test-", dir="D:/dev/.toolchain/tmp")
    try:
        base, _, _, _ = streams()
        book = train(base, steps=20)
        np.savez(
            os.path.join(folder, "dictionary.npz"),
            encoder=book.encoder,
            decoder=book.decoder,
            in_bias=book.in_bias,
            out_bias=book.out_bias,
        )
        with open(os.path.join(folder, "about.json"), "w", encoding="utf8") as note:
            json.dump({"k": book.k, "features": FEATURES}, note)
        back, _ = dictionary_from(folder)
        assert back.k == book.k and back.features == book.features
        _, where, value = book.encode(base[:128])
        _, where2, value2 = back.encode(base[:128])
        assert np.array_equal(where, where2) and np.allclose(value, value2)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    passed = 0
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"  ok  {name}")
            passed += 1
    print(f"{passed} passed")
