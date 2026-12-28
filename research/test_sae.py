"""Checks the dictionary's gradients against the loss it claims to be lowering.

The gradients are written out by hand, and a wrong one does not announce itself: training
still runs and still prints falling numbers, it just learns the wrong thing. So each one is
compared here against the slope measured by nudging the value and watching the loss.
"""

import os
import sys

import numpy as np

# Isolated mode drops the script's own folder from the path, so it is put back by hand.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sae import Dictionary, topk, usual_size, without_outliers  # noqa: E402


def loss_of(book, batch):
    """The loss alone, by the same route the gradients are taken through."""
    centred = batch - book.out_bias
    pre = centred @ book.encoder + book.in_bias
    where, value = topk(pre, book.k)
    rebuilt = np.einsum("bk,bkw->bw", value, book.decoder[where]) + book.out_bias
    gap = rebuilt - batch
    return float(np.mean(np.sum(gap * gap, axis=1)))


def book_and_batch(seed=3):
    draw = np.random.default_rng(seed)
    book = Dictionary(width=6, features=10, k=3, seed=seed)
    # In double precision, so that nudging a value shows a slope rather than rounding.
    for name in ("encoder", "decoder", "in_bias", "out_bias"):
        setattr(book, name, getattr(book, name).astype(np.float64))
    book.in_bias += draw.normal(size=book.in_bias.shape) * 0.1
    book.out_bias += draw.normal(size=book.out_bias.shape) * 0.1
    batch = draw.normal(size=(8, 6))
    return book, batch


def test_every_gradient_matches_the_measured_slope():
    book, batch = book_and_batch()
    _, grads, _ = book.loss_and_grads(batch)
    nudge = 1e-6
    for name in ("encoder", "decoder", "in_bias", "out_bias"):
        value = getattr(book, name)
        flat, got = value.reshape(-1), grads[name].reshape(-1)
        draw = np.random.default_rng(7)
        # A sample of places rather than all of them: the whole encoder is 60 nudges and
        # each costs a full pass.
        for at in draw.choice(flat.size, size=min(12, flat.size), replace=False):
            was = flat[at]
            flat[at] = was + nudge
            up = loss_of(book, batch)
            flat[at] = was - nudge
            down = loss_of(book, batch)
            flat[at] = was
            measured = (up - down) / (2 * nudge)
            room = 1e-4 + 1e-3 * abs(measured)
            assert abs(measured - got[at]) <= room, (
                f"{name}[{at}]: said {got[at]:.6g}, measured {measured:.6g}"
            )


def test_an_enormous_token_is_left_out_and_counted():
    draw = np.random.default_rng(23)
    ordinary = draw.normal(size=(200, 8)).astype(np.float32)
    # One token hundreds of times longer than the rest, as the first of a window is.
    piece = np.vstack([ordinary, ordinary[:1] * 900])
    middling = float(np.median(np.linalg.norm(ordinary, axis=1)))
    kept, dropped = without_outliers(piece, middling * 20)
    assert dropped == 1, dropped
    assert kept.shape[0] == 200

    # Without leaving it out, that one token is almost the whole of the squared size, which
    # is why it would otherwise decide the dictionary on its own.
    whole = float(np.sum(np.linalg.norm(piece, axis=1) ** 2))
    just_it = float(np.linalg.norm(piece[-1]) ** 2)
    assert just_it / whole > 0.99, just_it / whole


def test_the_middling_length_ignores_the_enormous_ones():
    draw = np.random.default_rng(29)
    rows = draw.normal(size=(5000, 8)).astype(np.float32)
    rows[::500] *= 900
    plain = float(np.median(np.linalg.norm(draw.normal(size=(5000, 8)), axis=1)))
    # A median rather than a mean, so a few enormous tokens do not drag it up.
    assert abs(usual_size(rows, rows.shape[0]) - plain) < plain * 0.2


def test_only_k_features_fire():
    book, batch = book_and_batch()
    _, where, value = book.encode(batch)
    assert where.shape == (8, 3)
    # Each token's places are distinct, so k really means k and not fewer.
    for row in where:
        assert len(set(row.tolist())) == 3
    assert (value >= 0).all()


def test_more_room_rebuilds_better_once_trained():
    """A trained code allowed more features should fit no worse than one allowed fewer.

    Only once trained: with untrained directions the amount of each is whatever the encoder
    happens to say, not a fitted amount, so adding more of them piles on noise instead of
    closing the gap.
    """
    draw = np.random.default_rng(11)
    parts = draw.normal(size=(5, 6))
    batch = ((draw.random((256, 5)) ** 3) @ parts).astype(np.float32)
    losses = []
    for k in (1, 2, 4):
        book = Dictionary(width=6, features=10, k=k, seed=5)
        book.out_bias = batch.mean(axis=0)
        for _ in range(400):
            _, grads, _ = book.loss_and_grads(batch)
            book.step(grads, rate=1e-2)
        losses.append(loss_of(book, batch))
    assert losses[0] >= losses[1] >= losses[2], losses


def test_training_lowers_the_loss():
    draw = np.random.default_rng(13)
    # Tokens built from a few directions, which is what a dictionary should be able to find.
    parts = draw.normal(size=(5, 6))
    batch = (draw.random((256, 5)) ** 3) @ parts
    book = Dictionary(width=6, features=10, k=2, seed=1)
    book.out_bias = batch.mean(axis=0).astype(np.float32)
    first = loss_of(book, batch)
    for _ in range(300):
        _, grads, _ = book.loss_and_grads(batch.astype(np.float32))
        book.step(grads, rate=1e-2)
    assert loss_of(book, batch) < first * 0.5, (first, loss_of(book, batch))


if __name__ == "__main__":
    passed = 0
    for name, test in sorted(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"  ok  {name}")
            passed += 1
    print(f"{passed} passed")
