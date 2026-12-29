"""Says exactly what differs between a release and an altered copy of it, block by block.

The crawl reads a sample of rounded weights. This reads every number of two sets of
safetensors in full precision, so nothing has to be told apart from rounding.

  python anatomy.py --base DIR --altered DIR

For each block that differs it prints how far, whether the change is one direction in the
stream that all layers share, and how well the directions of the layers agree. The
direction itself is neither printed nor saved, because it could be used to remove a
model's refusals.
"""

import argparse
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "4")

import numpy as np  # noqa: E402

# Blocks that write into the shared stream. Their rows are the stream's numbers.
WRITES = ("self_attn.o_proj.weight", "mlp.down_proj.weight")


def blocks(folder):
    """Every block in a folder of safetensors: its kind, shape and raw 16-bit numbers."""
    found = {}
    for path in sorted(Path(folder).glob("*.safetensors")):
        with open(path, "rb") as file:
            size = int.from_bytes(file.read(8), "little")
            head = json.loads(file.read(size))
        for name, about in head.items():
            if name == "__metadata__":
                continue
            start, end = about["data_offsets"]
            if about["dtype"] not in ("BF16", "F16"):
                raise SystemExit(f"{name} is {about['dtype']}, which this does not read")
            raw = np.memmap(path, np.uint16, "r", 8 + size + start, (end - start) // 2)
            found[name] = (about["dtype"], tuple(about["shape"]), raw)
    return found


def numbers(block):
    kind, shape, raw = block
    if kind == "BF16":
        return (raw.astype(np.uint32) << 16).view(np.float32).reshape(shape)
    return raw.view(np.float16).astype(np.float32).reshape(shape)


def anatomy(old, new):
    """The change as one direction, allowing for the whole block having been rescaled.

    Taking a direction out and then restoring the block's size gives
    new = scale * (old - amount * r r'old). So the scale is fitted away from r first.
    """
    oo, nn, no = old @ old.T, new @ new.T, new @ old.T
    crossed, across, own = no + no.T, float(np.trace(no)), float(np.trace(oo))
    scale, r = 1.0, None
    for _ in range(4):
        # The same as gap @ gap.T for gap = new - scale * old, without the long product.
        together = nn - scale * crossed + scale * scale * oo
        if r is None:
            r = np.random.default_rng(0).normal(size=len(old)).astype(np.float32)
        for _ in range(50):
            r = together @ r
            r /= np.linalg.norm(r)
        # What is left of both, once r is taken out of them.
        before, after = r @ old, r @ new
        scale = (across - float(before @ after)) / (own - float(before @ before))
    # Once in full, from the numbers themselves, so the shares do not rest on the shortcut.
    gap = new - scale * old
    values, vectors = np.linalg.eigh(gap @ gap.T)
    r = vectors[:, -1]
    before, after = r @ old, r @ new
    kept = float(before @ after / (before @ before)) / scale
    return {
        "scale": scale,
        "one": float(values[-1] / max(values.sum(), 1e-30)),
        "two": float(values[-2:].sum() / max(values.sum(), 1e-30)),
        "kept": kept,
        "r": r,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--altered", required=True)
    args = parser.parse_args()
    base, altered = blocks(args.base), blocks(args.altered)
    print(f"{len(base)} blocks and {len(altered)}; "
          f"only in one of them: {sorted(set(base) ^ set(altered)) or 'none'}")

    directions, same = [], 0
    for name in sorted(set(base) & set(altered),
                       key=lambda n: ([int(p) if p.isdigit() else -1 for p in n.split(".")], n)):
        if base[name][:2] != altered[name][:2]:
            print(f"{name}: {base[name][:2]} became {altered[name][:2]}")
            continue
        if np.array_equal(base[name][2], altered[name][2]):
            same += 1
            continue
        old, new = numbers(base[name]), numbers(altered[name])
        apart = float(np.linalg.norm(new - old) / np.linalg.norm(old))
        size = float(np.linalg.norm(new) / np.linalg.norm(old))
        line = f"{name}: {apart:.4f} apart, size x{size:.5f}"
        if name.endswith(WRITES):
            found = anatomy(old, new)
            directions.append((name, found["r"]))
            line += (f", rescaled x{found['scale']:.5f}, one direction holds "
                     f"{found['one']:.1%} of the change (two {found['two']:.1%}), "
                     f"{found['kept']:+.3f} of it kept")
        print(line, flush=True)
    print(f"{same} blocks are the same to the last bit")

    if directions:
        print("how alike the directions are (1 is the same):")
        for name, r in directions:
            print("  " + " ".join(f"{abs(float(r @ other)):.2f}" for _, other in directions),
                  name)


if __name__ == "__main__":
    main()
