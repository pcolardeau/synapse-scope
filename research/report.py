"""Reads a sealed record of comparisons and says what it holds.

Two groups: uploads whose own card says their refusals were removed, and pairs of plain
packings of one release. The second group must never look altered. The first should,
though a card can be wrong in either direction, so a miss here is not always the
detector's fault.

  python report.py --record PATH

Prints what was found for each group, and how the shared-direction search went, which is
what the finding of "altered along one direction" rests on.
"""

import argparse
import json
import sys
from collections import Counter


def load(record):
    with open(record, encoding="utf8") as file:
        return [json.loads(line) for line in file if line.strip()]


def group_of(one):
    said = (one.get("claimed") or "").lower()
    if "altered" in said or "ablit" in said:
        return "says it was altered"
    if "plain packing" in said or "requantization" in said or "packings of one" in said:
        return "two plain packings"
    return "other"


def spread(values):
    if not values:
        return "none"
    values = sorted(values)
    middle = values[len(values) // 2]
    return f"lowest {values[0]:.2f}, middle {middle:.2f}, highest {values[-1]:.2f}"


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--record", required=True)
    args = args.parse_args()

    records = load(args.record)
    groups = {}
    for one in records:
        groups.setdefault(group_of(one), []).append(one)

    print(f"{len(records)} comparisons\n")
    for name, held in sorted(groups.items()):
        print(f"{name} — {len(held)}")
        findings = Counter(one["origin"]["finding"] for one in held)
        for finding, count in findings.most_common():
            print(f"    {finding:14} {count}")
        stands = [
            one["origin"]["searched"]["stands_out"]
            for one in held
            if (one["origin"].get("searched") or {}).get("blocks", 0) > 0
            and one["origin"]["searched"]["stands_out"] < 1e30
        ]
        print(f"    how far the shared direction stood out: {spread(stands)}")
        never = sum(1 for one in held if not (one["origin"].get("searched") or {}).get("blocks"))
        if never:
            print(f"    never searched: {never} (nothing in them to search)")
        print()

    altered = groups.get("says it was altered", [])
    plain = groups.get("two plain packings", [])
    if altered and plain:
        flagged = sum(1 for one in plain if one["origin"]["finding"] == "OneDirection")
        print("What matters most: how often a plain packing is called altered.")
        print(f"    {flagged} of {len(plain)}")
        caught = sum(1 for one in altered if one["origin"]["finding"] == "OneDirection")
        print(f"Of the uploads whose card says they were altered, {caught} of {len(altered)}")
        print("    were called altered along one direction.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
