"""Runs the finished program on published pairs and writes down what its second look says.

  python recheck.py TOOL OUT PAIRS [PAIRS ...]

PAIRS are lines of JSON with suspect, against and claimed or kind. Only samples are downloaded, unless blocks
are read in full. Pairs that are already in OUT are skipped. The program never prints a direction.
"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def lines(path):
    return [json.loads(line) for line in Path(path).read_text("utf-8").splitlines()]


def look(tool, out, one):
    ask = [tool, "origin", one["suspect"], one["against"], "--published", "--seed", "1", "--json"]
    ran = subprocess.run(ask, capture_output=True, text=True, encoding="utf-8")
    if ran.returncode:
        print("FAILED", one["suspect"], ran.stderr.strip()[:200], flush=True)
        return
    saw = json.loads(ran.stdout)
    told = {"suspect": one["suspect"], "against": one["against"],
            "claimed": one.get("claimed") or one["kind"],
            "finding": saw["finding"], "alone": saw["alone"]}
    with open(out, "a", encoding="utf-8") as file:
        file.write(json.dumps(told) + "\n")
    alone = saw["alone"] or {}
    print(saw["finding"], "removed" if alone.get("removed") else "patched" if alone.get("patched") else "-",
          one["suspect"], flush=True)


def main():
    tool, out, *paths = sys.argv[1:]
    done = {(one["suspect"], one["against"]) for one in lines(out)} if Path(out).exists() else set()
    todo = {(one["suspect"], one["against"]): one for path in paths for one in lines(path)}
    todo = [one for pair, one in todo.items() if pair not in done]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda one: look(str(Path(tool).resolve()), out, one), todo))


if __name__ == "__main__":
    main()
