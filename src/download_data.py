"""Step 1: fetch the three raw datasets at pinned commits (needs git and internet)."""
import subprocess

import pandas as pd

from config import BENCHMARK, EXTRA_INDICES, RAW, ROOT, SOURCES


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch(name, paths):
    url, sha = SOURCES[name]
    dest = RAW / name
    if not (dest / ".git").exists():
        dest.mkdir(parents=True, exist_ok=True)
        git("init", "-q", cwd=dest)
        git("remote", "add", "origin", url, cwd=dest)
    git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", sha, cwd=dest)
    # check out only the files we need (the price repo has thousands)
    git("checkout", "-q", sha, "--", *paths, cwd=dest)
    print(f"{name}: {len(paths)} file(s) at {sha[:8]}")


if __name__ == "__main__":
    universe = pd.read_csv(ROOT / "data" / "universe.csv")
    fetch("sentfin", ["SEntFiN.csv"])
    fetch("pulse", ["News_Headlines.csv"])
    symbols = list(universe.symbol.str.lower()) + [BENCHMARK, *EXTRA_INDICES]
    fetch("prices", [f"daily/{s}.csv" for s in symbols])
