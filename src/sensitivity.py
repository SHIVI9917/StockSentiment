"""Does the event-study gap survive a much stricter price-move filter?  Prints only.

The extra pattern was written after reviewing the filter's misses, so use this to test
how sensitive the result is, not to measure the filter's accuracy.
"""
import re

import numpy as np
import pandas as pd

from config import OUT, SEED
from event_study import build_events, spread

STRICT = re.compile(
    r"\b(?:gain(?:s|ed)?|fall(?:s|en)?|fell|surg\w+|slump\w*|jump\w*|rall(?:y|ies|ied)|plung\w+|"
    r"soar\w*|tank\w*|crash\w*|ris(?:es|ing)|rose|dip(?:s|ped)?|drop(?:s|ped)?|zoom\w*|slid(?:es)?|"
    r"climb\w*|spurt\w*|outperform\w*|drag(?:s|ged)?|shares?|stocks?|market (?:value|cap)|m-?cap|"
    r"highs?|lows?|up \d|down \d|top (?:gainer|loser)s?)\b", re.I)


def after_close(x):
    return x[(x.datetime.dt.strftime("%H:%M") > "15:30") | (x.datetime.dt.day_of_week >= 5)]


def main():
    news = pd.read_csv(OUT / "news_company.csv.gz", parse_dates=["datetime"], keep_default_na=False)
    base = news[~news.price_reaction & ~news.roundup]
    tight = base[~base.headline.str.contains(STRICT)]
    print(f"rows kept {len(base):,} -> {len(tight):,} ({1 - len(tight) / len(base):.0%} removed)")
    for name, frame in [("current filter", base), ("strict filter", tight),
                        ("current, after-close", after_close(base)),
                        ("strict, after-close", after_close(tight))]:
        events = build_events(frame)
        rng = np.random.default_rng(SEED)
        for window in ["pre", "day0", "post"]:
            r = spread(events, window, rng)
            print(f"{name:22s} n={len(events):6d} {window:5s} {r['spread_pct']:+.2f} "
                  f"({r['ci_low_pct']:+.2f}, {r['ci_high_pct']:+.2f})")


if __name__ == "__main__":
    main()
