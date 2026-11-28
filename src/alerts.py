"""Step 5: stock-wise alerts with relevance, confidence and PAST impact of similar news."""
import numpy as np
import pandas as pd

from config import OUT

MIN_RELEVANCE, MIN_CONFIDENCE, MIN_HISTORY = 0.7, 0.7, 30
HORIZON = 1   # report the average same-day-plus-next-day abnormal return


def history(events: pd.DataFrame) -> dict:
    """For each (event type, sentiment): dates and running mean of CAR[0,1]."""
    e = events[events.events.fillna("") != ""].assign(
        kind=lambda d: d.events.str.split(";")).explode("kind")
    out = {}
    for key, g in e.sort_values("day").groupby(["kind", "sentiment"]):
        out[key] = (g.day.to_numpy(), np.cumsum(g.car_day0_1.to_numpy()))
    return out


def main():
    news = pd.read_csv(OUT / "news_company.csv.gz", parse_dates=["datetime"],
                       keep_default_na=False)
    events = pd.read_csv(OUT / "events.csv.gz", parse_dates=["day"])
    hist = history(events)
    cal = np.sort(events.day.unique())

    a = news[~news.price_reaction & ~news.roundup & (news.events != "")
             & (news.sentiment != "neutral") & (news.relevance >= MIN_RELEVANCE)
             & (news.confidence >= MIN_CONFIDENCE)].copy()

    def past_impact(r):
        # Only events whose return window had fully closed BEFORE this alert (no look-ahead).
        i = np.searchsorted(cal, np.datetime64(r.datetime.normalize()))
        if i <= HORIZON:
            return pd.Series([np.nan, 0, ""])
        cutoff = cal[i - HORIZON - 1]
        best = (np.nan, 0, "")
        for kind in r.events.split(";"):
            if (kind, r.sentiment) in hist:
                days, total = hist[(kind, r.sentiment)]
                n = int(np.searchsorted(days, cutoff, side="right"))
                if n >= MIN_HISTORY and n > best[1]:
                    best = (100 * total[n - 1] / n, n, kind)
        return pd.Series(best)

    a[["hist_car01_pct", "hist_n", "hist_basis"]] = a.apply(past_impact, axis=1)
    a["alert_score"] = (a.relevance * a.confidence).round(3)
    a = a.sort_values("datetime", ascending=False).drop_duplicates(["symbol", "headline"])
    a.drop(columns=["alias", "price_reaction", "roundup"]).to_csv(OUT / "alerts.csv.gz",
                                                                  index=False)
    print(f"{len(a):,} alerts; {a.hist_car01_pct.notna().mean():.0%} have historical context")


if __name__ == "__main__":
    main()
