"""Step 4: do stock prices move around news, in the direction of its sentiment?"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from config import (BENCHMARK, CAR_WINDOWS, EVENT_WINDOW, OUT, REPORTS, SEED, SENT_THRESHOLD)
from market import abnormal_returns, daily_returns, event_day, load_close

DAYS = list(range(EVENT_WINDOW[0], EVENT_WINDOW[1] + 1))


def label(score):
    return np.where(score > SENT_THRESHOLD, "positive",
                    np.where(score < -SENT_THRESHOLD, "negative", "neutral"))


def build_events(news: pd.DataFrame) -> pd.DataFrame:
    """One observation per stock per event day, with abnormal returns attached."""
    bench = load_close(BENCHMARK)
    cal = bench.index
    mkt = daily_returns(bench, cal).to_numpy()
    news = news.assign(day=event_day(news.datetime, cal)).dropna(subset=["day"])
    agg = news.groupby(["symbol", "sector", "day"]).agg(
        score=("score", "mean"), n_headlines=("news_id", "size"),
        events=("events", lambda s: ";".join(sorted({e for v in s.dropna()
                                                       for e in v.split(";") if e}))),
        example=("headline", "first")).reset_index()
    rows = []
    for sym, g in agg.groupby("symbol"):
        r = daily_returns(load_close(sym), cal).to_numpy()
        for rec in g.to_dict("records"):
            res = abnormal_returns(r, mkt, cal.get_loc(rec["day"]))
            if res is None:
                continue
            ar, alpha, beta = res
            rec.update(beta=beta, **{f"ar_{d}": v for d, v in zip(DAYS, ar)})
            for name, (a, b) in CAR_WINDOWS.items():
                rec[f"car_{name}"] = ar[DAYS.index(a):DAYS.index(b) + 1].sum()
            rows.append(rec)
    ev = pd.DataFrame(rows)
    ev["sentiment"] = label(ev.score)
    return ev


def clustered_test(values: pd.Series, dates: pd.Series, rng, n_boot=2000):
    """Mean with inference that treats each DATE as one observation.

    Stocks hit on the same day share shocks, so counting them as independent
    would overstate significance.
    """
    daily = values.groupby(dates).mean().to_numpy()
    t = stats.ttest_1samp(daily, 0.0)
    boot = rng.choice(daily, (n_boot, len(daily))).mean(1)
    return {"n_events": len(values), "n_days": len(daily), "mean_pct": 100 * values.mean(),
            "median_pct": 100 * values.median(), "share_positive": (values > 0).mean(),
            "day_mean_pct": 100 * daily.mean(), "t_stat": t.statistic, "p_value": t.pvalue,
            "ci_low_pct": 100 * np.percentile(boot, 2.5),
            "ci_high_pct": 100 * np.percentile(boot, 97.5)}


def summarise(ev, rng, min_events=50):
    rows = []
    groups = [("all", s, ev[ev.sentiment == s]) for s in ["positive", "neutral", "negative"]]
    kinds = sorted({e for v in ev.events for e in v.split(";") if e})
    for k in kinds:
        has = ev.events.str.split(";").map(lambda l: k in l)
        groups += [(k, s, ev[has & (ev.sentiment == s)]) for s in ["positive", "negative"]]
    for event_type, sent, g in groups:
        if len(g) < min_events:
            continue
        for window in CAR_WINDOWS:
            rows.append({"event_type": event_type, "sentiment": sent, "window": window,
                         **clustered_test(g[f"car_{window}"], g.day, rng)})
    out = pd.DataFrame(rows)
    # many tests -> control the false discovery rate (Benjamini-Hochberg)
    out["p_adj"] = stats.false_discovery_control(out.p_value)
    return out


def spread(ev, window, rng, n_boot=2000):
    """Positive minus negative mean CAR, bootstrapping whole dates."""
    d = ev[ev.sentiment != "neutral"]
    col = f"car_{window}"
    g = d.groupby(["day", "sentiment"])[col].agg(["sum", "size"]).unstack(fill_value=0)
    a = np.column_stack([g[("sum", "positive")], g[("size", "positive")],
                         g[("sum", "negative")], g[("size", "negative")]])
    boot = []
    for _ in range(n_boot):
        s = a[rng.integers(0, len(a), len(a))].sum(0)
        boot.append(s[0] / s[1] - s[2] / s[3])
    s = a.sum(0)
    return {"window": window, "spread_pct": 100 * (s[0] / s[1] - s[2] / s[3]),
            "ci_low_pct": 100 * np.percentile(boot, 2.5),
            "ci_high_pct": 100 * np.percentile(boot, 97.5)}


def main():
    rng = np.random.default_rng(SEED)
    news = pd.read_csv(OUT / "news_company.csv.gz", parse_dates=["datetime"],
                       keep_default_na=False)
    clean_news = news[~news.price_reaction & ~news.roundup]
    ev = build_events(clean_news)
    ev.to_csv(OUT / "events.csv.gz", index=False)
    # compact price file so the dashboard does not need the raw download
    pd.DataFrame({s: load_close(s) for s in [BENCHMARK, *sorted(news.symbol.unique())]}
                 ).loc["2014-01-01":"2017-07-31"].to_csv(OUT / "prices.csv.gz")
    summary = summarise(ev, rng)
    summary.to_csv(REPORTS / "event_study.csv", index=False)

    # Robustness: what changes if we vary the design?
    variants = {
        "main (no price-move headlines, no round-ups)": ev,
        "price-move headlines ONLY (reverse causality)":
            build_events(news[news.price_reaction & ~news.roundup]),
        "material events only (earnings, M&A, orders, ...)": ev[ev.events != ""],
        "high-confidence headlines only (>=0.7)":
            build_events(clean_news[clean_news.confidence >= 0.7]),
        "after-close / non-trading-hour news only": build_events(clean_news[
            (clean_news.datetime.dt.strftime("%H:%M") > "15:30")
            | (clean_news.datetime.dt.dayofweek >= 5)]),
        "first half (to Oct 2015)": ev[ev.day < "2015-11-01"],
        "second half (from Nov 2015)": ev[ev.day >= "2015-11-01"],
    }
    rob = pd.DataFrame([{"variant": n, "n_events": len(v), **spread(v, w, rng)}
                        for n, v in variants.items() for w in CAR_WINDOWS])
    rob.to_csv(REPORTS / "robustness.csv", index=False)

    corr = {w: dict(zip(("spearman_rho", "p_value"), map(float, stats.spearmanr(
        ev.score, ev[f"car_{w}"])))) for w in CAR_WINDOWS}
    meta = {"stock_day_events": len(ev), "stocks": int(ev.symbol.nunique()),
            "trading_days": int(ev.day.nunique()), "mean_beta": float(ev.beta.mean()),
            "first_day": str(ev.day.min().date()), "last_day": str(ev.day.max().date()),
            "sentiment_counts": ev.sentiment.value_counts().to_dict(),
            "score_vs_car_rank_correlation": corr}
    (REPORTS / "event_study_meta.json").write_text(json.dumps(meta, indent=2))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (title, data) in zip(axes, [
            ("News headlines (main sample)", ev),
            ("Price-move headlines (excluded)", variants["price-move headlines ONLY (reverse causality)"])]):
        for s, c in [("positive", "tab:green"), ("neutral", "grey"), ("negative", "tab:red")]:
            g = data[data.sentiment == s]
            ax.plot(DAYS, 100 * g[[f"ar_{d}" for d in DAYS]].mean().cumsum(), "o-", color=c,
                    label=f"{s} (n={len(g):,})")
        ax.axvline(0, color="k", lw=0.8, ls="--"); ax.axhline(0, color="k", lw=0.5)
        ax.set_title(title); ax.set_xlabel("trading days from event"); ax.legend(fontsize=8)
    axes[0].set_ylabel("mean cumulative abnormal return (%)")
    plt.tight_layout(); plt.savefig(REPORTS / "car_curves.png", dpi=130); plt.close()

    print(json.dumps(meta, indent=1))
    pd.set_option("display.width", 200)
    print(summary[summary.event_type == "all"].round(4).to_string(index=False))
    print(summary[summary.p_adj < 0.05].round(4).to_string(index=False))
    print(rob.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
