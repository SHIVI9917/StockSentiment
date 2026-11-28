"""Build the data files for the static website in docs/ (GitHub Pages).

Run after run_all.py:   python src/export_web.py
"""
import json
import re

import joblib
import numpy as np
import pandas as pd

import nlp
from config import EVENT_WINDOW, MODELS, OUT, REPORTS, ROOT, SEED
from event_study import build_events, spread
from sensitivity import STRICT

WEB = ROOT / "docs" / "data"
SAMPLE_ALERTS = 400     # a small sample only: the news file has no licence we have seen


def write(name, obj):
    WEB.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (WEB / f"{name}.js").write_text(f"window.{name.upper()}={text};\n", encoding="utf-8")


def export_model():
    m = joblib.load(MODELS / "sentiment.joblib")
    calibrated = m.calibrated_classifiers_[0]
    union, clf = calibrated.estimator.named_steps["x"], calibrated.estimator.named_steps["m"]
    parts = {}
    for name, vec in union.transformer_list:
        terms = sorted(vec.vocabulary_, key=vec.vocabulary_.get)
        parts[name] = {"terms": terms, "idf": np.round(vec.idf_, 6).tolist()}
    uni = pd.read_csv(ROOT / "data" / "universe.csv")
    write("model", {
        "classes": m.classes_.tolist(), **parts,
        "coef": np.round(clf.coef_, 6).tolist(),
        "intercept": clf.intercept_.tolist(),
        "beta": float(calibrated.calibrators[0].beta_),
        "companies": [[r.symbol, r.company, r.sector, r.aliases.split(";")] for r in uni.itertuples()],
        "blockers": nlp.BLOCKERS,
        "events": nlp.EVENT_RULES,
        "price": {"share": nlp._SHARE_MOVE.pattern, "because": nlp._MOVE_BECAUSE.pattern,
                  "pct": nlp._PCT_MOVE.pattern, "business": nlp._BUSINESS.pattern},
        "wrap": nlp._MARKET_WRAP.pattern,
    })


def export_results():
    read = lambda f: pd.read_csv(REPORTS / f)
    js = lambda f: json.loads((REPORTS / f).read_text())
    news = pd.read_csv(OUT / "news_company.csv.gz", parse_dates=["datetime"], keep_default_na=False)
    events = pd.read_csv(OUT / "events.csv.gz", keep_default_na=False)
    days = list(range(EVENT_WINDOW[0], EVENT_WINDOW[1] + 1))

    def curves(frame):
        out = {}
        for s in ["positive", "neutral", "negative"]:
            g = frame[frame.sentiment == s]
            out[s] = {"n": len(g), "car": np.round(
                100 * g[[f"ar_{d}" for d in days]].mean().cumsum(), 4).tolist()}
        return out

    price_only = build_events(news[news.price_reaction & ~news.roundup])
    robust = read("robustness.csv")
    strict = build_events(news[~news.price_reaction & ~news.roundup
                               & ~news.headline.str.contains(STRICT)])
    rng = np.random.default_rng(SEED)
    strict_rows = [{"variant": "much stricter price-move filter", "n_events": len(strict),
                    **spread(strict, w, rng)} for w in ["pre", "day0", "day0_1", "post"]]

    ai = read("ai_check.csv")
    stream = [{"check": label, "correct": int((ai[col] == "y").sum()), "n": len(ai)}
              for label, col in [("Company link", "company_correct"),
                                 ("Sentiment", "sentiment_correct"),
                                 ("Event tags (all exact)", "events_correct"),
                                 ("Price-move flag", "price_reaction_correct")]]
    for row in stream:                       # Wilson 95% interval
        p, n, z = row["correct"] / row["n"], row["n"], 1.96
        mid = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        row.update(low=mid - half, high=mid + half)

    study = read("event_study.csv")
    types = study[(study.event_type != "all") & (study.window == "day0")][
        ["event_type", "sentiment", "n_events", "mean_pct", "p_adj"]]
    write("results", {
        "days": days, "curves": {"news": curves(events), "price": curves(price_only)},
        "spreads": robust.to_dict("records") + strict_rows,
        "types": types.to_dict("records"),
        "models": read("model_comparison.csv")[["model", "cv_macro_f1", "test_macro_f1",
                                                 "test_accuracy"]].to_dict("records"),
        "ablations": read("ablations.csv").to_dict("records"),
        "metrics": js("sentiment_metrics.json"), "funnel": js("pipeline_funnel.json"),
        "study": js("event_study_meta.json"), "stream": stream,
        "n_alerts": len(pd.read_csv(OUT / "alerts.csv.gz")),
    })

    alerts = pd.read_csv(OUT / "alerts.csv.gz", keep_default_na=False).head(SAMPLE_ALERTS)
    alerts["hist"] = pd.to_numeric(alerts.hist_car01_pct, errors="coerce").round(2)
    rows = alerts[["datetime", "company", "sector", "sentiment", "events", "headline",
                   "relevance", "confidence", "hist", "hist_n"]].astype(object)
    write("alerts", rows.where(rows.notna(), None).to_dict("records"))


if __name__ == "__main__":
    export_model()
    export_results()
    for f in sorted(WEB.glob("*.js")):
        print(f.name, f"{f.stat().st_size / 1e6:.2f} MB")
