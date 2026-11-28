"""Market news intelligence dashboard.   Run:  streamlit run app.py"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from config import MODELS, OUT, REPORTS  # noqa: E402
from nlp import CompanyLinker, clean, extract_events, is_market_wrap, is_price_reaction  # noqa: E402

st.set_page_config(page_title="News Impact Analyzer", layout="wide")
COLORS = {"positive": "#2e8b57", "neutral": "#8a8a8a", "negative": "#c0392b"}


@st.cache_data
def load():
    news = pd.read_csv(OUT / "news_company.csv.gz", parse_dates=["datetime"], keep_default_na=False)
    alerts = pd.read_csv(OUT / "alerts.csv.gz", parse_dates=["datetime"])
    prices = pd.read_csv(OUT / "prices.csv.gz", index_col=0, parse_dates=True)
    study = pd.read_csv(REPORTS / "event_study.csv")
    robust = pd.read_csv(REPORTS / "robustness.csv")
    return news, alerts, prices, study, robust


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "sentiment.joblib"), CompanyLinker()


def explain(model, text, label, top=8):
    """Words that pushed a linear model towards `label`: TF-IDF value x coefficient."""
    pipe = model.calibrated_classifiers_[0].estimator
    x = pipe.named_steps["x"].transform([text])
    clf = pipe.named_steps["m"]
    # the calibrator trains on encoded labels, in the same order as model.classes_
    coef = clf.coef_[list(model.classes_).index(label)]
    contrib = x.multiply(coef).toarray()[0]
    names = pipe.named_steps["x"].get_feature_names_out()
    rows = [(n.split("__", 1)[1], c) for n, c in zip(names, contrib)
            if n.startswith("word__") and c > 0]
    return pd.DataFrame(sorted(rows, key=lambda r: -r[1])[:top], columns=["phrase", "contribution"])


news, alerts, prices, study, robust = load()
model, linker = load_model()

st.title("News Sentiment & Stock Impact Analyzer")
st.caption("Indian market headlines, April 2014 to June 2017 (historical replay, not a live feed). "
           "Educational proof of concept, not investment advice.")
tabs = st.tabs(["Overview", "Search news", "Alerts", "Stock view", "Event impact",
                "Try a headline", "Model quality"])

with tabs[0]:
    c = st.columns(4)
    c[0].metric("Company-headline pairs", f"{len(news):,}")
    c[1].metric("Companies", news.symbol.nunique())
    c[2].metric("Sectors", news.sector.nunique())
    c[3].metric("Alerts", f"{len(alerts):,}")
    monthly = news.groupby([news.datetime.dt.to_period("M").dt.to_timestamp(), "sentiment"]
                           ).size().rename("headlines").reset_index()
    st.plotly_chart(px.bar(monthly, x="datetime", y="headlines", color="sentiment",
                           color_discrete_map=COLORS, title="News volume by sentiment"))
    sec = news.groupby("sector").agg(net_sentiment=("score", "mean"), headlines=("score", "size")
                                     ).reset_index().sort_values("net_sentiment")
    st.plotly_chart(px.bar(sec, x="net_sentiment", y="sector", orientation="h", hover_data=["headlines"],
                           title="Average sentiment score by sector (-1 to +1)", height=520))

with tabs[1]:
    a, b, c, d = st.columns(4)
    q = a.text_input("Keyword")
    syms = b.multiselect("Company", sorted(news.company.unique()))
    sects = c.multiselect("Sector", sorted(news.sector.unique()))
    sents = d.multiselect("Sentiment", list(COLORS))
    kinds = sorted({e for v in news.events for e in v.split(";") if e})
    ev_sel = st.multiselect("Event type", kinds)
    v = news
    if q:
        v = v[v.headline.str.contains(q, case=False, regex=False)]
    if syms:
        v = v[v.company.isin(syms)]
    if sects:
        v = v[v.sector.isin(sects)]
    if sents:
        v = v[v.sentiment.isin(sents)]
    if ev_sel:
        v = v[v.events.map(lambda s: bool(set(s.split(";")) & set(ev_sel)))]
    st.write(f"{len(v):,} matches (newest 500 shown)")
    st.dataframe(v.sort_values("datetime", ascending=False).head(500)[
        ["datetime", "company", "headline", "sentiment", "confidence", "relevance", "events",
         "price_reaction"]], hide_index=True)

with tabs[2]:
    st.write("A headline becomes an alert when it has a tagged event, clear sentiment, is not market "
             "commentary or a price-move report, and passes both thresholds. **Past impact** is the "
             "average abnormal return (day 0 and 1) of *earlier* news of the same type and sentiment. "
             "It describes what happened around such news; it is not a forecast.")
    a, b, c = st.columns(3)
    asof = a.date_input("Replay as of", alerts.datetime.max().date(),
                        min_value=alerts.datetime.min().date(), max_value=alerts.datetime.max().date())
    rel = b.slider("Minimum relevance", 0.7, 1.0, 0.7, 0.05)
    conf = c.slider("Minimum confidence", 0.7, 1.0, 0.8, 0.05)
    watch = st.multiselect("Watchlist (empty = all)", sorted(alerts.company.unique()))
    v = alerts[(alerts.datetime < pd.Timestamp(asof) + pd.Timedelta(days=1))
               & (alerts.relevance >= rel) & (alerts.confidence >= conf)]
    if watch:
        v = v[v.company.isin(watch)]
    st.dataframe(v.head(200)[["datetime", "company", "sentiment", "events", "headline", "relevance",
                              "confidence", "hist_car01_pct", "hist_n", "hist_basis"]],
                 hide_index=True)

with tabs[3]:
    names = news.groupby(["company", "symbol"]).size().sort_values(ascending=False).reset_index()
    company = st.selectbox("Company", names.company)
    sym = names.set_index("company").symbol[company]
    p = prices[sym].dropna()
    g = news[(news.symbol == sym) & ~news.price_reaction & ~news.roundup & (news.events != "")]
    fig = go.Figure(go.Scatter(x=p.index, y=p, name="Close", line=dict(color="#34495e")))
    for s in ["positive", "negative"]:
        m = g[g.sentiment == s]
        y = p.reindex(m.datetime.dt.normalize(), method="bfill")
        fig.add_trace(go.Scatter(x=y.index, y=y, mode="markers", name=f"{s} event news",
                                 text=m.headline, marker=dict(color=COLORS[s], size=7, opacity=.7)))
    st.plotly_chart(fig)
    st.caption("Prices are adjusted for most splits and bonuses, not dividends; a few unadjusted "
               "corporate actions show as jumps here and are removed from the return calculations.")
    st.dataframe(g.sort_values("datetime", ascending=False).head(100)[
        ["datetime", "headline", "sentiment", "confidence", "events"]], hide_index=True)

with tabs[4]:
    meta = json.loads((REPORTS / "event_study_meta.json").read_text())
    st.write(f"{meta['stock_day_events']:,} stock-day events, {meta['stocks']} stocks. Abnormal return "
             "= actual return minus the return expected from the stock's own beta to Nifty 500.")
    st.image(str(REPORTS / "car_curves.png"))
    st.subheader("Positive minus negative news: mean abnormal return gap (%)")
    m = robust[robust.variant.str.startswith("main")]
    st.plotly_chart(px.bar(m, x="window", y="spread_pct", error_y=m.ci_high_pct - m.spread_pct,
                           error_y_minus=m.spread_pct - m.ci_low_pct))
    st.info("The gap is large before and on the news day, and indistinguishable from zero on days 1-5. "
            "News and prices move together; this data shows no tradable follow-through.")
    kind = st.selectbox("Event type", sorted(study.event_type.unique()))
    st.dataframe(study[study.event_type == kind], hide_index=True)
    st.subheader("Robustness checks")
    st.dataframe(robust, hide_index=True)

with tabs[5]:
    text = clean(st.text_input("Headline", "Infosys Q2 net profit beats estimates, raises guidance"))
    if text:
        masked = linker.mask(text)
        proba = model.predict_proba([masked])[0]
        label = model.classes_[np.argmax(proba)]
        st.subheader(f"{label.title()}  ({proba.max():.0%} confidence)")
        st.bar_chart(pd.Series(proba, index=model.classes_))
        st.write("**Companies:**", ", ".join(linker.name[s] for s, _, _ in linker.find(text)) or "none tracked")
        st.write("**Events:**", ", ".join(extract_events(text)) or "none")
        st.write("**Reports a price move:**", "yes" if is_price_reaction(text) else "no",
                 " | **Market commentary:**", "yes" if is_market_wrap(text) else "no")
        st.write(f"**Phrases pushing towards '{label}':**")
        st.dataframe(explain(model, masked, label), hide_index=True)

with tabs[6]:
    mt = json.loads((REPORTS / "sentiment_metrics.json").read_text())
    c = st.columns(3)
    c[0].metric("Test macro-F1", f"{mt['test_macro_f1']:.3f}")
    c[1].metric("Test accuracy", f"{mt['test_accuracy']:.3f}")
    c[2].metric("Calibration error", f"{mt['expected_calibration_error']:.3f}")
    st.dataframe(pd.read_csv(REPORTS / "model_comparison.csv"), hide_index=True)
    a, b = st.columns(2)
    a.image(str(REPORTS / "confusion_matrix.png"))
    b.image(str(REPORTS / "calibration.png"))
    st.dataframe(pd.read_csv(REPORTS / "ablations.csv"), hide_index=True)
    st.write("Most confident mistakes on the test set")
    st.dataframe(pd.read_csv(REPORTS / "test_errors.csv").head(30), hide_index=True)
