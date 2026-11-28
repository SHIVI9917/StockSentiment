"""Step 3: clean the news stream, link companies, tag events and score sentiment."""
import json

import joblib
import pandas as pd

from config import (MAX_COMPANIES_PER_HEADLINE, MODELS, NEWS_END, NEWS_START, OUT, RAW,
                    REPORTS, SEED)
from nlp import CompanyLinker, clean, extract_events, is_market_wrap, is_price_reaction


def main():
    news = pd.read_csv(RAW / "pulse" / "News_Headlines.csv", usecols=["Headlines", "Date_Time"])
    funnel = {"raw_rows": len(news)}
    news["datetime"] = pd.to_datetime(news.Date_Time, errors="coerce")
    funnel["bad_timestamp_1970_or_missing"] = int(
        (news.datetime.isna() | (news.datetime.dt.year == 1970)).sum())
    news = news[news.datetime.between(NEWS_START, NEWS_END) & news.Headlines.notna()].copy()
    funnel["in_study_period"] = len(news)
    news["headline"] = news.Headlines.map(clean)
    # the same story is often re-published: keep the first time it appeared
    news = news.sort_values("datetime").drop_duplicates("headline", keep="first")
    funnel["unique_headlines"] = len(news)

    linker = CompanyLinker()
    news["matches"] = news.headline.map(linker.find)
    news = news[news.matches.map(len) > 0].reset_index(drop=True)
    funnel["mention_a_tracked_company"] = len(news)

    model = joblib.load(MODELS / "sentiment.joblib")
    proba = model.predict_proba(news.headline.map(linker.mask))
    cols = [f"p_{c}" for c in model.classes_]
    news[cols] = proba
    news["sentiment"] = model.classes_[proba.argmax(1)]
    news["confidence"] = proba.max(1)
    news["score"] = news.p_positive - news.p_negative
    news["events"] = news.headline.map(lambda t: ";".join(extract_events(t)))
    news["price_reaction"] = news.headline.map(is_price_reaction)
    news["n_companies"] = news.matches.map(len)
    news["roundup"] = ((news.n_companies > MAX_COMPANIES_PER_HEADLINE)
                       | news.headline.map(is_market_wrap))
    news["news_id"] = range(len(news))

    # one row per (headline, company)
    long = news.explode("matches").reset_index(drop=True)
    long[["symbol", "alias", "position"]] = pd.DataFrame(long.matches.tolist())
    long["company"] = long.symbol.map(linker.name)
    long["sector"] = long.symbol.map(linker.sector)

    # Relevance (0-1): a transparent hand-set score, NOT a learned model.
    long["relevance"] = (
        0.5 / long.n_companies                                   # headline is focused on it
        + 0.2 * (long.position <= 10)                            # company is the subject
        + 0.3 * ((long.events != "") & ~long.price_reaction)     # a concrete, material event
    ).round(3)

    keep = ["news_id", "datetime", "headline", "symbol", "company", "sector", "alias",
            "sentiment", "confidence", "score", "events", "price_reaction", "n_companies",
            "roundup", "relevance"]
    long[keep].to_csv(OUT / "news_company.csv.gz", index=False)

    funnel.update(company_headline_pairs=len(long),
                  price_reaction_share=float(news.price_reaction.mean()),
                  roundup_share=float(news.roundup.mean()),
                  with_event_tag_share=float((news.events != "").mean()),
                  companies_seen=int(long.symbol.nunique()),
                  sentiment_mix=news.sentiment.value_counts(normalize=True).round(4).to_dict())
    (REPORTS / "pipeline_funnel.json").write_text(json.dumps(funnel, indent=2))
    print(json.dumps(funnel, indent=2))

    # Files for YOU to hand-label: they measure quality on this unlabelled news stream.
    path = REPORTS / "manual_check.csv"
    if not path.exists():
        s = long.sample(100, random_state=SEED)[
            ["headline", "company", "sentiment", "events", "price_reaction"]]
        for col in ["company_correct", "sentiment_correct", "events_correct",
                    "price_reaction_correct"]:
            s[col] = ""
        s.to_csv(path, index=False)


if __name__ == "__main__":
    main()
