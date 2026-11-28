# News Sentiment & Stock Impact Analyzer

Project 4 proof of concept: turns Indian market headlines into company, sector, event and
sentiment tags, measures how stock prices moved around that news, and serves it in a
searchable dashboard with alerts.

## Run it

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py               # works straight away on the included outputs

    python run_all.py                  # rebuild from raw data (needs git + internet)

## Website (GitHub Pages)

`docs/` is a static website: results, alerts, charts, and the sentiment model running in the
browser. In the repository, open Settings, then Pages, and publish branch `main`, folder
`/docs`. To preview locally, open `docs/index.html`. It shows only the latest 400 alerts.

    python src/export_web.py       # rebuild the website data from the outputs
    python tests/web_parity.py     # browser model must match Python (needs Node.js)

## Pipeline

| Step | Script (in `src/`) | Output |
|---|---|---|
| 1 | `download_data.py` | raw data at pinned commits in `data/raw/` |
| 2 | `train_sentiment.py` | `models/sentiment.joblib`, metrics, ablations, errors |
| 3 | `process_news.py` | company, sector, event, sentiment and relevance per headline |
| 4 | `event_study.py` | abnormal returns, statistics, robustness checks |
| 5 | `alerts.py` | alerts with relevance, confidence and past impact |
| 6 | `export_web.py` | data files for the website in `docs/data/` |

`nlp.py` holds entity and event rules, `market.py` the return calculations,
`config.py` every threshold.

## Results

| Measure | Value |
|---|---|
| Sentiment test macro-F1 (1,352 held-out headlines) | 0.845 (95% CI 0.824 to 0.864) |
| VADER baseline / majority baseline, test macro-F1 | 0.510 / 0.177 |
| Expected calibration error, before / after temperature scaling | 0.081 / 0.020 |
| Company-headline pairs / companies | 43,711 / 140 |
| Stock-day events in the study | 15,795 |
| Positive minus negative abnormal return, news day | +1.00 pp (95% CI 0.89 to 1.11) |
| Same, after-close and non-trading-hour news only | +0.42 pp (0.25 to 0.60) |
| Same, days 1 to 5 after | -0.07 pp (-0.26 to 0.10) |

**Reading:** sentiment agrees with how prices move around the news, a larger gap already
exists in the five days before it, and there is no detectable follow-through afterwards.
This is an association, not proof that news causes moves, and not a trading signal.

## Accuracy on the news stream (AI spot check)

100 randomly sampled company-headline pairs. **Labelled by an AI assistant (Claude), which
also wrote the rules; this is not independent human validation.** Labels were assigned
before viewing the sample's predictions. Labels are in `reports/ai_check.csv`.

| Check | Correct | 95% CI |
|---|---|---|
| Company link | 97% | 91.5 to 99.0 |
| Sentiment (macro-F1 0.645) | 66% | 56.3 to 74.5 |
| Event tags, exact set per headline | 77% | 67.8 to 84.2 |
| Price-move flag | 85% | 76.7 to 90.7 |

- Sentiment is far weaker here than on the SEntFiN test set (84.5% accuracy). Mean stated
  confidence was 0.81, so confidence is overstated on this stream.
- Sentiment accuracy was 76% (55/72) at confidence 0.7 or more, and 39% (11/28) below.
- Event tags: precision 41/42, recall 41/65.
- Price-move flag: precision 17/17, recall 17/32. With the market round-up filter, 8 of
  the 70 sampled rows that reach the event study were still price-move reports.

Sensitivity (`python src/sensitivity.py`), positive minus negative gap in points:

| Filter | News day | Days 1 to 5 |
|---|---|---|
| Current | 1.00 (0.89, 1.12) | -0.07 (-0.25, 0.12) |
| Much stricter (removes 17% more rows) | 0.70 (0.59, 0.82) | -0.16 (-0.34, 0.02) |
| Stricter, after-close news only | 0.49 (0.30, 0.68) | -0.32 (-0.64, -0.01) |

The same-day association remains but is smaller, so the 1.00 figure is partly inflated by
price-move reports. There is still no follow-through in the direction of the sentiment.

## Data

| Data | Source | Notes |
|---|---|---|
| 10,753 labelled headlines | SEntFiN 1.0, github.com/pyRis/SEntFiN | MIT licence; Sinha et al., 2022 |
| 422k timestamped headlines | `News_Headlines.csv`, github.com/SanjayShetty01/PredictingOpeningPriceNifty50 (collected from Zerodha Pulse) | no licence file seen; study use only |
| NSE daily prices and indices | github.com/BennyThadikaran/eod2_data (from NSE reports) | not dividend-adjusted; no licence checked |

Check data rights before any commercial use, including integration into a product.

## Limitations

- Historical replay (Apr 2014 to Jun 2017), headlines only; no live feed or filings.
- 140 hand-listed companies; others are invisible. Companies delisted or renamed since then
  may be missing (survivorship bias).
- One sentiment per headline, applied to every company in it. 1,233 mixed-sentiment
  training headlines were left out, so test scores do not cover that harder case.
- Accuracy on this news stream rests on a 100-row AI spot check only. For a human check,
  label `reports/manual_check.csv` and run `src/score_manual_check.py`.
- Daily prices cannot separate intraday cause and effect. Overlapping event windows are
  not removed. Daily moves above 25% are dropped as likely unadjusted corporate actions;
  smaller unadjusted ones may remain.
- Timestamps are assumed to be IST.
- Training headlines span 2002-2017, overlapping the study period (134 news rows also
  appear in the training set). Fine for description, not for a trading backtest.
- The relevance score and alert thresholds are hand-set, not learned or validated.
- No separate API; outputs are CSV files and the dashboard.
