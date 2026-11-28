"""Paths and every tunable constant, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"
for p in (RAW, OUT, REPORTS, MODELS):
    p.mkdir(parents=True, exist_ok=True)

# Public repositories, pinned to a commit so results are reproducible.
SOURCES = {
    "sentfin": ("https://github.com/pyRis/SEntFiN.git",
                "eba43610fe3cb57a3e5773cd6c037da1f8992ad5"),
    "pulse": ("https://github.com/SanjayShetty01/PredictingOpeningPriceNifty50.git",
              "a78795dfba64c2974ec29400f0cdc60b3486787d"),
    "prices": ("https://github.com/BennyThadikaran/eod2_data.git",
               "fd4760c1a2d180fe018cd70c6e818484472c11e0"),
}

SEED = 42
NEWS_START, NEWS_END = "2014-04-01", "2017-06-30 23:59"
MARKET_CLOSE = "15:30"          # NSE close, IST
BENCHMARK = "nifty 500"
EXTRA_INDICES = ["nifty 50"]

MAX_ABS_RETURN = 0.25           # larger daily moves are treated as unadjusted corporate actions
EST_WINDOW = (-130, -11)        # days used to fit alpha and beta
MIN_EST_OBS = 90
EVENT_WINDOW = (-5, 5)
CAR_WINDOWS = {"pre": (-5, -1), "day0": (0, 0), "day0_1": (0, 1), "post": (1, 5)}
SENT_THRESHOLD = 0.2            # |P(pos) - P(neg)| needed to call a stock-day positive/negative
MAX_COMPANIES_PER_HEADLINE = 2  # more than this is a market round-up
