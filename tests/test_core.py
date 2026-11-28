import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from market import abnormal_returns, daily_returns, event_day  # noqa: E402
from nlp import CompanyLinker, extract_events, is_market_wrap, is_price_reaction  # noqa: E402

linker = CompanyLinker()
symbols = lambda t: [s for s, _, _ in linker.find(t)]


def test_longer_name_blocks_shorter_alias():
    assert symbols("Reserve Bank of India holds rates") == []
    assert symbols("State Bank of India Q2 profit up") == ["SBIN"]
    assert symbols("Bank of India raises funds") == ["BANKINDIA"]


def test_matching_is_whole_word_and_case_sensitive():
    assert symbols("Analysts accept the record") == []
    assert symbols("Infosys and TCS hire less") == ["INFY", "TCS"]


@pytest.mark.parametrize("text,tag", [
    ("Infosys Q2 net profit rises 12%", "earnings"),
    ("Lupin to acquire US drug maker", "mergers_acquisitions"),
    ("L&T bags Rs 2,000 crore order", "order_contract"),
    ("Yes Bank CFO resigns", "management_change"),
])
def test_event_rules(text, tag):
    assert tag in extract_events(text)


def test_price_reaction_vs_business_news():
    assert is_price_reaction("Infosys shares plunge 10% after guidance cut")
    assert is_price_reaction("Ceat Falls 7% After Listing")
    assert not is_price_reaction("Maruti sales up 10% in May")
    assert not is_price_reaction("Tata Steel net profit falls 20%")
    assert is_market_wrap("Sensex gains 145 pts; ICICI Bank up")


def test_event_day_respects_market_close():
    cal = pd.DatetimeIndex(["2017-01-06", "2017-01-09", "2017-01-10"])  # Fri, Mon, Tue
    ts = pd.Series(pd.to_datetime(["2017-01-06 10:00", "2017-01-06 18:00",
                                   "2017-01-07 12:00", "2017-01-09 15:30"]))
    assert list(event_day(ts, cal).dt.day) == [6, 9, 9, 9]


def test_unadjusted_split_is_removed():
    cal = pd.date_range("2015-01-01", periods=3)
    r = daily_returns(pd.Series([1000.0, 500.0, 505.0], index=cal), cal)
    assert np.isnan(r.iloc[1]) and r.iloc[2] == pytest.approx(0.01)


def test_market_model_recovers_injected_shock():
    rng = np.random.default_rng(0)
    m = rng.normal(0, 0.01, 200)
    s = 0.001 + 1.5 * m + rng.normal(0, 0.001, 200)
    s[160] += 0.05
    ar, alpha, beta = abnormal_returns(s, m, 160)
    assert beta == pytest.approx(1.5, abs=0.05)
    assert ar[5] == pytest.approx(0.05, abs=0.005)
