"""Text processing: cleaning, company (entity) linking and rule-based event extraction."""
import re

import pandas as pd

from config import ROOT

# Longer names that CONTAIN a company alias but refer to something else. Matching them
# first stops e.g. "Reserve Bank of India" being tagged as Bank of India.
BLOCKERS = [
    "Reserve Bank of India", "Central Bank of India", "United Bank of India",
    "SBI Life", "SBI Mutual Fund", "SBI MF", "HDFC Bank MF", "Axis Mutual Fund",
    "Sun Pharma Advanced", "L&T Finance", "L&T Technology", "L&T Infotech",
    "Bosch Siemens", "ABB Group", "UltraTech Global", "South Indian Bank Ltd of",
]


def clean(text: str) -> str:
    text = str(text).replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", text).strip()


class CompanyLinker:
    """Dictionary (gazetteer) lookup with a hand-curated alias list.

    Case-sensitive, whole-word, longest alias wins. High precision for the covered
    companies; it cannot find companies that are not in data/universe.csv.
    """

    def __init__(self, universe: pd.DataFrame | None = None):
        if universe is None:
            universe = pd.read_csv(ROOT / "data" / "universe.csv")
        self.sector = dict(zip(universe.symbol, universe.sector))
        self.name = dict(zip(universe.symbol, universe.company))
        self.alias = {a: s for s, al in zip(universe.symbol, universe.aliases)
                      for a in al.split(";")}
        terms = sorted([*self.alias, *BLOCKERS], key=len, reverse=True)
        self.pattern = re.compile(
            r"(?<![\w&])(" + "|".join(map(re.escape, terms)) + r")(?![\w&])")

    def find(self, text: str) -> list[tuple[str, str, int]]:
        """Return (symbol, matched_text, start_position), one entry per company."""
        found = {}
        for m in self.pattern.finditer(text):
            sym = self.alias.get(m.group(1))
            if sym and sym not in found:
                found[sym] = (sym, m.group(1), m.start())
        return list(found.values())

    def mask(self, text: str) -> str:
        return self.pattern.sub(
            lambda m: "company" if m.group(1) in self.alias else m.group(1), text)


# --- Event extraction -------------------------------------------------------------------
# Transparent regular expressions: every tag can be traced to the words that fired it.
EVENT_RULES = {
    "earnings_surprise": r"\b(beats?|miss(es|ed)?|tops?|lags?)\b.{0,30}\b(estimates?|expectations?|forecasts?|consensus|street)\b"
                         r"|\b(above|below)[- ](estimates?|expectations?)\b",
    "earnings": r"\bQ[1-4]\b|\bnet (profit|loss)\b|\bquarterly (results?|profit|earnings)\b|\bPAT\b|\b(earnings|results)\b(?!.{0,15}\bdate\b)",
    "mergers_acquisitions": r"\bacquir\w+|\bacquisition|\bmerger\b|\bmerg(e|es|ed|ing)\b|\bbuy(s|ing)?\b.{0,25}\bstake\b|\bstake (sale|buy)|\bsell(s|ing)?\b.{0,25}\bstake\b|\btakeover\b|\bdemerg\w+",
    "management_change": r"\b(appoint\w*|resign\w*|steps? down|quits?|sacked|ousted)\b|\bnew (CEO|CFO|MD|chairman|chief)\b|\bnames?\b.{0,25}\b(CEO|CFO|MD|chairman|chief)\b",
    "order_contract": r"\b(bags?|wins?|secures?|receives?|gets?)\b.{0,40}\b(orders?|contracts?|projects?)\b",
    "fund_raising": r"\brais(e|es|ed|ing)\b.{0,25}(\bRs\b|\$|\bfunds?\b|\bcapital\b|\bcrore\b)|\bQIP\b|\brights issue\b|\bNCDs?\b|\bbond (issue|sale)\b|\bIPO\b",
    "corporate_action": r"\bdividend\b|\bbuy-?back\b|\bbonus (issue|share)|\bstock split\b",
    "regulatory_legal": r"\b(SEBI|CCI|USFDA|FDA|court|tribunal|NCLT|CBI|probe|penalty|fined?|ban(s|ned)?|raids?|lawsuit|show[- ]cause|observations?)\b",
    "broker_view": r"\b(upgrades?|downgrades?|target price|overweight|underweight|outperform|underperform)\b|\b(buy|sell|hold|accumulate)\b.{0,40}\btarget\b|^(buy|sell|hold|accumulate)\b",
    "expansion_partnership": r"\b(launch\w*|partners?(hip)?|tie[- ]?up|joint venture|JV|MoU|expands?|expansion|new plant|sets? up|inks?)\b",
}
EVENT_RES = {k: re.compile(v, re.I) for k, v in EVENT_RULES.items()}

_MOVE = (r"(gain(s|ed)?|fall(s|en)?|fell|surg\w+|slump\w*|jump\w*|rall(y|ies|ied)|plung\w+|soar\w*|"
         r"tank\w*|crash\w*|ris(e|es|ing)|rose|drop(s|ped)?|zoom\w*|slid(e|es)?|climb\w*|up|down|"
         r"(high|low)(er)?)")
_SHARE_MOVE = re.compile(
    rf"\b(shares?|stocks?|scrip)\b.{{0,50}}\b{_MOVE}\b|\b{_MOVE}\b.{{0,30}}\b(shares?|stocks?)\b"
    r"|\b(52[- ]week|record|new) (high|low)\b|\btop (gainers?|losers?)\b|\bstocks? in (focus|news)\b"
    r"|\b(market now|buzzing stocks?)\b", re.I)
_PCT_MOVE = re.compile(rf"\b{_MOVE}\b\s*(by |over |nearly |about |up to )?\d+(\.\d+)?\s?(%|pc\b|per ?cent)", re.I)
_BUSINESS = re.compile(r"\b(profit|loss|sales|revenues?|income|output|production|margins?|volumes?|"
                       r"deposits?|loans?|exports?|NII|PAT|stake|dividend|despatches|offtake)\b", re.I)


# Index commentary and stock lists: they describe the market, not one company's news.
_MARKET_WRAP = re.compile(
    r"\b(sensex|nifty(50)?)\b|\b(opening|closing) bell\b|\bmarket (live|wrap|update)s?\b"
    r"|\bin focus today\b|\bbull'?s eye\b|^live\b|\bstocks to (watch|buy)\b", re.I)
_MOVE_BECAUSE = re.compile(r"\b(gains|falls|surges|jumps|slumps|plunges|rallies|tanks|soars|dips|"
                           r"drops|rises) (on|after|as)\b", re.I)


def extract_events(text: str) -> list[str]:
    return [k for k, rx in EVENT_RES.items() if rx.search(text)]


def is_price_reaction(text: str) -> bool:
    """True when the headline reports a share-price move (an effect, not a cause)."""
    if _SHARE_MOVE.search(text):
        return True
    if _MOVE_BECAUSE.search(text) and not _BUSINESS.search(text):
        return True
    return bool(_PCT_MOVE.search(text)) and not _BUSINESS.search(text)


def is_market_wrap(text: str) -> bool:
    return bool(_MARKET_WRAP.search(text))
