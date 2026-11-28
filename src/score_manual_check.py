"""Score your hand labels.  Fill reports/manual_check.csv with y / n, then run this.

company_correct         is the headline really about / mentioning that company?
sentiment_correct       is the sentiment right FOR THAT COMPANY?
events_correct          are the tags right (including correctly empty)?
price_reaction_correct  is the True/False price-move flag right?
"""
import sys

import numpy as np
import pandas as pd

from config import REPORTS

# default: your labels. Pass reports/ai_check.csv to re-score the AI spot check.
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else REPORTS / "manual_check.csv")
for col in [c for c in d.columns if c.endswith("_correct") and c != "price_reaction_correct"] + [
        "price_reaction_correct"]:
    v = d[col].astype(str).str.strip().str.lower()
    v = v[v.isin(["y", "n"])]
    if v.empty:
        print(f"{col:24s} not labelled yet")
        continue
    p, n, z = (v == "y").mean(), len(v), 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)        # Wilson 95% interval
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    print(f"{col:24s} {p:.1%}  (n={n}, 95% CI {mid - half:.1%} to {mid + half:.1%})")
