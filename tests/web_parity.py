"""Check that the browser code in docs/ gives the same answers as Python.

Run from the project folder:   python tests/web_parity.py      (needs Node.js)
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import nlp  # noqa: E402
from config import MODELS, OUT  # noqa: E402

headlines = pd.read_csv(OUT / "news_company.csv.gz").headline.drop_duplicates().tolist()
headlines += ["", "Zzz", "Reserve Bank of India holds rates", "Infosys’s net profit up 5%",
              "TCS wins order; shares up 3%", "टाटा Tata Steel gains",
              "Dr. Reddy's & L&T-led M&M ₹500 crore", "﻿SBI offers loans﻿"]
linker, model = nlp.CompanyLinker(), joblib.load(MODELS / "sentiment.joblib")
cleaned = [nlp.clean(h) for h in headlines]
proba = model.predict_proba([linker.mask(t) for t in cleaned])
cases = [{"headline": raw, "proba": p.tolist(), "label": model.classes_[p.argmax()],
          "companies": [s for s, _, _ in linker.find(t)], "events": nlp.extract_events(t),
          "price": nlp.is_price_reaction(t), "wrap": nlp.is_market_wrap(t)}
         for raw, t, p in zip(headlines, cleaned, proba)]
with tempfile.TemporaryDirectory() as tmp:
    expected = Path(tmp) / "expected.json"
    expected.write_text(json.dumps(cases), encoding="utf-8")
    sys.exit(subprocess.run(["node", str(ROOT / "tests" / "web_parity.js"), str(expected)]).returncode)
