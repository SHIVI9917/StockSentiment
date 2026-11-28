"""Step 2: train and honestly evaluate the 3-class headline sentiment model (SEntFiN)."""
import json
import re

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from config import MODELS, OUT, RAW, REPORTS, SEED
from nlp import clean

LABELS = ["negative", "neutral", "positive"]
PAIR = re.compile(r"""(['"])(.+?)\1: '(positive|negative|neutral)'""")


def load_sentfin():
    raw = pd.read_csv(RAW / "sentfin" / "SEntFiN.csv")
    # The annotation column is a dict-like string with unescaped apostrophes, so use a regex.
    pairs = raw.Decisions.map(lambda s: [(m[1], m[2]) for m in PAIR.findall(s)])
    raw["entities"] = pairs.map(lambda p: [e for e, _ in p])
    raw["labels"] = pairs.map(lambda p: {l for _, l in p})
    stats = {"rows": len(raw), "unparsed": int((pairs.map(len) == 0).sum()),
             "mixed_sentiment_dropped": int((raw.labels.map(len) > 1).sum())}
    df = raw[raw.labels.map(len) == 1].copy()
    df["label"] = df.labels.map(lambda s: next(iter(s)))
    df["text"] = df.Title.map(clean)
    before = len(df)
    df = df.drop_duplicates(subset="text")
    stats["duplicates_dropped"] = before - len(df)

    def template(row):
        # "Infosys Q2 net up 12%" and "Wipro Q3 net up 9%" share one template -> same group
        t = row.text
        for e in sorted(row.entities, key=len, reverse=True):
            t = t.replace(e, "company")
        return re.sub(r"\d+(\.\d+)?", "0", t.lower())

    df["group"] = df.apply(template, axis=1)
    df["masked"] = df.apply(lambda r: _mask(r.text, r.entities), axis=1)
    stats.update(used=len(df), templates=int(df.group.nunique()),
                 class_counts=df.label.value_counts().to_dict())
    return df.reset_index(drop=True), stats


def _mask(text, entities):
    for e in sorted(entities, key=len, reverse=True):
        text = text.replace(e, "company")
    return text


def word_tfidf():
    # keep stop words: "up", "down", "not" carry the sentiment
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                           token_pattern=r"(?u)\b\w+\b|%")


def features(chars=True):
    parts = [("word", word_tfidf())]
    if chars:
        parts.append(("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                              min_df=3, sublinear_tf=True)))
    return FeatureUnion(parts)


def vader_predict(texts):
    va = SentimentIntensityAnalyzer()
    out = []
    for t in texts:
        c = va.polarity_scores(t)["compound"]
        out.append("positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral")
    return np.array(out)


def ece(proba, y_true, classes, bins=10):
    """Expected calibration error: gap between stated confidence and actual accuracy."""
    conf, pred = proba.max(1), classes[proba.argmax(1)]
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    rows, total = [], 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            acc, c = (pred[m] == y_true[m]).mean(), conf[m].mean()
            total += m.mean() * abs(acc - c)
            rows.append((c, acc, int(m.sum())))
    return total, rows


def main():
    df, stats = load_sentfin()
    y = df.label.to_numpy()
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    tr, te = next(outer.split(df, y, df.group))
    train, test = df.iloc[tr], df.iloc[te]
    assert not set(train.group) & set(test.group), "template leakage"
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
              .split(train, train.label, train.group))

    def cv_f1(model, col="masked"):
        s = cross_val_score(model, train[col], train.label, cv=cv, scoring="f1_macro", n_jobs=-1)
        return s.mean(), s.std()

    # ---- model comparison: cross-validation on the training split only ----
    grids = {
        "naive_bayes": (Pipeline([("x", features()), ("m", MultinomialNB())]),
                        {"m__alpha": [0.1, 0.3, 1.0]}),
        "logistic_regression": (Pipeline([("x", features()), ("m", LogisticRegression(
            max_iter=3000, class_weight="balanced"))]), {"m__C": [0.5, 1, 2, 4, 8]}),
        "linear_svm": (Pipeline([("x", features()), ("m", LinearSVC(class_weight="balanced"))]),
                       {"m__C": [0.1, 0.25, 0.5, 1]}),
    }
    results, fitted = [], {}
    for name, base in [("majority_class", DummyClassifier(strategy="most_frequent"))]:
        m, s = cv_f1(Pipeline([("x", word_tfidf()), ("m", base)]))
        results.append({"model": name, "cv_macro_f1": m, "cv_std": s, "params": ""})
        fitted[name] = Pipeline([("x", word_tfidf()), ("m", base)]).fit(train.masked, train.label)
    vcv = [f1_score(train.label.iloc[v], vader_predict(train.text.iloc[v]), average="macro")
           for _, v in cv]
    results.append({"model": "vader_lexicon", "cv_macro_f1": np.mean(vcv),
                    "cv_std": np.std(vcv), "params": "general-purpose, no training"})
    for name, (pipe, grid) in grids.items():
        g = GridSearchCV(pipe, grid, cv=cv, scoring="f1_macro", n_jobs=-1).fit(
            train.masked, train.label)
        i = g.best_index_
        results.append({"model": name, "cv_macro_f1": g.best_score_,
                        "cv_std": g.cv_results_["std_test_score"][i],
                        "params": json.dumps(g.best_params_)})
        fitted[name] = g.best_estimator_
        print(f"{name:22s} CV macro-F1 {g.best_score_:.4f}  {g.best_params_}")
    res = pd.DataFrame(results)

    # Selection rule fixed in advance: keep logistic regression (probabilities + readable
    # coefficients) unless another model beats it by more than 0.01 on CV macro-F1.
    best = res.loc[res.cv_macro_f1.idxmax()]
    lr_score = res.set_index("model").cv_macro_f1["logistic_regression"]
    chosen = best.model if best.cv_macro_f1 - lr_score > 0.01 else "logistic_regression"
    model = fitted[chosen]
    if not hasattr(model, "predict_proba"):
        model = CalibratedClassifierCV(model, cv=cv).fit(train.masked, train.label)

    # ---- probability calibration ----
    # The raw logistic regression is under-confident (class weighting + L2). Temperature
    # scaling learns ONE number on out-of-fold training predictions; it changes the
    # confidence values but not which class wins.
    raw_model = model
    if chosen == "logistic_regression":
        model = CalibratedClassifierCV(clone(raw_model), method="temperature", cv=cv,
                                       ensemble=False).fit(train.masked, train.label)

    # ---- one-off evaluation on the untouched test split ----
    res["test_macro_f1"] = [
        f1_score(test.label, vader_predict(test.text) if n == "vader_lexicon"
                 else fitted[n].predict(test.masked), average="macro") for n in res.model]
    res["test_accuracy"] = [
        accuracy_score(test.label, vader_predict(test.text) if n == "vader_lexicon"
                       else fitted[n].predict(test.masked)) for n in res.model]
    res.to_csv(REPORTS / "model_comparison.csv", index=False)

    pred, proba = model.predict(test.masked), model.predict_proba(test.masked)
    rng = np.random.default_rng(SEED)
    yt = test.label.to_numpy()
    boot = [f1_score(yt[i], pred[i], average="macro")
            for i in (rng.integers(0, len(yt), len(yt)) for _ in range(1000))]
    cal_error, cal_rows = ece(proba, yt, model.classes_)
    raw_error, _ = ece(raw_model.predict_proba(test.masked), yt, raw_model.classes_)

    # ---- ablations: what does each design choice buy? (all on the CV folds) ----
    C = fitted["logistic_regression"].named_steps["m"].C
    lr = lambda chars=True, cw="balanced": Pipeline([("x", features(chars)), (
        "m", LogisticRegression(C=C, max_iter=3000, class_weight=cw))])
    train_nonum = train.masked.str.replace(r"\d+(\.\d+)?", "0", regex=True)
    ablation = [("final: word + char n-grams, company names masked", *cv_f1(lr())),
                ("word n-grams only", *cv_f1(lr(False))),
                ("company names NOT masked", *cv_f1(lr(), "text")),
                ("no class weighting", *cv_f1(lr(cw=None))),
                ("numbers replaced by 0", *(lambda s: (s.mean(), s.std()))(cross_val_score(
                    lr(), train_nonum, train.label, cv=cv, scoring="f1_macro", n_jobs=-1)))]
    # leakage check: a plain random split lets near-identical headlines sit on both sides
    rnd = cross_val_score(lr(), df.masked, y, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    grp = cross_val_score(lr(), df.masked, y, groups=df.group, scoring="f1_macro", n_jobs=-1,
                          cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED))
    ablation += [("LEAKAGE CHECK all data, random folds", rnd.mean(), rnd.std()),
                 ("LEAKAGE CHECK all data, template-grouped folds", grp.mean(), grp.std())]
    pd.DataFrame(ablation, columns=["variant", "cv_macro_f1", "cv_std"]).to_csv(
        REPORTS / "ablations.csv", index=False)

    metrics = {
        "data": stats, "n_train": len(train), "n_test": len(test), "chosen_model": chosen,
        "test_accuracy": accuracy_score(yt, pred),
        "test_macro_f1": f1_score(yt, pred, average="macro"),
        "test_macro_f1_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "per_class": classification_report(yt, pred, output_dict=True),
        "confusion_matrix_order": LABELS,
        "confusion_matrix": confusion_matrix(yt, pred, labels=LABELS).tolist(),
        "expected_calibration_error": cal_error,
        "expected_calibration_error_before_scaling": raw_error,
    }
    (REPORTS / "sentiment_metrics.json").write_text(json.dumps(metrics, indent=2))

    ConfusionMatrixDisplay.from_predictions(yt, pred, labels=LABELS, cmap="Blues", colorbar=False)
    plt.title("Test confusion matrix"); plt.tight_layout()
    plt.savefig(REPORTS / "confusion_matrix.png", dpi=130); plt.close()
    c, a, _ = zip(*cal_rows)
    plt.figure(figsize=(4.5, 4)); plt.plot([0.3, 1], [0.3, 1], "k--", lw=1)
    plt.plot(c, a, "o-"); plt.xlabel("stated confidence"); plt.ylabel("actual accuracy")
    plt.title(f"Calibration (ECE = {cal_error:.3f})"); plt.tight_layout()
    plt.savefig(REPORTS / "calibration.png", dpi=130); plt.close()

    err = test[["text", "label"]].assign(predicted=pred, confidence=proba.max(1))
    err[err.label != err.predicted].sort_values("confidence", ascending=False).to_csv(
        REPORTS / "test_errors.csv", index=False)

    # Deployment model: same settings, refitted on all labelled data (metrics above are
    # from the train-split model, which is the honest estimate).
    final = clone(model).set_params(cv=5)
    final.fit(df.masked, df.label)
    joblib.dump(final, MODELS / "sentiment.joblib", compress=3)
    print(res.round(4).to_string(index=False))
    print(pd.DataFrame(ablation).round(4).to_string(index=False))
    print(json.dumps({k: metrics[k] for k in ("data", "n_train", "n_test", "chosen_model",
          "test_accuracy", "test_macro_f1", "test_macro_f1_ci95",
          "expected_calibration_error",
          "expected_calibration_error_before_scaling", "confusion_matrix")}, indent=1))


if __name__ == "__main__":
    main()
