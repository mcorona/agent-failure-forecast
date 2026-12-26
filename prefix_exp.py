"""How early can failures be predicted? Macro AUROC from the first k% of each trace.

TF-IDF + one-vs-rest LogisticRegression, 5-fold CV. The folds are the same for
every k, and traces with identical text always share a fold. The "config" row is
a control that sees only the configuration name (framework, benchmark, model):
a prefix is informative about the trace itself only where it beats that row.
"""

import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

from load import FAILURE_MODES, OUTPUT

PERCENTS = (10, 25, 50, 100)
SEED = 0
SCORES = OUTPUT.with_name("prefix_auroc.json")


def prefix(text, percent):
    return text[: len(text) * percent // 100]


def targets(labels):
    """Return a traces x failure modes matrix of 0 and 1."""
    unknown = {code for row in labels for code in row} - set(FAILURE_MODES)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    return np.array([[int(code in row) for code in FAILURE_MODES] for row in labels])


def categories(y):
    """Collapse the 14 modes into the 3 MAST categories (1.x, 2.x, 3.x)."""
    groups = np.array([code[0] for code in FAILURE_MODES])
    return np.column_stack([y[:, groups == g].max(axis=1) for g in "123"])


def make_folds(texts, y):
    """Group by text and stratify by each trace's rarest label (-1 when it has none)."""
    by_rarity = np.argsort(y.sum(axis=0))
    ranked = y[:, by_rarity]
    rarest = np.where(ranked.any(axis=1), ranked.argmax(axis=1), -1)
    _, groups = np.unique(np.array(texts, dtype=object), return_inverse=True)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(texts, rarest, groups))


def fit_predict(texts, y, train, test):
    """Return the test traces x labels matrix of predicted probabilities."""
    model = make_pipeline(
        TfidfVectorizer(sublinear_tf=True, min_df=2, max_features=50_000),
        OneVsRestClassifier(LogisticRegression(max_iter=1000)),
    )
    model.fit([texts[i] for i in train], y[train])
    return model.predict_proba([texts[i] for i in test])


def fold_auroc(texts, y, train, test):
    return roc_auc_score(y[test], fit_predict(texts, y, train, test), average="macro")


def evaluate(texts, y, splits):
    """Return the macro AUROC of each fold."""
    jobs = (delayed(fold_auroc)(texts, y, train, test) for train, test in splits)
    return np.array(Parallel(n_jobs=len(splits))(jobs))


def summary(scores):
    return f"{scores.mean():.3f} ± {scores.std(ddof=1):.3f}"


def load_experiment():
    """Return the trace ids, the model inputs by name ("10%", ... "config") and the targets."""
    with OUTPUT.open(encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    ids = [row["id"] for row in rows]
    inputs = {f"{k}%": [prefix(row["text"], k) for row in rows] for k in PERCENTS}
    inputs["config"] = [trace_id.rsplit(":", 1)[0] for trace_id in ids]
    return ids, inputs, targets([row["labels"] for row in rows])


def main():
    ids, inputs, modes = load_experiment()
    splits = make_folds(inputs["100%"], modes)

    print(f"{len(ids)} traces, 5 folds, macro AUROC (mean ± std over folds)")
    print(f"{'k':<8}{'14 modes':<16}{'3 categories':<16}")
    results = {}
    for name, values in inputs.items():
        by_mode = evaluate(values, modes, splits)
        by_category = evaluate(values, categories(modes), splits)
        print(f"{name:<8}{summary(by_mode):<16}{summary(by_category):<16}", flush=True)
        results[name] = {"modes": by_mode.tolist(), "categories": by_category.tolist()}
    SCORES.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
