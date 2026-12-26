"""Do the predictions transfer to a framework that the model has never seen?

Same model and inputs as prefix_exp.py, but each framework is held out in turn.
AUROC is measured inside the held-out framework, so recognizing the framework
does not help. A mode counts only with MIN_CLASS positives and negatives there.
"""

import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from load import FAILURE_MODES
from prefix_exp import SCORES, fit_predict, load_experiment, summary

MIN_CLASS = 10
FRAMEWORK_SCORES = SCORES.with_name("framework_auroc.json")
FRAMEWORKS = {
    "AG2": "AG2",
    "AppWorld": "AppWorld",
    "ChatDev": "ChatDev",
    "HyperAgent": "HyperAgent",
    "Magentic": "Magentic",
    "MagenticOne": "Magentic",
    "MetaGPT": "MetaGPT",
    "OpenManus": "OpenManus",
}


def framework(trace_id):
    name = trace_id.split("_", 1)[0]
    if name not in FRAMEWORKS:
        raise ValueError(f"unknown framework: {trace_id}")
    return FRAMEWORKS[name]


def hold_out(names):
    """Return {framework: (train, test)}, where test is all of that framework."""
    names = np.array(names)
    return {
        str(name): (np.flatnonzero(names != name), np.flatnonzero(names == name))
        for name in np.unique(names)
    }


def mode_aurocs(y, scores):
    """Return {mode index: AUROC} for the modes with enough traces of each class."""
    positives = y.sum(axis=0)
    enough = np.minimum(positives, len(y) - positives) >= MIN_CLASS
    return {int(j): float(roc_auc_score(y[:, j], scores[:, j])) for j in np.flatnonzero(enough)}


def held_out_aurocs(texts, y, splits):
    """Return {framework: {failure mode: AUROC}}, each from a model that never saw it."""
    jobs = (delayed(fit_predict)(texts, y, train, test) for train, test in splits.values())
    predicted = Parallel(n_jobs=len(splits))(jobs)
    return {
        name: {FAILURE_MODES[j]: a for j, a in mode_aurocs(y[test], scores).items()}
        for (name, (_, test)), scores in zip(splits.items(), predicted, strict=True)
    }


def config_words(name):
    """Split a configuration name, so that a shared LLM or benchmark can transfer."""
    return name.replace("_", " ").replace("-", " ")


def main():
    ids, inputs, y = load_experiment()
    inputs["config"] = [config_words(name) for name in inputs["config"]]
    splits = hold_out([framework(trace_id) for trace_id in ids])

    results = {}
    print("mean AUROC inside the held-out framework")
    print(f"{'input':<8}" + "".join(f"{name:<12}" for name in splits) + "mean ± std")
    for name, values in inputs.items():
        results[name] = held_out_aurocs(values, y, splits)
        means = np.array([np.mean(list(a.values())) for a in results[name].values()])
        cells = "".join(f"{mean:<12.3f}" for mean in means)
        print(f"{name:<8}{cells}{summary(means)}", flush=True)
    print("modes   " + "".join(f"{len(a):<12}" for a in results["config"].values()))
    print("traces  " + "".join(f"{len(test):<12}" for _, test in splits.values()))
    FRAMEWORK_SCORES.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
