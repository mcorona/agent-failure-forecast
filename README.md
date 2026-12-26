# agent-failure-forecast

How early can failures of multi-agent LLM systems be predicted from their traces?

This repository contains a small, reproducible baseline experiment. It truncates each execution
trace to its first 10%, 25%, 50%, or 100% of characters, trains a simple text classifier to
predict 14 kinds of failure, and measures how much the prediction improves as more of the trace
becomes visible.

![Macro AUROC by percentage of the trace observed](fig_auroc_vs_prefix.png)

## Key findings

**With this baseline, seeing more of the trace barely helps, and most of the predictive signal
comes from knowing which system produced the trace.**

| Input | Macro AUROC, 14 failure modes (mean ± SD, 5 folds) |
|---|---|
| First 10% of the trace | 0.827 ± 0.011 |
| First 25% of the trace | 0.831 ± 0.007 |
| First 50% of the trace | 0.835 ± 0.004 |
| Entire trace | 0.829 ± 0.004 |
| Control: configuration name only | 0.819 ± 0.006 |

- **The control nearly matches the text.** The name of the framework, the model, and the
  benchmark is enough to reach 0.819. Reading the trace adds only about 0.01.
- **The predictions barely transfer.** When a framework is held out of training, the mean AUROC
  drops to between 0.53 and 0.56, no better than the control (0.562). Chance is 0.5.

An AUROC of 0.83 from the first 10% of a trace is therefore not evidence of early failure
detection. See [RESULTS.md](RESULTS.md) for the full tables, the method, and the limitations.

## Data

The experiments use [`mcemri/MAST-Data`](https://huggingface.co/datasets/mcemri/MAST-Data):
execution traces from seven multi-agent frameworks, annotated with the 14 failure modes of the
Multi-Agent Systems Failure Taxonomy (MAST). The labels come from an LLM judge, not from people.

Of the 1,642 traces, 1,638 are used. The other four have no annotations. The dataset is not
included in this repository; `load.py` downloads it at a pinned revision.

## Method

- **Model:** TF-IDF features with one-vs-rest logistic regression.
- **Evaluation:** 5-fold cross-validation. Traces with identical text always share a fold, so no
  copy of a test trace appears in training.
- **Control:** the same model, given only the configuration name instead of the trace.
- **Transfer test:** train on six frameworks and evaluate on the seventh, for each framework.

## Reproduce the results

You need [uv](https://docs.astral.sh/uv/) and Python 3.13 or later.

```sh
uv sync --locked
uv run load.py            # download the dataset (about 200 MB) and write traces.jsonl
uv run prefix_exp.py      # AUROC by percentage of the trace observed
uv run plot_prefix.py     # draw the figure
uv run framework_exp.py   # evaluate on held-out frameworks
```

Run the tests with:

```sh
uv run python -m unittest
```

## Repository contents

| File | Purpose |
|---|---|
| `load.py` | Converts the dataset to `traces.jsonl`, with one `{id, text, labels}` object per line |
| `prefix_exp.py` | Runs the prefix experiment and writes `prefix_auroc.json` |
| `plot_prefix.py` | Draws `fig_auroc_vs_prefix.png` |
| `framework_exp.py` | Runs the held-out framework experiment and writes `framework_auroc.json` |
| `RESULTS.md` | Full results, method, and limitations |
| `test_*.py` | Unit tests |

## Citation

If you use the dataset, please cite its authors:

> Cemri, M., Pan, M. Z., Yang, S., et al. (2025). *Why Do Multi-Agent LLM Systems Fail?*
> Advances in Neural Information Processing Systems.

## License

The code in this repository is released under the [MIT License](LICENSE). The dataset is
distributed separately by its authors under CC BY 4.0.
