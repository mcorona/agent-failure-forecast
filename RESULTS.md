# AUROC by percentage of the trace observed

![Macro AUROC by percentage of the trace observed](fig_auroc_vs_prefix.png)

Macro AUROC, mean ± sample standard deviation across the 5 folds:

| Input | 14 failure modes | 3 MAST categories |
|---|---|---|
| 10% | 0.827 ± 0.011 | 0.827 ± 0.010 |
| 25% | 0.831 ± 0.007 | 0.837 ± 0.010 |
| 50% | 0.835 ± 0.004 | 0.834 ± 0.016 |
| 100% | 0.829 ± 0.004 | 0.828 ± 0.018 |
| Control: configuration name only | 0.819 ± 0.006 | 0.816 ± 0.010 |

## Interpretation

- **Seeing more of the trace barely helps.** Between 10% and 100%, the AUROC for the 14 modes
  moves by less than 0.01.
- **This does not show that failures can be predicted from the first 10% of a trace.** Knowing
  only the framework, the model, and the benchmark already gives 0.819. The text adds between
  0.007 and 0.016 on average (14 modes).
- **Within a single configuration, the signal is weak.** The mean AUROC is 0.590, 0.595, 0.598,
  and 0.594 for 10%, 25%, 50%, and 100%. This is an exploratory analysis that `prefix_exp.py`
  does not produce: pooled out-of-fold predictions, averaged with equal weight over the 115
  configuration-mode pairs that have at least 10 positives and 10 negatives.

## Does it transfer to an unseen framework?

`framework_exp.py` trains on six frameworks and evaluates on the seventh. AUROC is measured
inside the held-out framework, so recognizing the framework does not help.

| Input | AG2 | AppWorld | ChatDev | HyperAgent | Magentic | MetaGPT | OpenManus | Mean ± SD |
|---|---|---|---|---|---|---|---|---|
| 10% | 0.585 | 0.567 | 0.619 | 0.656 | 0.448 | 0.579 | 0.486 | 0.563 ± 0.073 |
| 25% | 0.559 | 0.468 | 0.562 | 0.553 | 0.535 | 0.582 | 0.462 | 0.532 ± 0.047 |
| 50% | 0.532 | 0.539 | 0.513 | 0.612 | 0.608 | 0.585 | 0.478 | 0.552 ± 0.051 |
| 100% | 0.542 | 0.456 | 0.535 | 0.619 | 0.594 | 0.487 | 0.481 | 0.531 ± 0.060 |
| Control | 0.512 | 0.500 | 0.753 | 0.500 | 0.500 | 0.672 | 0.500 | 0.562 ± 0.105 |
| Modes evaluated | 11 | 4 | 13 | 6 | 12 | 13 | 3 | |
| Traces | 597 | 30 | 326 | 30 | 195 | 430 | 30 | |

- **It barely transfers.** The AUROC drops from about 0.83 to between 0.53 and 0.56, which on
  average is no better than the control.
- **On ChatDev and MetaGPT, the control beats the text.** Knowing which LLM was used predicts
  more than reading the trace. For frameworks with a single LLM, the control is 0.5 by
  construction.
- **Within a single configuration**, the AUROC stays between 0.51 and 0.53 (an exploratory
  analysis that the script does not produce).
- Only modes with at least 10 positives and 10 negatives in the held-out framework count, so
  each column averages a different set of modes and is not directly comparable to the table
  above. AppWorld, HyperAgent, and OpenManus have 30 traces each, so their values are very noisy.
- The control splits the configuration name into words so that a shared LLM can transfer. The
  AUROC for each mode is in `framework_auroc.json`.

These results hold for TF-IDF with logistic regression. They do not rule out that another kind
of model could find a signal that does transfer.

## Method

- Data: 1,638 traces from `mcemri/MAST-Data` (revision pinned in `load.py`).
- Prefix: the first k% of the characters in each trace.
- Model: word-level TF-IDF (`sublinear_tf`, `min_df=2`, at most 50,000 terms), fitted only on
  the training split of each fold, and one-vs-rest `LogisticRegression` with `C=1`.
- Folds: the same for every row of the first table. Traces with identical text always share a
  fold, and folds are stratified by the rarest label of each trace.
- The figure shows the 14 modes. The values for each fold are in `prefix_auroc.json`.

## Limitations

- The labels were assigned by an LLM, not by people.
- Mode `2.4` has 24 positives, 4 or 5 per fold, so its AUROC is unstable, and it carries 1/14
  of the weight in the average.
- The k% is computed from the final length of the trace, which is not known in advance in
  production.
- The standard deviation across folds is not a confidence interval, because the folds share
  training data.

## Reproduce

```sh
uv sync --locked
uv run load.py
uv run prefix_exp.py
uv run plot_prefix.py
uv run framework_exp.py
```
