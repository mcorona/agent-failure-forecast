import unittest

import numpy as np

import prefix_exp
from load import FAILURE_MODES


def synthetic(n=200):
    """Traces whose only signal, one word per failure mode, sits in the second half."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(n, len(FAILURE_MODES)))
    texts = [
        f"start{i} " + "filler " * 60 + " ".join(f"signal{j}" for j in np.flatnonzero(row))
        for i, row in enumerate(y)
    ]
    return texts, y


class PrefixTest(unittest.TestCase):
    def test_keeps_the_first_k_percent_of_characters(self):
        self.assertEqual(prefix_exp.prefix("abcdefghij", 25), "ab")
        self.assertEqual(prefix_exp.prefix("abcdefghij", 100), "abcdefghij")


class TargetsTest(unittest.TestCase):
    def test_marks_each_failure_mode(self):
        y = prefix_exp.targets([["1.1", "3.3"], []])
        self.assertEqual(y.tolist(), [[1] + [0] * 12 + [1], [0] * 14])

    def test_rejects_unknown_label(self):
        with self.assertRaisesRegex(ValueError, "9.9"):
            prefix_exp.targets([["1.1", "9.9"]])

    def test_category_is_positive_when_any_of_its_modes_is(self):
        y = prefix_exp.targets([["1.2", "1.5"], ["2.6"], ["3.1"], []])
        self.assertEqual(
            prefix_exp.categories(y).tolist(), [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]
        )


class FoldsTest(unittest.TestCase):
    def test_identical_texts_stay_together_and_every_trace_is_tested_once(self):
        texts, y = synthetic(100)
        texts, y = texts + texts[:40], np.vstack([y, 1 - y[:40]])
        splits = prefix_exp.make_folds(texts, y)
        self.assertEqual(len(splits), 5)
        for train, test in splits:
            self.assertFalse({texts[i] for i in train} & {texts[i] for i in test})
        self.assertEqual(sorted(np.concatenate([t for _, t in splits])), list(range(140)))

    def test_rare_label_reaches_every_fold(self):
        texts, y = synthetic(200)
        y[:, 8] = 0
        y[:10, 8] = 1
        for _, test in prefix_exp.make_folds(texts, y):
            self.assertEqual(y[test, 8].sum(), 2)

    def test_traces_without_failures_do_not_dilute_the_rare_labels(self):
        y = np.ones((115, len(FAILURE_MODES)), dtype=int)
        y[:, [7, 8]] = 0
        y[:65] = 0
        y[:5, 8] = 1
        y[5:15, 7] = 1
        for _, test in prefix_exp.make_folds([f"t{i}" for i in range(115)], y):
            self.assertEqual((y[test, 8].sum(), y[test, 7].sum()), (1, 2))


class EvaluateTest(unittest.TestCase):
    def test_auroc_rises_only_when_the_prefix_reaches_the_signal(self):
        texts, y = synthetic()
        splits = prefix_exp.make_folds(texts, y)
        early = prefix_exp.evaluate([prefix_exp.prefix(t, 10) for t in texts], y, splits)
        full = prefix_exp.evaluate(texts, y, splits)
        self.assertEqual(full.shape, (5,))
        self.assertLess(abs(early.mean() - 0.5), 0.1)
        self.assertGreater(full.min(), 0.9)


class SummaryTest(unittest.TestCase):
    def test_reports_mean_and_sample_standard_deviation(self):
        self.assertEqual(prefix_exp.summary(np.array([0.5, 0.7])), "0.600 ± 0.141")


if __name__ == "__main__":
    unittest.main()
