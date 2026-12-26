import unittest

import numpy as np

import framework_exp


class FrameworkTest(unittest.TestCase):
    def test_reads_the_framework_from_the_trace_id(self):
        self.assertEqual(framework_exp.framework("ChatDev_ProgramDev-v2_Qwen:3"), "ChatDev")

    def test_both_spellings_of_magentic_are_one_framework(self):
        names = {framework_exp.framework(i) for i in ("Magentic_One_GPT4o:0", "MagenticOne_GAIA_GPT4o:0")}
        self.assertEqual(names, {"Magentic"})

    def test_rejects_unknown_framework(self):
        with self.assertRaisesRegex(ValueError, "Other_X"):
            framework_exp.framework("Other_X:0")


class HoldOutTest(unittest.TestCase):
    def test_trains_on_the_other_frameworks_only(self):
        splits = framework_exp.hold_out(["A", "B", "A", "C"])
        self.assertEqual(
            {name: (train.tolist(), test.tolist()) for name, (train, test) in splits.items()},
            {"A": ([1, 3], [0, 2]), "B": ([0, 2, 3], [1]), "C": ([0, 1, 2], [3])},
        )


class ConfigWordsTest(unittest.TestCase):
    def test_separates_the_parts_that_frameworks_share(self):
        self.assertEqual(
            framework_exp.config_words("ChatDev_ProgramDev-v2_Qwen"), "ChatDev ProgramDev v2 Qwen"
        )


class HeldOutAurocsTest(unittest.TestCase):
    def test_learns_from_the_other_frameworks_and_scores_the_held_out_one(self):
        y = np.tile(np.eye(2, dtype=int), (20, 7))
        texts = [f"run{i} " + ("broken" if row[0] else "fine") for i, row in enumerate(y)]
        inverted = ["fine" if "broken" in t else "broken" for t in texts]
        splits = framework_exp.hold_out(["A"] * 40 + ["B"] * 40 + ["C"] * 40)
        aurocs = framework_exp.held_out_aurocs(
            texts + texts + inverted, np.vstack([y, y, y]), {"C": splits["C"]}
        )
        self.assertEqual(aurocs["C"], dict.fromkeys(framework_exp.FAILURE_MODES, 0.0))


class ModeAurocsTest(unittest.TestCase):
    def test_scores_only_modes_with_ten_of_each_class(self):
        enough = [1] * 10 + [0] * 11
        few_positives = [1] * 9 + [0] * 12
        few_negatives = [1] * 12 + [0] * 9
        y = np.column_stack([enough, few_positives, few_negatives, enough])
        scores = np.column_stack([np.arange(21, 0, -1)] * 3 + [np.arange(21)])
        self.assertEqual(framework_exp.mode_aurocs(y, scores), {0: 1.0, 3: 0.0})


if __name__ == "__main__":
    unittest.main()
