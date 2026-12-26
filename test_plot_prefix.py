import unittest

import plot_prefix

SCORES = {
    "10%": {"modes": [0.6, 0.7, 0.8]},
    "100%": {"modes": [0.8, 0.85, 0.9]},
    "config": {"modes": [0.5, 0.7]},
}


class DrawTest(unittest.TestCase):
    def setUp(self):
        self.ax = plot_prefix.draw(SCORES).axes[0]

    def test_plots_mean_auroc_against_percent_observed(self):
        points = self.ax.containers[0].lines[0].get_xydata().round(3).tolist()
        self.assertEqual(points, [[10, 0.7], [100, 0.85]])

    def test_error_bars_span_one_sample_standard_deviation(self):
        (bars,) = self.ax.containers[0].lines[2]
        self.assertEqual(bars.get_segments()[0].round(3).tolist(), [[10, 0.6], [10, 0.8]])

    def test_control_is_a_horizontal_reference_line(self):
        heights = [
            round(line.get_ydata()[0], 3)
            for line in self.ax.lines
            if len(line.get_ydata()) == 2 and line.get_ydata()[0] == line.get_ydata()[1]
        ]
        self.assertEqual(heights, [0.6])

    def test_labels_both_axes(self):
        self.assertIn("%", self.ax.get_xlabel())
        self.assertIn("AUROC", self.ax.get_ylabel())


if __name__ == "__main__":
    unittest.main()
