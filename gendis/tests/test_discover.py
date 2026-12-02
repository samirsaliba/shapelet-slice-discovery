import math
import unittest
from io import StringIO
from contextlib import redirect_stderr

import numpy as np
import pandas as pd
import torch

from gendis.discover import discover
from gendis.evaluation import summarize_jaccard_matrix, summarize_shapelet_distances
from gendis.individual import Shapelet, ShapeletIndividual
from gendis.mutation import add_shapelet, mask_shapelet
from gendis.shapelets_distances import calculate_shapelet_dist_matrix
from gendis.SubgroupSearch import SubgroupSearch
from gendis.__main__ import main


def _search():
    return SubgroupSearch(
        distance_function=SubgroupSearch.mean_shift,
        threshold_search_mode="percentile",
        sg_size_beta=0.5,
    )


class DiscoverTests(unittest.TestCase):
    def test_cut_shapelet_distance_is_zero_at_source_window(self):
        series = np.random.default_rng(0).normal(size=(6, 20)).astype(np.float32)
        row, start, length = 2, 5, 4
        shapelet = Shapelet(series[row, start : start + length].tolist(), index=row, start=start)
        distances, locations = calculate_shapelet_dist_matrix(
            torch.tensor(series), [shapelet], device="cpu", with_locations=True
        )
        self.assertAlmostEqual(float(distances[row, 0]), 0.0, places=5)
        self.assertEqual(locations[row, 0], start)

    def test_membership_requires_both_shapelets(self):
        distances = np.array(
            [
                [0.1, 0.2],
                [0.1, 5.0],
                [4.0, 0.2],
                [4.0, 5.0],
            ]
        )
        mask = _search().transform(distances, [1.0, 1.0])
        self.assertTrue(np.array_equal(mask, [True, False, False, False]))

    def test_evaluate_fitness_matches_mean_shift(self):
        mask = np.zeros(12, dtype=bool)
        mask[:4] = True
        y = np.where(mask, 10.0, 0.0)
        distances = np.where(mask, 0.0, 100.0).reshape(-1, 1)
        shapelet = Shapelet([0.0, 1.0], index=0, start=0)
        result = _search().evaluate(distances, y, [shapelet])
        expected = abs(y[mask].mean() - y.mean()) * (mask.sum() / len(y)) ** 0.5
        self.assertTrue(np.array_equal(result["subgroup"], mask))
        self.assertAlmostEqual(float(result["value"][0]), expected, places=6)

    def test_evaluate_empty_and(self):
        n = 12
        y = np.zeros(n)
        y[:3] = 10.0
        left = np.where(np.arange(n) < 3, 0.0, 100.0)
        right = np.where(np.arange(n) >= 8, 0.0, 100.0)
        shapelets = [
            Shapelet([0.0, 1.0], index=0, start=0),
            Shapelet([0.0, 1.0], index=1, start=1),
        ]
        result = _search().evaluate(np.column_stack([left, right]), y, shapelets)
        self.assertEqual(float(result["value"][0]), -1.0)
        self.assertTrue(result["valid"])
        self.assertTrue(np.array_equal(result["subgroup"], np.zeros(n, dtype=bool)))

    def test_discover_returns_subgroups_and_reproduces_masks(self):
        n, length = 20, 30
        rng = np.random.default_rng(1)
        X = rng.normal(size=(n, length))
        y = rng.normal(size=n)
        result = discover(X, y, k=2, population_size=4, iterations=2, seed=7)
        self.assertEqual(len(result.subgroups), 2)
        self.assertEqual(len(result.coverage), n)
        for individual in result.subgroups:
            self.assertTrue(math.isfinite(float(individual.fitness.values[0])))
            _, mask = result.extractor.transform(X, individual, individual.thresholds)
            self.assertTrue(np.array_equal(mask, individual.subgroup))
        again = discover(X, y, k=2, population_size=4, iterations=2, seed=7)
        self.assertEqual(len(again.subgroups), 2)
        self.assertEqual(len(again.coverage), n)

    def test_mask_shapelet_start_is_original_index(self):
        draws = iter((0, 3, 6))

        class Draws:
            def integers(self, *args):
                return next(draws)

        individual = [Shapelet(list(range(10)), index=0, start=10)]
        mask_shapelet(individual, min_len=2, np_random=Draws())
        self.assertEqual(individual[0].start, 13)

    def test_discover_recovers_planted_pattern(self):
        n, length = 16, 20
        planted = np.zeros(n, dtype=bool)
        planted[:4] = True
        window_start, window_end = 6, 12
        X = np.zeros((n, length))
        X[np.ix_(planted, np.arange(window_start, window_end))] = [
            0.0,
            5.0,
            -3.0,
            8.0,
            1.0,
            -4.0,
        ]
        y = np.where(planted, 100.0, 0.0)
        result = discover(
            X,
            y,
            k=2,
            population_size=16,
            iterations=4,
            min_len=0.15,
            max_len=0.4,
            seed=0,
        )
        best = result.best["shapelets"]
        self.assertTrue(np.array_equal(np.asarray(best.subgroup, dtype=bool), planted))
        self.assertTrue(
            any(
                shap.start < window_end and shap.start + len(shap) > window_start
                for shap in best
            )
        )

    def test_add_shapelet_on_empty_slice_does_not_raise(self):
        individual = ShapeletIndividual(
            [Shapelet([0.0, 1.0, 0.0], index=0, start=0)]
        )
        individual.subgroup = np.zeros(8, dtype=bool)
        X = np.ones((8, 20))
        added = add_shapelet(X, individual, min_len=2, max_len=5, np_random=np.random.default_rng(0))
        self.assertEqual(len(added), 2)

    def test_distance_summary_allows_empty_outside(self):
        frame = pd.DataFrame({"D_0": [1.0, 2.0, 3.0]})
        summary = summarize_shapelet_distances(frame, np.ones(3, dtype=bool))
        self.assertIsNone(summary["D_0"]["outside"])
        self.assertEqual(summary["D_0"]["subgroup"]["min"], 1.0)

    def test_jaccard_summary_allows_one_slice(self):
        summary = summarize_jaccard_matrix(pd.DataFrame([[1.0]]))
        self.assertEqual(summary, {"mean": None, "std": None, "min": None})

    def test_second_fit_accepts_a_shorter_series_count(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(12, 30))
        y = rng.normal(size=12)
        result = discover(X, y, k=2, population_size=4, iterations=1, seed=1)
        result.extractor.fit(rng.normal(size=(7, 30)), rng.normal(size=7))
        self.assertEqual(len(result.extractor.top_k.coverage), 7)

    def test_equal_length_fractions_are_rejected(self):
        X = np.ones((8, 20))
        y = np.zeros(8)
        with self.assertRaises(ValueError) as caught:
            discover(X, y, min_len=0.25, max_len=0.25, population_size=2, iterations=1, k=1)
        self.assertIn("series length 20", str(caught.exception))

    def test_example_rejects_search_flags(self):
        with redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main(["--example", "--k", "1"])
        self.assertEqual(caught.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
