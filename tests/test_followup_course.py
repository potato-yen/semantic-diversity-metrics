import math
from itertools import combinations

import numpy as np
import unittest

from diversity.followup import course, e9


class CourseTests(unittest.TestCase):
    def test_positions_preserves_sample_order_and_duplicates(self):
        index = {"first": 0, "second": 8, "third": 3}
        samples = [
            {"id": "third", "text": "a"},
            {"id": "first", "text": "b"},
            {"id": "third", "text": "a"},
            {"id": "second", "text": "c"},
        ]

        result = course.positions(samples, index)

        self.assertTrue(isinstance(result, list))
        self.assertTrue(result == [3, 0, 3, 8])

    def test_positions_empty_samples(self):
        self.assertTrue(course.positions([], {"present": 0}) == [])

    def test_positions_rejects_missing_id(self):
        for sample in [{'id': 'unknown'}, {'text': 'no ID'}]:
            with self.assertRaises(ValueError):
                course.positions([{"id": "present"}, sample], {"present": 0})

    def test_prefix_matches_scalar_normalization_without_mutating_input(self):
        for dimension in [1, 2, 4]:
            vectors = np.array(
                [[3, 4, 0, 12], [-5, 0, 12, 0], [2, -3, 6, 1]], dtype=np.float32
            )
            original = vectors.copy()
            expected = []
            for row in original.tolist():
                head = row[:dimension]
                length = math.hypot(*head)
                expected.append([value / length for value in head])

            result = e9.prefix(vectors, dimension)

            self.assertTrue(result.shape == (3, dimension))
            self.assertTrue(result.dtype == np.float64)
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(vectors, original)

    def test_prefix_rejects_out_of_range_dimension(self):
        for dimension in [-1, 0, 4]:
            with self.assertRaises(ValueError):
                e9.prefix(np.array([[1.0, 2.0, 3.0]]), dimension)

    def test_prefix_rejects_zero_or_nonfinite_truncated_row(self):
        for invalid in [0.0, math.nan, math.inf, -math.inf]:
            vectors = np.array([[1.0, 1.0], [invalid, 2.0]])

            with self.assertRaises(ValueError):
                e9.prefix(vectors, 1)

    def test_pairwise_two_unit_vectors(self):
        for right, expected in [([1.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([-1.0, 0.0], 2.0)]:
            vectors = np.array([[1.0, 0.0], right])

            self.assertAlmostEqual(e9.pairwise(vectors), expected, delta=1e-14)

    def test_pairwise_matches_scalar_mean_over_distinct_positions(self):
        vectors = np.array([[1.0, 0.0], [0.6, 0.8], [1.0, 0.0], [0.0, -1.0]])
        distances = []
        for left, right in combinations(vectors.tolist(), 2):
            cosine = math.fsum(a * b for a, b in zip(left, right))
            distances.append(1.0 - max(-1.0, min(1.0, cosine)))
        expected = math.fsum(distances) / len(distances)

        self.assertAlmostEqual(e9.pairwise(vectors), expected, delta=1e-14)
