"""CPU contract tests for the P2 encoding pilot."""

import math
import random
import unittest

import numpy as np
import torch

from diversity.followup.encode import check_gpu, normalize, pool, select_ids


class SelectIdsTests(unittest.TestCase):
    def test_selects_length_quantiles_in_order(self):
        # The sorted order is known by construction. Every length has three IDs,
        # and the word-count key takes precedence over the character-count key.
        ordered_rows = [
            {
                "id": f"sample-{word_count}-{word_length}-{tie}",
                "text": " ".join(["x" * word_length] * word_count),
            }
            for word_count in range(1, 5)
            for word_length in range(1, 12)
            for tie in range(3)
        ]
        shuffled_rows = ordered_rows.copy()
        random.Random(13).shuffle(shuffled_rows)
        expected = [
            ordered_rows[rank * (len(ordered_rows) - 1) // 99]["id"]
            for rank in range(100)
        ]

        actual = select_ids(shuffled_rows)

        self.assertIsInstance(actual, list)
        self.assertEqual(actual, expected)
        self.assertEqual(len(set(actual)), 100)

    def test_exactly_100_rows_keeps_every_id_in_order(self):
        ordered_ids = [f"sample-{index:03d}" for index in range(100)]
        rows = [{"id": row_id, "text": "same length"} for row_id in reversed(ordered_ids)]
        self.assertEqual(select_ids(rows), ordered_ids)

    def test_rejects_fewer_than_100_rows(self):
        rows = [{"id": f"sample-{index}", "text": "sample"} for index in range(99)]
        with self.assertRaises(ValueError):
            select_ids(rows)


class PoolTests(unittest.TestCase):
    def setUp(self):
        self.hidden = torch.tensor(
            [
                [[1, 2], [4, 8], [7, 14], [100, 200]],
                [[-100, 200], [-50, 80], [-3, 4], [5, -6]],
                [[3, -9], [99, 91], [88, 81], [77, 71]],
            ],
            dtype=torch.float32,
        )
        self.mask = torch.tensor([[1, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 0]])

    def test_pooling_against_scalar_reference(self):
        for kind in ("mean", "cls", "last"):
            with self.subTest(kind=kind):
                mask = self.mask.clone()
                if kind == "cls":
                    mask[1] = torch.tensor([1, 1, 0, 0])
                expected = []
                for tokens, flags in zip(self.hidden.tolist(), mask.tolist()):
                    valid_tokens = [token for token, flag in zip(tokens, flags) if flag]
                    if kind == "mean":
                        row = [
                            math.fsum(coordinates) / len(valid_tokens)
                            for coordinates in zip(*valid_tokens)
                        ]
                    elif kind == "cls":
                        row = tokens[0]
                    else:
                        row = valid_tokens[-1]
                    expected.append(row)

                actual = pool(self.hidden, mask, kind)
                self.assertEqual(actual.dtype, torch.float32)
                self.assertEqual(actual.device.type, "cpu")
                torch.testing.assert_close(
                    actual, torch.tensor(expected, dtype=torch.float32), rtol=0, atol=0
                )

    def test_cls_rejects_padding_at_first_position(self):
        with self.assertRaises(ValueError):
            pool(self.hidden, self.mask, "cls")

    def test_rejects_empty_mask_rows(self):
        mask = self.mask.clone()
        mask[1] = 0
        for kind in ("mean", "cls", "last"):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                pool(self.hidden, mask, kind)

    def test_rejects_invalid_inputs(self):
        cases = [
            ("unknown pooling", self.hidden, self.mask, "max"),
            ("mask shape mismatch", self.hidden, self.mask[:, :-1], "mean"),
            ("hidden rank mismatch", self.hidden[0], self.mask, "mean"),
        ]
        cases.extend(
            (str(dtype), self.hidden.to(dtype), self.mask, "mean")
            for dtype in (torch.float16, torch.bfloat16, torch.float64)
        )
        for label, hidden, mask, kind in cases:
            with self.subTest(case=label), self.assertRaises(ValueError):
                pool(hidden, mask, kind)


class NormalizeTests(unittest.TestCase):
    def test_normalizes_in_float64(self):
        values = np.array(
            [[3, -4, 0], [1, 1, 1], [3e30, 4e30, 0], [3e-30, 4e-30, 0]],
            dtype=np.float32,
        )
        expected = [
            [value / math.hypot(*row) for value in row]
            for row in values.tolist()
        ]

        actual = normalize(values)

        self.assertEqual(actual.dtype, np.dtype(np.float64))
        self.assertEqual(actual.shape, values.shape)
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
        np.testing.assert_allclose(
            [math.hypot(*row) for row in actual.tolist()], 1, rtol=0, atol=1e-14
        )

    def test_rejects_invalid_inputs(self):
        for values in (
            np.array([[1, 2], [0, 0]], dtype=np.float32),
            np.array([[1, np.nan]], dtype=np.float32),
            np.array([[1, np.inf]], dtype=np.float32),
            np.array([1, 2], dtype=np.float32),
            np.array([[1, 2]], dtype=np.float16),
            np.array([[1, 2]], dtype=np.float64),
        ):
            with self.subTest(values=values, dtype=values.dtype), self.assertRaises(ValueError):
                normalize(values)


class CheckGpuTests(unittest.TestCase):
    def test_accepts_nvidia_l4(self):
        check_gpu("NVIDIA L4")

    def test_rejects_other_device_names(self):
        for name in ("NVIDIA L40", "NVIDIA L40S", "NVIDIA A100-SXM4-40GB", "Tesla T4", "CPU", ""):
            with self.subTest(name=name), self.assertRaises(ValueError):
                check_gpu(name)


if __name__ == "__main__":
    unittest.main()
