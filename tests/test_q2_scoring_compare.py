"""The q=2 scoring comparator rejects key and value errors (audit item Astra F4).

Only committed result tables are read; no vector and no blind snapshot is needed.
"""

import csv
import importlib.util
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs/followup/q2/results"
SPEC = importlib.util.spec_from_file_location(
    "q2_scoring_compare", ROOT / "docs/followup/verification/q2_scoring_compare.py")
compare = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare)


def table(name):
    with (RESULTS / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ComparatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sim, cls.params = table("simulations"), table("parameters")
        cls.replay, cls.primary = table("replay"), table("primary")

    def mutated(self, rows, index, **values):
        rows = deepcopy(rows)
        rows[index].update(values)
        return rows

    def test_official_tables_pass_against_themselves(self):
        self.assertTrue(compare.compare_simulations(self.sim, self.sim)["passed"])
        self.assertTrue(compare.compare_parameters(self.params, self.params)["passed"])
        self.assertTrue(compare.compare_replay(self.replay, self.replay)["passed"])
        self.assertTrue(compare.compare_primary(self.primary, self.primary)["passed"])

    def test_row_order_is_reported_but_does_not_fail(self):
        result = compare.compare_simulations(self.sim[::-1], self.sim)
        self.assertTrue(result["passed"])
        self.assertFalse(result["row_order_exact_match"])

    def test_astra_f4_cases_are_rejected(self):
        wrong = dict(self.sim[0], increased=str(int(self.sim[0]["increased"]) + 1),
                     decreased=str(int(self.sim[0]["decreased"]) - 1))
        duplicate = compare.compare_simulations(self.sim, [wrong] + self.sim)
        self.assertFalse(duplicate["passed"])
        self.assertEqual(duplicate["duplicate_key_count_official"], 1)
        self.assertFalse(compare.compare_simulations(self.sim, self.mutated(self.sim, 0, clean_q2="nan"))["passed"])

    def test_key_errors_are_rejected(self):
        extra = dict(self.sim[0], t="100")
        for name, official in (("missing row", self.sim[:-1]), ("extra row", self.sim + [extra]),
                               ("unreadable key", self.mutated(self.sim, 0, t="x")),
                               ("duplicate replaces a missing key", self.sim[:-1] + [self.sim[0]])):
            with self.subTest(name):
                self.assertFalse(compare.compare_simulations(self.sim, official)["passed"])
        self.assertFalse(compare.compare_replay(self.replay, self.replay + [self.replay[0]])["passed"])

    def test_invalid_values_are_rejected_even_when_both_sides_agree(self):
        first = self.sim[0]
        for name, values in (("Inf", {"clean_q2": "inf"}), ("counts not conserved", {"tied": str(int(first["tied"]) + 1)}),
                             ("negative count", {"tied": "-1", "decreased": str(int(first["decreased"]) + int(first["tied"]) + 1)}),
                             ("wrong draws", {"draws": "9999", "decreased": str(int(first["decreased"]) - 1)}),
                             ("q2 above n", {"clean_q2": "601"}), ("fractional count", {"tied": "0.5"})):
            rows = self.mutated(self.sim, 0, **values)
            with self.subTest(name):
                self.assertFalse(compare.compare_simulations(rows, rows)["passed"])

    def test_nonfinite_numbers_cannot_hide_inside_max(self):
        self.assertFalse(compare.compare_parameters(self.params, self.mutated(self.params, 0, d_w="nan"))["passed"])
        self.assertFalse(compare.compare_primary(self.primary, self.mutated(self.primary, 0, mean="nan"))["passed"])

    def test_planted_cases_are_all_detected(self):
        cases = compare.planted_key_and_value_errors(self.sim, self.sim, self.params, self.params)
        self.assertEqual(len(cases), 5)
        self.assertTrue(all(case["detected"] for case in cases.values()), cases)


if __name__ == "__main__":
    unittest.main()
