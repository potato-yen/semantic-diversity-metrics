import unittest
from collections import Counter

from diversity.followup import wos


class WosTests(unittest.TestCase):
    def test_normalization_first_occurrence_and_token_boundary(self):
        texts = [" Alpha\tBeta ", "alpha beta", "Gamma", "gamma", "delta",
                 "epsilon", "zeta", "eta", "theta"]
        y = [0] * len(texts)
        l1 = [1, 1, 1, 1, 9, 1, 1, 1, 1]
        l2 = [2, 2, 2, 2, 2, 8, 2, 2, 2]
        lengths = [256, 2, 257, 1, 2, 2, 255, 257, 256]
        self.assertEqual(wos.eligible(texts, y, l1, l2, lengths), [0, 6, 8])

    def test_modes_use_all_rows_and_break_ties_independently(self):
        self.assertEqual(
            wos.eligible(
                ["repeat", " REPEAT ", "repeat", "small", "large", "other", "tie"],
                [0, 0, 0, 0, 0, 1, 1],
                [9, 9, 9, 1, 9, 3, 2],
                [8, 8, 8, 8, 8, 4, 5],
                [257, 2, 2, 2, 2, 2, 2],
            ),
            [4],
        )

    def test_ineligible_first_occurrence_blocks_later_cross_label_duplicate(self):
        self.assertEqual(
            wos.eligible(["same", " SAME ", "keep", "also keep"], [0, 1, 0, 1],
                         [9, 2, 1, 2], [8, 3, 7, 3], [10] * 4),
            [2, 3],
        )

    def test_e8_quota_counts_after_filtering(self):
        records = []
        expected_counts = {}
        for domain in range(7):
            for subdomain in range(2):
                label = 2 * domain + subdomain
                count = 69 + subdomain
                expected_counts[label] = count
                records.extend((f"document {label} {i}", label, domain, subdomain, 256)
                               for i in range(count))
                records.append((f"overlong {label}", label, domain, subdomain, 257))
        kept = wos.eligible(*map(list, zip(*records)))
        counts = Counter(records[i][1] for i in kept)
        self.assertEqual(counts, expected_counts)
        self.assertEqual({label for label, count in counts.items() if count >= 70},
                         set(range(1, 14, 2)))
