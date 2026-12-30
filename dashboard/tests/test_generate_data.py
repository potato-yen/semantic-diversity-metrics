"""The generator must accept the published files and stop on each kind of corruption."""

from contextlib import redirect_stderr
from hashlib import sha256
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dashboard/scripts"))

import build_step2  # noqa: E402
import generate_data  # noqa: E402
from shared import encode_id, predicted_rate, scaled_rate, table, NUM  # noqa: E402
from sources import DataError, Sources, direction, keyed, nullable, number  # noqa: E402

STEP2, STEP3 = "outputs/followup/step2/", "outputs/followup/step3/"


class Published(unittest.TestCase):
    def test_committed_data_is_current_and_reproducible(self):
        first, second = generate_data.build(), generate_data.build()
        self.assertEqual(first, second)
        self.assertEqual(generate_data.compare(first, generate_data.PUBLIC), [])

    def test_no_wos_text_or_private_path_is_published(self):
        for path in generate_data.PUBLIC.rglob("*.json"):
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("/Users/", content, path)
            if "corpus" not in str(path):
                self.assertNotIn('"text"', content, path)


class Revision(unittest.TestCase):
    """The source comparison with REVISION must pass, fail, or be skipped, never fail silently."""

    SOURCE = "outputs/source.csv"

    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "repo"
        (self.root / "outputs").mkdir(parents=True)
        self.git("init", "-q")
        self.revision = self.commit("a\n")
        self.commit("a\n", "later.txt")  # A later commit, so a depth-1 clone lacks the revision.
        self.sources = SimpleNamespace(root=self.root, hashes={self.SOURCE: "", "dashboard/x.json": ""})

    def git(self, *arguments, cwd=None):
        # Isolate the fixture from the user's Git configuration, hooks and signing.
        env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
        return subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                               *arguments], cwd=cwd or self.root, env=env, check=True,
                              capture_output=True, text=True).stdout.strip()

    def commit(self, text, name=SOURCE):
        (self.root / name).write_text(text)
        self.git("add", name)
        self.git("commit", "-q", "-m", name)
        return self.git("rev-parse", "HEAD")

    def check(self):
        with patch.object(generate_data, "REVISION", self.revision):
            return generate_data.check_revision(self.sources)

    def test_passes_when_the_sources_match(self):
        self.assertTrue(self.check())

    def test_fails_when_a_source_differs(self):
        (self.root / self.SOURCE).write_text("b\n")
        with self.assertRaisesRegex(DataError, "Sources differ from .*outputs/source.csv"):
            self.check()

    def test_skips_with_a_warning_in_a_shallow_clone(self):
        clone = Path(self.temporary.name) / "shallow"
        self.git("clone", "-q", "--depth", "1", self.root.as_uri(), str(clone), cwd=self.temporary.name)
        self.sources.root, warning = clone, io.StringIO()
        with redirect_stderr(warning):
            self.assertFalse(self.check())
        self.assertIn(f"Skipped: comparing the 1 research sources with {self.revision[:7]}",
                      warning.getvalue())

    def test_fails_when_git_diff_fails(self):
        broken = Path(self.temporary.name) / "broken-index"
        broken.write_text("not an index")
        with patch.dict(os.environ, {"GIT_INDEX_FILE": str(broken)}):
            with self.assertRaisesRegex(DataError, r"git diff exited with \d+: \S"):
                self.check()


class Corrupted(unittest.TestCase):
    """Copy the sources, damage one file, refresh its checksum, and expect a named failure."""

    @classmethod
    def setUpClass(cls):
        cls.temporary = TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        manifest = generate_data.json.loads((generate_data.PUBLIC / "manifest.json").read_text())
        folders = {str(Path(path).parent) for path in manifest["sources"]}
        for path in [*manifest["sources"], *(f"{folder}/SHA256SUMS" for folder in folders)]:
            if (ROOT / path).is_file():
                (cls.root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT / path, cls.root / path)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_reports_a_skipped_revision_comparison(self):
        """The copy has no Git history, so only the comparison with REVISION may be skipped."""
        report, warning = {}, io.StringIO()
        with redirect_stderr(warning):
            generate_data.build(self.root, report)
        self.assertFalse(report["revision_checked"])
        self.assertIn("Skipped: comparing the", warning.getvalue())

    def damage(self, path, edit, message, refresh=True):
        file, sums = self.root / path, (self.root / path).parent / "SHA256SUMS"
        original, listed = file.read_text(), sums.read_text() if sums.is_file() else None
        try:
            changed = edit(original)
            self.assertNotEqual(changed, original, "The edit did not change the file")
            file.write_text(changed)
            if refresh and listed is not None:
                sums.write_text(listed.replace(sha256(original.encode()).hexdigest(),
                                               sha256(changed.encode()).hexdigest()))
            with self.assertRaisesRegex(DataError, message):
                generate_data.build(self.root)
        finally:
            file.write_text(original)
            if listed is not None:
                sums.write_text(listed)

    @staticmethod
    def edit_row(line, column, change):
        def edit(content):
            lines = content.split("\n")
            index, cells = lines[0].rstrip("\r").split(",").index(column), lines[line].split(",")
            cells[index] = change(cells[index])
            lines[line] = ",".join(cells)
            return "\n".join(lines)
        return edit

    def test_checksum(self):
        self.damage(STEP2 + "results/errors.csv", lambda s: s + "\n", "Checksum mismatch", False)

    def test_duplicate_row(self):
        self.damage(STEP2 + "results/simulations.csv",
                    lambda s: "\n".join([*s.split("\n")[:3], *s.split("\n")[2:]]), "Duplicate key")

    def test_missing_row(self):
        self.damage("outputs/followup/core/scores.csv",
                    lambda s: "\n".join([*s.split("\n")[:5], *s.split("\n")[6:]]), "missing keys")

    def test_renamed_column(self):
        self.damage(STEP3 + "exp3a/predictions.csv", lambda s: s.replace("s_plus", "s_minus", 1),
                    "Unexpected columns")

    def test_wrong_join(self):
        self.damage("outputs/followup/step1/results/scores.csv",
                    self.edit_row(5, "base_id", lambda _: "7"), "Base of step 1 score")

    def test_flipped_core_delta(self):
        self.damage("outputs/followup/core/paired_differences.csv",
                    self.edit_row(4, "delta", lambda v: v[1:] if v[0] == "-" else f"-{v}"),
                    "not clean minus contaminated")

    def test_wrong_direction(self):
        self.damage("outputs/followup/core/paired_differences.csv",
                    self.edit_row(4, "direction", lambda v: "tied"), "Direction of")

    def test_percent_used_as_probability(self):
        self.damage(STEP2 + "predictions/predictions.csv",
                    self.edit_row(1, "predicted", lambda v: str(float(v) * 100)), "out of range")

    def test_points_used_as_fraction(self):
        self.damage(STEP3 + "exp2-results/by_size.csv",
                    self.edit_row(1, "mean_error", lambda v: str(float(v) / 100)), "mean_error")

    def test_draws_do_not_add_up(self):
        self.damage(STEP3 + "exp2-results/simulations.csv",
                    self.edit_row(9, "increased", lambda v: str(int(v) + 1)), "do not add up")

    def test_average_replaces_a_prediction(self):
        self.damage(STEP3 + "exp3b-predictions/predictions.csv",
                    self.edit_row(7, "predicted", lambda _: "0.3"), "Formula in exp3b")

    def test_nonfinite_score(self):
        self.damage("outputs/followup/step1/results/scores.csv",
                    self.edit_row(2, "vendi", lambda _: "nan"), "Nonfinite")

    def test_changed_replacement_source(self):
        self.damage("outputs/extension-4b/samples.jsonl",
                    lambda s: s.replace('"position": 13, "removed_id": "val:02898"',
                                        '"position": 12, "removed_id": "val:02898"', 1),
                    "Replacement ids")

    def test_primary_interval_family(self):
        self.damage(STEP3 + "exp2-results/comparisons.csv",
                    self.edit_row(2, "excluded", lambda _: "minilm"), "Duplicate key")

    def test_new_verification_record_needs_a_person(self):
        self.damage("docs/followup/verification/step3.md", lambda s: s + "\nverified\n",
                    "update VERIFICATION")


class Rules(unittest.TestCase):
    def test_direction_uses_the_reference_tolerance(self):
        limit = 1e-10 + 1e-8 * 100
        self.assertEqual(direction(100, 100 + limit * 0.99), "tie")
        self.assertEqual(direction(100, 100 + limit * 1.01), "increase")
        self.assertEqual(direction(100, 100 - limit * 1.01), "decrease")
        self.assertEqual(direction(0, 1.01e-10), "increase")

    def test_numbers(self):
        self.assertIsNone(nullable("nan", "x"))
        for bad in ("nan", "inf", "", "a"):
            with self.assertRaises(DataError):
                number(bad, "x")
        self.assertEqual(table([{"a": "1.5"}], {"b": (NUM, "a")}, "t"),
                         {"columns": ["b"], "rows": [[1.5]]})

    def test_keys_ids_and_formula(self):
        with self.assertRaisesRegex(DataError, "unexpected"):
            keyed([{"a": 1}], ("a",), "x", [])
        self.assertEqual([encode_id(i) for i in ("train:00000", "val:00000", "test:04499")],
                         [0, 15000, 22499])
        with self.assertRaises(DataError):
            encode_id("val:03000")
        self.assertAlmostEqual(predicted_rate(0.4, 0.02, 10, 10**12), 0.5, 4)
        with self.assertRaises(DataError):
            predicted_rate(0.4, 0, 10, 600)
        self.assertAlmostEqual(scaled_rate(3059, 10_000, 600, 600), 3059.5 / 10_001, 12)

    def test_blocks_reject_mixed_classes(self):
        with self.assertRaisesRegex(DataError, "mixes labels"):
            build_step2.blocks([{"y": 1}, {"y": 2}], 2, lambda row: row["y"])

    def test_missing_source(self):
        with self.assertRaisesRegex(DataError, "Missing source"):
            Sources(ROOT).read("outputs/none.csv")


if __name__ == "__main__":
    unittest.main()
