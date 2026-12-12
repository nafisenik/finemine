"""Tests for the forward-direction control arm.

The arm exists to isolate one variable: which side of the pair the model writes. Everything
tested here is something that, if wrong, would quietly turn it back into a two-variable
comparison -- the pivot article leaking into its own evidence, the pair columns filled from the
wrong side, or the reasoning effort drifting away from the run that produced ``ours``.
"""

from __future__ import annotations

import json
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forward_generation as fwd  # noqa: E402


def page(**overrides) -> dict:
    """A low-resource page in the shape `grounded_alignment pages` writes."""
    base = {
        "language": "glk",
        "wikidata_id": "Q42",
        "page_id": 7,
        "title": "گیلان",
        "url": "https://glk.wikipedia.org/wiki/Q42",
        "body": "گیلان ایته استان ایسه. مرکزش رشت ایسه.",
        "sentences": ["گیلان ایته استان ایسه.", "مرکزش رشت ایسه."],
        "separators": [" ", ""],
        "evidence": [
            {"language": "fa", "title": "گیلان", "url": "https://fa.example/1",
             "body": "گیلان یکی از استان‌های ایران است. مرکز آن رشت است."},
            {"language": "en", "title": "Gilan", "url": "https://en.example/1",
             "body": "Gilan is a province of Iran. Its capital is Rasht."},
        ],
    }
    base.update(overrides)
    return base


class InvertPage(unittest.TestCase):
    def test_source_becomes_the_pivot_article(self):
        inverted = fwd.invert_page(page(), "fa")
        self.assertEqual(inverted["language"], "fa")
        self.assertIn("استان‌های ایران", inverted["body"])
        self.assertTrue(inverted["sentences"])

    def test_low_resource_article_becomes_evidence_under_its_own_code(self):
        """It has to carry the low-resource code to land in the prompt's target-evidence slot.

        That is the same slot the pivot article occupies in the usual direction, which is what
        makes the two prompts mirror images rather than merely similar.
        """
        inverted = fwd.invert_page(page(), "fa")
        languages = [d["language"] for d in inverted["evidence"]]
        self.assertIn("glk", languages)
        body = next(d["body"] for d in inverted["evidence"] if d["language"] == "glk")
        self.assertEqual(body, page()["body"])

    def test_pivot_article_is_removed_from_its_own_evidence(self):
        """Leaving it in would hand the model the text it is being asked to produce."""
        inverted = fwd.invert_page(page(), "fa")
        self.assertNotIn("fa", [d["language"] for d in inverted["evidence"]])

    def test_other_evidence_languages_survive(self):
        inverted = fwd.invert_page(page(), "fa")
        self.assertIn("en", [d["language"] for d in inverted["evidence"]])

    def test_no_pivot_article_means_unusable(self):
        self.assertIsNone(fwd.invert_page(page(), "de"))

    def test_empty_pivot_article_means_unusable(self):
        empty = page(evidence=[{"language": "fa", "title": "t", "url": "u", "body": "   "}])
        self.assertIsNone(fwd.invert_page(empty, "fa"))

    def test_identity_fields_follow_the_wikidata_item_not_the_language(self):
        """The article set must stay identical to ours, so the item id is the join key."""
        inverted = fwd.invert_page(page(), "fa")
        self.assertEqual(inverted["wikidata_id"], "Q42")
        self.assertEqual(inverted["title"], "گیلان")
        self.assertEqual(inverted["url"], "https://fa.example/1")


class SourceWords(unittest.TestCase):
    def test_counts_the_pivot_side(self):
        inverted = fwd.invert_page(page(), "fa")
        expected = sum(len(s.split()) for s in inverted["sentences"])
        self.assertEqual(fwd.source_words(inverted), expected)
        self.assertGreater(fwd.source_words(inverted), 0)


class PairRows(unittest.TestCase):
    record = {
        "id": "fa-glk-forward-Q42",
        "srcs": ["گیلان یکی از استان‌هاست.", "مرکز آن رشت است."],
        "trgs": ["گیلان ایته استان ایسه.", "مرکزش رشت ایسه."],
        "sep": ["\n", ""],
    }

    def test_model_output_goes_to_low_and_human_source_to_pivot(self):
        """The reverse of every other arm. Getting this backwards inverts the whole result."""
        rows = fwd.pair_rows(self.record, language="glk", pivot="fa")
        self.assertEqual(rows[0]["low"], self.record["trgs"][0])
        self.assertEqual(rows[0]["pivot"], self.record["srcs"][0])

    def test_synthetic_side_is_low(self):
        rows = fwd.pair_rows(self.record, language="glk", pivot="fa")
        self.assertTrue(all(row["synthetic_side"] == "low" for row in rows))
        self.assertTrue(all(row["origin"] == "forward" for row in rows))

    def test_paragraph_advances_on_a_newline_separator(self):
        rows = fwd.pair_rows(self.record, language="glk", pivot="fa")
        self.assertEqual(rows[0]["paragraph_id"], "fa-glk-forward-Q42#0")
        self.assertEqual(rows[1]["paragraph_id"], "fa-glk-forward-Q42#1")

    def test_blank_sides_are_dropped(self):
        record = dict(self.record, srcs=["a", "  "], trgs=["b", "c"], sep=[" ", " "])
        rows = fwd.pair_rows(record, language="glk", pivot="fa")
        self.assertEqual(len(rows), 1)

    def test_missing_separators_do_not_raise(self):
        record = dict(self.record, sep=[])
        self.assertEqual(len(fwd.pair_rows(record, language="glk", pivot="fa")), 2)


class OursSettings(unittest.TestCase):
    """The production run is the one to match, and it is not the first one alphabetically."""

    def manifests(self, root: Path, runs: dict):
        for name, (effort, documents) in runs.items():
            directory = root / "dist" / "grounded_alignment" / name
            directory.mkdir(parents=True)
            (directory / "manifest.json").write_text(json.dumps({
                "model": "gpt-6-astra", "effort": effort, "thinking": True,
                "languages": ["glk"], "documents_total": documents,
            }), encoding="utf-8")

    def test_picks_the_run_with_the_most_documents(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            # Mirrors the real layout: two small low-effort runs sort before the big one.
            self.manifests(root, {"glk": ("medium", 2078), "glk_grounded": ("low", 20),
                                  "glk_preview": ("low", 0)})
            original, fwd.ROOT = fwd.ROOT, root
            try:
                settings = fwd.ours_settings("glk")
            finally:
                fwd.ROOT = original
        self.assertEqual(settings["effort"], "medium")
        self.assertEqual(settings["run"], "glk")

    def test_reports_smaller_runs_that_disagree(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.manifests(root, {"glk": ("medium", 2078), "glk_grounded": ("low", 20)})
            original, fwd.ROOT = fwd.ROOT, root
            try:
                settings = fwd.ours_settings("glk")
            finally:
                fwd.ROOT = original
        self.assertEqual([r["run"] for r in settings["other_runs_with_different_settings"]],
                         ["glk_grounded"])

    def test_a_zero_document_run_is_not_reported_as_a_disagreement(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.manifests(root, {"glk": ("medium", 2078), "glk_preview": ("low", 0)})
            original, fwd.ROOT = fwd.ROOT, root
            try:
                settings = fwd.ours_settings("glk")
            finally:
                fwd.ROOT = original
        self.assertNotIn("other_runs_with_different_settings", settings)

    def test_unknown_language_is_empty(self):
        self.assertEqual(fwd.ours_settings("zzz"), {})


class SettingsGuard(unittest.TestCase):
    def args(self, **overrides):
        base = {"model": "gpt-6-astra", "effort": "medium", "no_thinking": False}
        base.update(overrides)
        return Namespace(**base)

    def test_matching_settings_pass(self):
        """Against the real data on disk, which is the case that must not block.

        glk's ours arm is 100% gpt-6-astra, so this is the one language where nothing is
        advisory either.
        """
        problems, notes = fwd.check_settings_match(self.args(), "glk")
        self.assertEqual(problems, [])
        self.assertEqual(notes, [])

    def test_effort_mismatch_blocks_and_names_the_fix(self):
        problems, _ = fwd.check_settings_match(self.args(effort="low"), "glk")
        self.assertEqual(len(problems), 1)
        self.assertIn("--effort medium", problems[0])

    def test_model_mismatch_blocks(self):
        problems, _ = fwd.check_settings_match(self.args(model="some-other-model"), "glk")
        self.assertTrue(any("model" in p for p in problems))

    def test_thinking_mismatch_blocks(self):
        problems, _ = fwd.check_settings_match(self.args(no_thinking=True), "glk")
        self.assertTrue(any("thinking" in p for p in problems))

    def test_unverifiable_language_is_reported_rather_than_passed(self):
        problems, _ = fwd.check_settings_match(self.args(), "zzz")
        self.assertTrue(problems)

    def test_a_mixed_arm_is_advisory_and_does_not_block(self):
        """bar is 76% gpt-6-sol and 24% gpt-6-astra.

        No flag can make that an exact control, so blocking on it would leave
        --allow-settings-drift as the only way through -- and that marks the run as not a
        single-variable control, which makes forward_pairs discard the data.
        """
        problems, notes = fwd.check_settings_match(self.args(model="gpt-6-sol"), "bar")
        self.assertEqual(problems, [])
        self.assertTrue(any("mixed across models" in n for n in notes))

    def test_the_shards_outrank_the_manifest_on_the_model(self):
        """bar's manifest says gpt-6-astra; its shards say gpt-6-sol for most documents."""
        problems, notes = fwd.check_settings_match(self.args(model="gpt-6-astra"), "bar")
        self.assertTrue(any("gpt-6-sol" in p for p in problems))
        self.assertTrue(any("shards" in p for p in problems))
        self.assertTrue(any("manifest.json records" in n for n in notes))


class StrategyMirrorsGrounded(unittest.TestCase):
    """The forward prompt must differ from `grounded` only in which side is which."""

    def setUp(self):
        self.grounded = json.loads(
            (ROOT / "configs" / "grounded_alignment" / "prompts" / "grounded.json")
            .read_text(encoding="utf-8"))
        self.forward = json.loads(
            (ROOT / "configs" / "grounded_alignment" / "prompts" / "forward.json")
            .read_text(encoding="utf-8"))

    def test_same_stage_structure(self):
        self.assertEqual([s["name"] for s in self.forward["stages"]],
                         [s["name"] for s in self.grounded["stages"]])
        self.assertEqual(self.forward["stages"][0]["max_tokens_per_sentence"],
                         self.grounded["stages"][0]["max_tokens_per_sentence"])

    def test_user_prompt_is_identical(self):
        """Only the system prompt describes the direction, so the user turn should not vary."""
        self.assertEqual(self.forward["stages"][0]["user"],
                         self.grounded["stages"][0]["user"])

    def test_the_low_resource_label_moved_to_the_target(self):
        system = self.forward["stages"][0]["system"]
        self.assertIn("into {target_language}, a low-resource", system)
        self.assertNotIn("in {source_language}, a\nlow-resource", system)

    def test_placeholders_are_a_subset_of_what_run_strategy_supplies(self):
        """An unrendered placeholder would reach the model as literal braces."""
        import re
        supplied = {"source_language_brief", "target_language_brief", "source_language",
                    "source_code", "target_language", "target_code", "title",
                    "sentence_count", "numbered_source", "evidence", "target_evidence",
                    "protected_spans", "draft", "notes"}
        stage = self.forward["stages"][0]
        used = set(re.findall(r"\{(\w+)\}", stage["system"] + stage["user"]))
        self.assertEqual(used - supplied, set())

    def test_evidence_is_wording_only_in_both_directions(self):
        for strategy in (self.grounded, self.forward):
            self.assertIn("WORDING ONLY", strategy["stages"][0]["system"])
            self.assertIn("not a source of content", strategy["stages"][0]["system"])


if __name__ == "__main__":
    unittest.main()
