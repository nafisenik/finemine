"""Tests for the lexicon corpus and for the licence tiering both corpora share."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_eval_corpus as evalc  # noqa: E402
import build_lexicon_corpus as lex  # noqa: E402


class EntryTypes(unittest.TestCase):
    def test_a_single_token_is_a_word(self):
        self.assertEqual(lex._entry_type("Hoibe"), "word")

    def test_a_short_multiword_gloss_is_a_phrase(self):
        self.assertEqual(lex._entry_type("ti dé de n pe"), "phrase")

    def test_a_terminated_sentence_is_an_example(self):
        self.assertEqual(lex._entry_type("Mr. Mahmoud is a good person."),
                         "example_sentence")

    def test_a_long_run_without_punctuation_is_still_an_example(self):
        self.assertEqual(
            lex._entry_type("آقا محمود آدم خوبى است و همه او را دوست دارند"),
            "example_sentence",
        )

    def test_persian_question_mark_terminates_a_sentence(self):
        self.assertEqual(lex._entry_type("چه خبر؟"), "example_sentence")

    def test_empty_text_does_not_raise(self):
        self.assertEqual(lex._entry_type(""), "word")
        self.assertEqual(lex._entry_type(None), "word")


class ApertiumDictionaries(unittest.TestCase):
    DIX = b"""<?xml version="1.0" encoding="UTF-8"?>
    <dictionary>
      <section id="main" type="standard">
        <e><p><l>house<s n="n"/></l><r>hoose<s n="n"/></r></p></e>
        <e><p><l>water</l><r>watter</r></p></e>
        <e><i>radio</i></e>
        <e><p><l>broken</l></p></e>
      </section>
    </dictionary>"""

    def test_paired_entries_are_read(self):
        pairs = lex._dix_pairs(self.DIX, "eng", "sco")
        self.assertIn(("house", "hoose"), pairs)
        self.assertIn(("water", "watter"), pairs)

    def test_a_shared_form_entry_becomes_an_identical_pair(self):
        self.assertIn(("radio", "radio"), lex._dix_pairs(self.DIX, "eng", "sco"))

    def test_a_half_entry_is_skipped_rather_than_guessed(self):
        pairs = lex._dix_pairs(self.DIX, "eng", "sco")
        self.assertNotIn("broken", [left for left, _ in pairs])
        self.assertEqual(len(pairs), 3)

    def test_malformed_xml_yields_nothing_rather_than_raising(self):
        self.assertEqual(lex._dix_pairs(b"<dictionary><e>", "eng", "sco"), [])


class LicenceTiers(unittest.TestCase):
    def test_every_source_declares_a_tier(self):
        for name, meta in lex.SOURCE_META.items():
            with self.subTest(source=name):
                self.assertIn(meta["tier"], (1, 2, 3))
                self.assertTrue(meta["licence"])

    def test_a_restricted_source_states_its_restriction(self):
        for name, meta in lex.SOURCE_META.items():
            if meta["tier"] == lex.TIER_RESTRICTED:
                with self.subTest(source=name):
                    self.assertTrue(meta["restriction"],
                                    f"{name} is restricted but says nothing about why")

    def test_copyleft_sources_are_not_filed_as_freely_redistributable(self):
        for name, meta in lex.SOURCE_META.items():
            if "GPL" in meta["licence"] or "-NC" in meta["licence"]:
                with self.subTest(source=name):
                    self.assertNotEqual(meta["tier"], lex.TIER_REDISTRIBUTABLE)

    def test_a_reference_only_entry_carries_no_text(self):
        lex.SOURCE_META["_probe"] = {
            "url": "x", "revision": "1", "licence": "none stated",
            "note": "", "tier": lex.TIER_REFERENCE, "restriction": "test",
        }
        try:
            entry = lex.make_entry(pivot_config="en", target_config="glk",
                                   src="secret", trg="secret", source="_probe",
                                   entry_type="word")
        finally:
            del lex.SOURCE_META["_probe"]
        self.assertEqual((entry["src"], entry["trg"]), ("", ""))
        self.assertTrue(entry["text_withheld"])
        self.assertFalse(entry["redistributable"])


class LexiconDeduplication(unittest.TestCase):
    def _entry(self, source, tier, src="house", trg="hoose"):
        return {"tl": "sco", "sl": "en", "src": src, "trg": trg,
                "source": source, "licence_tier": tier}

    def test_the_freest_copy_of_a_duplicate_wins(self):
        kept, dropped = lex.deduplicate([
            self._entry("apertium", lex.TIER_RESTRICTED),
            self._entry("chikhapo", lex.TIER_REDISTRIBUTABLE),
        ])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["source"], "chikhapo")
        self.assertEqual(len(dropped), 1)

    def test_order_does_not_decide_the_winner(self):
        for order in ([lex.TIER_REDISTRIBUTABLE, lex.TIER_RESTRICTED],
                      [lex.TIER_RESTRICTED, lex.TIER_REDISTRIBUTABLE]):
            kept, _ = lex.deduplicate([self._entry(f"s{t}", t) for t in order])
            self.assertEqual(kept[0]["licence_tier"], lex.TIER_REDISTRIBUTABLE)

    def test_different_pairs_are_both_kept(self):
        kept, _ = lex.deduplicate([
            self._entry("chikhapo", 1, "house", "hoose"),
            self._entry("chikhapo", 1, "water", "watter"),
        ])
        self.assertEqual(len(kept), 2)


class EvalLicenceTiers(unittest.TestCase):
    """The same tiering, in the evaluation corpus."""

    def test_every_eval_source_declares_a_tier(self):
        for name, meta in evalc.SOURCE_META.items():
            with self.subTest(source=name):
                self.assertIn(meta["tier"], (1, 2, 3))

    def test_reference_only_sources_withhold_their_text(self):
        for name, meta in evalc.SOURCE_META.items():
            if meta["tier"] != evalc.TIER_REFERENCE:
                continue
            with self.subTest(source=name):
                record = evalc.make_record(
                    pivot_config="en", target_config="dag", src="secret", trg="secret",
                    source=name, split="test",
                )
                self.assertEqual((record["src"], record["trg"]), ("", ""))
                self.assertTrue(record["text_withheld"])
                self.assertTrue(record["licence_restriction"])

    def test_a_redistributable_source_keeps_its_text(self):
        record = evalc.make_record(
            pivot_config="en", target_config="bar", src="Hello", trg="Servus",
            source="maibaam", split="test",
        )
        self.assertEqual(record["trg"], "Servus")
        self.assertNotEqual(record["licence_tier"], evalc.TIER_REFERENCE)
        self.assertIsNone(record["licence_restriction"])


class ReleaseIntegrity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        releases = sorted((ROOT / "dist" / "lexicon_corpus").glob("lexicon_*"))
        if not releases:
            raise unittest.SkipTest("no lexicon release built yet")
        cls.release = releases[-1]
        cls.manifest = json.loads(
            (cls.release / "manifest.json").read_text(encoding="utf-8")
        )

    def test_every_shortlist_language_has_a_file(self):
        for config in self.manifest["languages"]:
            self.assertTrue((self.release / "languages" / f"{config}.jsonl").exists())

    def test_subsets_partition_the_release(self):
        subsets = self.manifest["subsets"]
        total = subsets["all"]["records"]
        self.assertEqual(total, self.manifest["total_entries"])
        self.assertEqual(sum(v["records"] for k, v in subsets.items() if k != "all"), total)

    def test_tier_counts_sum_to_the_total(self):
        self.assertEqual(sum(self.manifest["entries_by_licence_tier"].values()),
                         self.manifest["total_entries"])

    def test_gilaki_has_entries_because_it_is_the_point_of_the_project(self):
        self.assertGreater(self.manifest["languages"]["glk"]["entries"], 0)

    def test_the_language_set_matches_the_evaluation_corpus(self):
        eval_releases = sorted((ROOT / "dist" / "eval_corpus").glob("eval_*"))
        if not eval_releases:
            self.skipTest("no eval release built yet")
        eval_manifest = json.loads(
            (eval_releases[-1] / "manifest.json").read_text(encoding="utf-8")
        )
        self.assertEqual(set(self.manifest["languages"]),
                         set(eval_manifest["languages"]))


if __name__ == "__main__":
    unittest.main()
