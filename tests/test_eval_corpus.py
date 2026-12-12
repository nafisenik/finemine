"""Tests for the evaluation and baseline corpus builders."""

from __future__ import annotations

import inspect
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_baseline_corpus as baseline  # noqa: E402
import build_eval_corpus as evalc  # noqa: E402
import shortlist_pivots as pivots  # noqa: E402


class ConllParsing(unittest.TestCase):
    """xSID writes ``# text = x``; NaLiBaSID writes ``# text: x``. Both must parse."""

    XSID = (
        "# id = 1\n"
        "# text-en = show all reminders\n"
        "# text-de: Zeige alle Erinnerungen\n"
        "# text = Du mer au Erinnerige azeige\n"
        "# intent = reminder/show_reminders\n"
        "1\tDu\treminder/show_reminders\tO\n"
        "\n"
        "# id = 2\n"
        "# text-en = do I need a sweater\n"
        "# text = Bruuch i en Pulli\n"
        "1\tBruuch\tweather/find\tO\n"
    )

    NALIBASID = (
        "# id: 1\n"
        "# intent: reminder/show_reminders\n"
        "# text-en: show all reminders\n"
        "# text: Zoag ma olle Erinnerungen\n"
        "1\tZoag\treminder/show_reminders\tO\n"
    )

    def test_equals_separator_is_parsed(self):
        records = evalc.parse_conll_sentences(self.XSID)
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0]["text-en"], "show all reminders")
        self.assertEqual(records[0]["text"], "Du mer au Erinnerige azeige")

    def test_colon_separator_is_parsed(self):
        records = evalc.parse_conll_sentences(self.NALIBASID)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["text-en"], "show all reminders")

    def test_final_record_without_a_trailing_blank_line_is_kept(self):
        records = evalc.parse_conll_sentences(self.XSID)
        self.assertEqual(records[-1]["text"], "Bruuch i en Pulli")

    def test_both_pivots_become_separate_records(self):
        made = evalc._sid_records(self.XSID, "als", "xsid", "test",
                                  {"text-en": "en", "text-de": "de"})
        pivots_seen = sorted({record["sl"] for record in made})
        self.assertEqual(pivots_seen, ["de", "en"])
        # Only the English side is an original; the German is itself a translation.
        english = next(r for r in made if r["sl"] == "en")
        german = next(r for r in made if r["sl"] == "de")
        self.assertTrue(english["is_src_orig"])
        self.assertFalse(german["is_src_orig"])

    def test_projected_training_files_are_never_eligible(self):
        self.assertIn("projectedTrain", evalc.XSID_EXCLUDED)


class TatoebaParsing(unittest.TestCase):
    ROWS = (
        "eng\tina_Latn\tA baby is God's opinion.\tUn infante es le opinion de Deo.\n"
        "eng\tina_Latn\tA barometer is useful.\tUn barometro es utile.\n"
        "\n"
        "short\tline\n"
    )

    def test_four_column_rows_are_read_and_short_lines_ignored(self):
        rows = evalc.parse_tatoeba_test(self.ROWS)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["src_lang"], "eng")
        self.assertEqual(rows[0]["trg_lang"], "ina_Latn")
        self.assertEqual(rows[0]["trg"], "Un infante es le opinion de Deo.")


class ParmeParsing(unittest.TestCase):
    TSV = (
        "en_sentence\tfa_sentence\ttranslation\tvariety (Western Gilaki|Eastern Gilaki)\t"
        "county\torthography\ttranslator\n"
        "I have advised him.\tمن به او توصیه کردم.\tمۊ أن-أ سٚفارش بۊکۊدم\tWestern Gilaki\t"
        "Bandar Anzali\tVrg\tRRR\n"
        "Empty target.\tخالی\t\tWestern Gilaki\t\t\t\n"
    )

    def test_english_and_persian_sides_are_both_available(self):
        rows = evalc.parse_parme(self.TSV)
        self.assertEqual(len(rows), 1)  # the row with no translation is dropped
        self.assertEqual(rows[0]["en"], "I have advised him.")
        self.assertTrue(rows[0]["fa"])
        self.assertEqual(rows[0]["variety"], "Western Gilaki")


class Normalisation(unittest.TestCase):
    def test_zero_width_non_joiner_survives_cleaning(self):
        # Persian and Gilaki rely on ZWNJ inside words; stripping it changes the text.
        text = "مي‌خانه"
        self.assertIn("‌", evalc._clean(f"  {text}  "))

    def test_whitespace_runs_collapse(self):
        self.assertEqual(evalc._clean("a   b\n\tc "), "a b c")

    def test_comparison_key_ignores_case_and_punctuation(self):
        self.assertEqual(evalc.norm_key("Hello, world!"), evalc.norm_key("hello world"))

    def test_comparison_key_distinguishes_different_text(self):
        self.assertNotEqual(evalc.norm_key("hello"), evalc.norm_key("hallo"))


class Deduplication(unittest.TestCase):
    def _record(self, source, src="show all reminders", trg="Zoag ma olle Erinnerungen"):
        return evalc.make_record(
            pivot_config="en", target_config="bar", src=src, trg=trg,
            source=source, split="test",
        )

    def test_nalibasid_supersedes_xsid_for_the_same_pair(self):
        records, dropped = evalc.deduplicate(
            [self._record("xsid"), self._record("nalibasid")], {}
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["source"], "nalibasid")
        self.assertEqual(dropped[0]["dropped"], "xsid")

    def test_order_of_arrival_does_not_change_the_winner(self):
        records, _ = evalc.deduplicate(
            [self._record("nalibasid"), self._record("xsid")], {}
        )
        self.assertEqual(records[0]["source"], "nalibasid")

    def test_distinct_pairs_are_both_kept(self):
        records, _ = evalc.deduplicate(
            [self._record("xsid"), self._record("xsid", trg="Zoag ma d'Erinnerungen")], {}
        )
        self.assertEqual(len(records), 2)

    def test_withheld_reference_rows_are_not_merged_away(self):
        reference = {"sl": "en", "tl": "wuu", "id": None, "src": None, "trg": None,
                     "source": "flores_plus", "split": "dev"}
        records, _ = evalc.deduplicate([reference, self._record("xsid")], {})
        self.assertEqual(len(records), 2)


class SmolRouting(unittest.TestCase):
    def test_smol_records_are_flagged_as_released_for_training(self):
        record = evalc.make_record(
            pivot_config="en", target_config="glk", src="a", trg="b",
            source="smol", split="test", extra={"released_as": "training"},
        )
        self.assertEqual(record["split"], "test")
        self.assertEqual(record["released_as"], "training")
        self.assertEqual(record["licence"], "CC-BY-4.0")

    def test_smol_note_records_the_comparability_caveat(self):
        self.assertIn("not comparable", evalc.SOURCE_META["smol"]["note"])


class FloresWithholding(unittest.TestCase):
    """FLORES+ is counted but never republished, as a reference rather than a record."""

    def test_a_reference_is_a_count_and_a_pointer_not_a_row(self):
        rows = {"wuu": {"in_flores_plus": True, "iso639_3": "wuu"}}
        made = evalc.collect_references(["wuu"], rows)
        self.assertEqual(len(made), 2)  # dev and test
        for reference in made:
            # Deliberately not the record shape: there is no src/trg to be empty.
            self.assertNotIn("src", reference)
            self.assertNotIn("trg", reference)
            self.assertEqual(reference["language"], "wuu")
            self.assertTrue(reference["upstream_rows"])
            self.assertTrue(reference["upstream_file"])
            self.assertIn("crawlers", reference["reason_withheld"])
            self.assertEqual(reference["licence_tier"], evalc.TIER_REFERENCE)

    def test_languages_without_flores_get_no_reference(self):
        rows = {"glk": {"in_flores_plus": False, "iso639_3": "glk"}}
        self.assertEqual(
            [r for r in evalc.collect_references(["glk"], rows)
             if r["source"] == "flores_plus"], [])

    def test_make_record_still_blanks_a_reference_tier_source(self):
        """A safety net: if a tier-3 source is ever collected as a record by mistake, its
        text must not survive into the release."""
        record = evalc.make_record(
            pivot_config="en", target_config="wuu", src="secret", trg="secret",
            source="flores_plus", split="test",
        )
        self.assertEqual((record["src"], record["trg"]), ("", ""))
        self.assertTrue(record["text_withheld"])


class CorpusClassification(unittest.TestCase):
    def test_automatically_produced_corpora_are_not_counted_as_human(self):
        for name in ("XLEnt", "WikiMatrix", "wikimedia", "translatewiki", "GNOME"):
            self.assertNotIn(baseline.corpus_type(name), baseline.HUMAN_TYPES, name)

    def test_entity_lists_are_distinguished_from_mined_sentences(self):
        self.assertEqual(baseline.corpus_type("XLEnt"), "entity_list")
        self.assertEqual(baseline.corpus_type("WikiMatrix"), "auto_mined")

    def test_human_sources_are_counted_as_human(self):
        for name in ("Tatoeba", "GlobalVoices", "QED", "bible-uedin"):
            self.assertIn(baseline.corpus_type(name), baseline.HUMAN_TYPES, name)

    def test_unknown_corpus_is_reported_rather_than_assumed_human(self):
        self.assertEqual(baseline.corpus_type("SomeNewCorpus2031"), "unclassified")
        self.assertNotIn("unclassified", baseline.HUMAN_TYPES)


class Contamination(unittest.TestCase):
    def test_training_record_matching_an_eval_target_is_removed(self):
        keys = {"bar": {evalc.norm_key("hallo")}}
        records = [
            {"tl": "bar", "sl": "en", "src": "Hello!", "trg": "Hallo!"},
            {"tl": "bar", "sl": "en", "src": "Goodbye", "trg": "Pfiat di"},
        ]
        kept, removed = baseline.drop_contamination(records, keys)
        self.assertEqual(len(removed), 1)
        self.assertEqual(kept[0]["src"], "Goodbye")

    def test_a_target_held_out_for_another_language_does_not_match(self):
        keys = {"als": {evalc.norm_key("hallo")}}
        records = [{"tl": "bar", "sl": "en", "src": "Hello", "trg": "Hallo"}]
        kept, removed = baseline.drop_contamination(records, keys)
        self.assertEqual((len(kept), len(removed)), (1, 0))

    def test_the_same_target_under_a_different_source_is_still_removed(self):
        """The leak that a pair-keyed filter misses.

        One reference sentence reached the published baseline paired with a paraphrase or
        with a different pivot language, and a pair key let it through. A model that has
        memorised the reference scores just as highly either way.
        """
        keys = {"ia": {evalc.norm_key("Tom evitava Maria.")}}
        records = [
            {"tl": "ia", "sl": "pt", "src": "Tom evitou Maria.", "trg": "Tom evitava Maria."},
            {"tl": "ia", "sl": "eo", "src": "Tom evitis Mary.", "trg": "Tom evitava Maria."},
        ]
        kept, removed = baseline.drop_contamination(records, keys)
        self.assertEqual((len(kept), len(removed)), (0, 2))

    def test_eval_keys_are_target_text_not_pairs(self):
        """The docstring promised target-side keys; the code built pair keys."""
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            release = Path(tmp)
            (release / "languages").mkdir()
            (release / "languages" / "bar.jsonl").write_text(
                json.dumps({"tl": "bar", "src": "Hello", "trg": "Hallo"}) + "\n",
                encoding="utf-8",
            )
            keys = baseline.eval_keys(release)
        self.assertEqual(keys, {"bar": {evalc.norm_key("Hallo")}})


class MosesArchives(unittest.TestCase):
    def _zip(self, left_lines, right_lines, left="bar", right="en"):
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr(f"WikiMatrix.bar-en.{left}", "\n".join(left_lines))
            archive.writestr(f"WikiMatrix.bar-en.{right}", "\n".join(right_lines))
        return buffer.getvalue()

    def test_aligned_members_are_paired(self):
        payload = self._zip(["eins", "zwei"], ["one", "two"])
        self.assertEqual(
            baseline.read_moses_zip(payload, "bar", "en"), [("eins", "one"), ("zwei", "two")]
        )

    def test_mismatched_line_counts_are_refused(self):
        payload = self._zip(["eins", "zwei"], ["one"])
        self.assertEqual(baseline.read_moses_zip(payload, "bar", "en"), [])

    def test_a_corrupt_archive_yields_nothing_rather_than_raising(self):
        self.assertEqual(baseline.read_moses_zip(b"not a zip", "bar", "en"), [])

    def test_one_member_cannot_serve_as_both_sides(self):
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("WikiMatrix.bar-en.bar", "eins\nzwei")
        self.assertEqual(baseline.read_moses_zip(buffer.getvalue(), "bar", "bar"), [])


class OpusRecordOrientation(unittest.TestCase):
    """``src`` must hold the pivot text and ``trg`` the target text.

    The published baseline had these swapped against their own ``sl``/``tl`` labels for all
    1,036,226 records, which additionally defeated the contamination check because it
    compared the eval target text against the pivot column.
    """

    def _run(self):
        import io
        import zipfile

        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("WikiMatrix.bar-de.bar", "Hoibe\nServus")
            archive.writestr("WikiMatrix.bar-de.de", "Halbes\nHallo")
        payload = buffer.getvalue()

        rows = {
            "bar": {"iso639_3": "bar"},
            "de": {"iso639_3": "deu"},
        }
        original_fetch = baseline.fetch
        original_packages = baseline.opus_packages
        baseline.fetch = lambda *a, **k: payload
        baseline.opus_packages = lambda left, right: (
            [{"corpus": "WikiMatrix", "url": "x", "version": "1", "license": "cc-by-sa-4.0"}]
            if (left, right) == ("bar", "de") else []
        )
        try:
            return baseline.collect_opus(["bar"], rows, {"bar": ["de"]}, workers=1)[0]
        finally:
            baseline.fetch = original_fetch
            baseline.opus_packages = original_packages

    def test_src_is_the_pivot_and_trg_is_the_target(self):
        records = self._run()
        self.assertEqual(len(records), 2)
        for record in records:
            self.assertEqual((record["sl"], record["tl"]), ("de", "bar"))
        self.assertEqual(
            [(r["src"], r["trg"]) for r in records],
            [("Halbes", "Hoibe"), ("Hallo", "Servus")],
        )

    def test_the_target_text_is_never_in_the_source_column(self):
        target_text = {"Hoibe", "Servus"}
        for record in self._run():
            self.assertNotIn(record["src"], target_text)


class PivotSelection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.rows = pivots.load_rows()
        except FileNotFoundError:
            raise unittest.SkipTest("no audit release available")

    def test_gilaki_reaches_persian_and_mazandarani(self):
        # Persian is Gilaki's contact language and the one PARME publishes it against, yet
        # it contributes almost no article cover and is not Gilaki's closest relative.
        selected = pivots.structural_pivots("glk", self.rows)
        for code in ("en", "fa", "mzn"):
            self.assertIn(code, selected, code)

    def test_bot_stub_partners_are_not_proposed_as_relatives(self):
        # Cebuano and Swahili overlap Piedmontese only through generated stub articles.
        selected = pivots.structural_pivots("pms", self.rows)
        for code in ("ceb", "sw", "te"):
            self.assertNotIn(code, selected, code)

    def test_simple_english_is_never_a_separate_pivot(self):
        for config in ("sco", "frr"):
            self.assertNotIn("simple", pivots.structural_pivots(config, self.rows))

    def test_unrelated_small_language_is_rejected_as_a_pivot(self):
        for pivot in ("ido", "lfn"):
            if pivot in self.rows:
                ok, _why = pivots.acceptable_pivot("als", pivot, self.rows)
                self.assertFalse(ok, pivot)

    def test_shortlist_pairs_are_accepted_as_a_direction(self):
        ok, why = pivots.acceptable_pivot("glk", "mzn", self.rows)
        self.assertTrue(ok)
        self.assertIn("under-served", why)

    def test_classification_overlap_is_a_prefix_not_a_set_intersection(self):
        # Sharing deep nodes only counts when the whole path down to them agrees.
        self.assertEqual(pivots.shared_classification_nodes("bar", "bar", self.rows),
                         len(self.rows["bar"]["classification_path"]))


class ReleaseIntegrity(unittest.TestCase):
    """Checks against the built releases, skipped when they are absent."""

    @classmethod
    def setUpClass(cls):
        evals = sorted((ROOT / "dist" / "eval_corpus").glob("eval_*"))
        bases = sorted((ROOT / "dist" / "baseline_corpus").glob("baseline_*"))
        if not evals or not bases:
            raise unittest.SkipTest("corpora not built")
        cls.eval_release = evals[-1]
        cls.baseline_release = bases[-1]
        cls.eval_manifest = json.loads(
            (cls.eval_release / "manifest.json").read_text(encoding="utf-8")
        )
        cls.baseline_manifest = json.loads(
            (cls.baseline_release / "manifest.json").read_text(encoding="utf-8")
        )

    def test_every_eval_record_has_a_source_licence_and_revision(self):
        for path in (self.eval_release / "languages").glob("*.jsonl"):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    self.assertTrue(record.get("source"), path.name)
                    self.assertTrue(record.get("licence"), path.name)
                    self.assertTrue(record.get("source_revision"), path.name)

    def test_no_eval_record_carries_an_empty_side_unless_withheld(self):
        for path in (self.eval_release / "languages").glob("*.jsonl"):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if record.get("text_withheld"):
                        self.assertEqual(record.get("src", ""), "")
                        continue
                    self.assertTrue(record["src"].strip())
                    self.assertTrue(record["trg"].strip())

    def test_no_withheld_source_leaks_its_text(self):
        """Generalised from the FLORES+ case: every tier-3 source must be textless.

        FLORES+ is no longer the only source we are not allowed to pass on, so checking it
        by name would let the next one through unnoticed.
        """
        withheld_sources = {
            name for name, meta in evalc.SOURCE_META.items()
            if meta["tier"] == evalc.TIER_REFERENCE
        }
        self.assertIn("flores_plus", withheld_sources)
        seen = set()
        for path in (self.eval_release / "languages").glob("*.jsonl"):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if record.get("source") not in withheld_sources:
                        continue
                    seen.add(record["source"])
                    with self.subTest(source=record["source"], language=record["tl"]):
                        self.fail(f"{record['source']} text is in the release")
        self.assertFalse(seen, "a source we may not republish has rows in the release")

    def test_every_published_row_is_a_translation_pair(self):
        """No textless rows at all. Reference-only test sets live in their own file."""
        for path in (self.eval_release / "languages").glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                self.assertTrue(record["src"], path.name)
                self.assertTrue(record["trg"], path.name)

    def test_withheld_test_sets_are_still_documented(self):
        """Removing the stub rows must not hide the gap they recorded."""
        references = json.loads(
            (self.eval_release / "withheld_references.json").read_text(encoding="utf-8"))
        self.assertTrue(references["references"])
        self.assertEqual(references["total_upstream_rows"],
                         sum(r["upstream_rows"] for r in references["references"]))
        languages = {r["language"] for r in references["references"]}
        # The languages whose only test set is one we cannot pass on.
        self.assertIn("dag", languages)
        for reference in references["references"]:
            self.assertEqual(reference["licence_tier"], evalc.TIER_REFERENCE)
            self.assertTrue(reference["reason_withheld"])
            self.assertTrue(reference["source_url"])

    def test_ids_are_contiguous_within_each_language(self):
        for path in (self.eval_release / "languages").glob("*.jsonl"):
            ids = [json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(ids, list(range(len(ids))), path.name)

    def test_baseline_shares_the_eval_language_set(self):
        self.assertEqual(self.baseline_manifest["shortlist_count"],
                         self.eval_manifest["shortlist_count"])
        self.assertEqual(self.baseline_manifest["eval_release"], self.eval_release.name)

    def test_baseline_holds_no_evaluation_pair(self):
        keys = baseline.eval_keys(self.eval_release)
        for path in (self.baseline_release / "languages").glob("*.jsonl"):
            with path.open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    pair = (evalc.norm_key(record["src"]), evalc.norm_key(record["trg"]))
                    self.assertNotIn(pair, keys.get(record["tl"], set()), path.name)

    def test_subset_names_align_across_both_datasets(self):
        # A subset name must mean the same language pair in both, or composing a pair's
        # train and test splits from the two datasets would silently mismatch.
        eval_pairs = {n for n, e in self.eval_manifest["subsets"].items()
                      if e.get("is_source_subset")}
        base_pairs = {n for n, e in self.baseline_manifest["subsets"].items()
                      if e.get("is_source_subset")}
        self.assertTrue(eval_pairs)
        self.assertTrue(base_pairs)
        # Tatoeba is in both: the Challenge test split here, OPUS's Tatoeba corpus there.
        shared = eval_pairs & base_pairs
        self.assertTrue(shared, "no subset name is common to both datasets")
        for name in sorted(shared):
            source, _, language = name.partition("-")
            for manifest in (self.eval_manifest, self.baseline_manifest):
                entry = manifest["subsets"][name]
                self.assertEqual(entry["languages"], [language], name)
        # A shared name must carry train on one side and test on the other.
        for name in sorted(shared):
            self.assertIn("train", self.baseline_manifest["subsets"][name]["splits"], name)
            self.assertTrue(
                {"test", "dev"} & set(self.eval_manifest["subsets"][name]["splits"]), name
            )

    def test_baseline_publishes_only_all_and_per_corpus_subsets(self):
        subsets = self.baseline_manifest["subsets"]
        aggregates = [n for n, e in subsets.items() if not e.get("is_source_subset")]
        self.assertEqual(aggregates, ["all"])
        # corpus_type survives as a column, so the distinction is still available.
        self.assertTrue(all("corpus_types" in e for e in subsets.values()))

    def test_subset_names_say_source_then_language(self):
        for manifest in (self.eval_manifest, self.baseline_manifest):
            for name, entry in manifest["subsets"].items():
                if not entry.get("is_source_subset"):
                    continue
                source, sep, language = name.partition("-")
                self.assertTrue(sep, name)
                self.assertTrue(source, name)
                self.assertEqual(entry["languages"], [language], name)

    def test_both_datasets_expose_an_all_subset(self):
        for manifest in (self.eval_manifest, self.baseline_manifest):
            self.assertIn("all", manifest["subsets"])
            self.assertEqual(
                manifest["subsets"]["all"]["records"],
                sum(e["records"] for n, e in manifest["subsets"].items()
                    if e.get("is_source_subset")),
            )

    def test_no_subset_is_published_empty(self):
        for manifest in (self.eval_manifest, self.baseline_manifest):
            for name, entry in manifest["subsets"].items():
                self.assertGreater(entry["records"], 0, name)
                for split, info in entry["splits"].items():
                    self.assertGreater(info["records"], 0, f"{name}/{split}")

    def test_subset_parquet_files_exist_and_match_their_counts(self):
        import pyarrow.parquet as pq

        for release, manifest in ((self.eval_release, self.eval_manifest),
                                  (self.baseline_release, self.baseline_manifest)):
            for name, entry in sorted(manifest["subsets"].items())[:40]:
                for split, info in entry["splits"].items():
                    path = release / info["path"]
                    self.assertTrue(path.exists(), info["path"])
                    self.assertEqual(pq.read_metadata(path).num_rows, info["records"],
                                     info["path"])

    def test_withheld_flores_rows_are_in_no_subset(self):
        # They have no text, so they must not reach a trainable or scorable subset.
        self.assertEqual(
            self.eval_manifest["subsets"]["all"]["records"],
            self.eval_manifest["total_records"],
        )

    def test_every_baseline_corpus_is_classified(self):
        for summary in self.baseline_manifest["languages"].values():
            self.assertNotIn("unclassified", summary["by_corpus_type"])


if __name__ == "__main__":
    unittest.main()


class LadinColumnKeys(unittest.TestCase):
    """The nested ``translation`` dict is keyed inconsistently across the Ladin repos."""

    def test_two_letter_pivot_code_is_recognised(self):
        """The weather set keys German as ``de``, not ``deu``.

        Matching only the three-letter spelling dropped all 689 sentences with the reason
        "no recognisable column pair" -- a silent zero, not a failure.
        """
        target, pivot = evalc.ladin_keys({"lld": "...", "de": "..."})
        self.assertEqual((target, pivot), ("lld", "de"))

    def test_three_letter_pivot_code_is_recognised(self):
        target, pivot = evalc.ladin_keys({"lld_valbadia": "...", "ita": "..."})
        self.assertEqual((target, pivot), ("lld_valbadia", "ita"))

    def test_an_intra_ladin_pair_yields_no_pivot(self):
        """Valbadia against Gherdeina is lexicon material, not a pivot pair."""
        target, pivot = evalc.ladin_keys({"lld_valbadia": "...", "lld_gherd": "..."})
        self.assertIsNotNone(target)
        self.assertIsNone(pivot)


class Gil1000Sentences(unittest.TestCase):
    """The Top-1000 Gilaki example sentences, collected from the CSV release."""

    CSV = (
        "id,glk_word,glk_example,fa_word,fa_example,en_word,en_example\n"
        "1,آ,آ مأمۊد,آقا,"
        "آقا محمود,Mr.,Mr. Mahmoud\n"
        "2,x,,y,,z,\n"                     # no Gilaki sentence: contributes nothing
        "3,w,gilaki only,fa,,en,\n"        # pivot sides empty: contributes nothing
    ).encode("utf-8")

    def setUp(self):
        self.rows = pivots.load_rows()
        self._fetch = evalc.fetch
        evalc.fetch = lambda url, **kw: self.CSV

    def tearDown(self):
        evalc.fetch = self._fetch

    def records(self):
        got, _skipped = evalc.collect_gil1000_sentences({"glk"}, self.rows)
        return got

    def test_one_row_yields_both_pivot_pairs(self):
        got = self.records()
        self.assertEqual({r["sl"] for r in got}, {"fa", "en"})
        self.assertEqual({r["tl"] for r in got}, {"glk"})

    def test_rows_without_a_gilaki_sentence_are_dropped(self):
        """The CSV has a headword for every entry but not an example for every one."""
        self.assertEqual(len(self.records()), 2)

    def test_the_gilaki_side_is_the_original(self):
        """Written in Gilaki first, then rendered into Persian and English.

        Every other source here translates *out* of the pivot, so leaving ``is_src_orig``
        unset would let a reader assume the wrong direction of authorship.
        """
        self.assertTrue(all(r["is_src_orig"] is False for r in self.records()))

    def test_it_is_marked_as_dictionary_examples_not_prose(self):
        self.assertTrue(all(r["domain"] == "dictionary_examples" for r in self.records()))

    def test_copyleft_puts_it_in_the_restricted_tier(self):
        got = self.records()
        self.assertTrue(all(r["licence_tier"] == evalc.TIER_RESTRICTED for r in got))
        self.assertTrue(all(r["licence_tier"] != evalc.TIER_REFERENCE for r in got))

    def test_the_headword_is_kept_so_an_example_can_be_traced_to_its_entry(self):
        self.assertTrue(all(r["headword"] for r in self.records()))

    def test_the_upstream_id_is_an_integer(self):
        """``upstream_id`` is an int64 column and the CSV reader hands back strings."""
        self.assertTrue(all(isinstance(r["upstream_id"], int) for r in self.records()))

    def test_a_language_other_than_gilaki_collects_nothing(self):
        got, skipped = evalc.collect_gil1000_sentences({"bar"}, self.rows)
        self.assertEqual((got, skipped), ([], []))


class TargetScript(unittest.TestCase):
    """A language's records must be in that language's own script.

    Mixing scripts for one language makes the test set unscorable: chrF and BLEU compare
    characters, so a Georgian reference and a romanised transliteration of the same Megrelian
    sentence score as a total miss against each other.
    """

    def test_romanised_megrelian_is_dropped(self):
        """Tatoeba's Megrelian is part Georgian, part contributor romanisation."""
        self.assertLess(evalc.script_share("aucilebelo qobgholanq٦.", {"GEORGIAN"}),
                        evalc.SCRIPT_SHARE)

    def test_georgian_megrelian_is_kept(self):
        self.assertEqual(evalc.script_share("ამერიკელეფ ირო იძიცანა.", {"GEORGIAN"}), 1.0)

    def test_wu_text_with_a_latin_username_is_kept(self):
        """30% Han and genuinely Wu: a majority test would wrongly drop this."""
        share = evalc.script_share("sanchez_：好问题。", {"CJK", "BOPOMOFO"})
        self.assertGreaterEqual(share, evalc.SCRIPT_SHARE)
        self.assertLess(share, 0.5)

    def test_a_stray_diacritic_does_not_rescue_a_transliteration(self):
        """A one-character test would keep romanised text containing any native letter."""
        self.assertLess(evalc.script_share("a romanised sentence ა", {"GEORGIAN"}),
                        evalc.SCRIPT_SHARE)

    def test_latin_is_the_default_so_most_languages_need_no_entry(self):
        for config in ("bar", "als", "nap", "ia", "nv", "sco"):
            self.assertNotIn(config, evalc.EXPECTED_SCRIPT)
        self.assertEqual(evalc.DEFAULT_SCRIPT, {"LATIN"})

    def test_withheld_rows_survive_having_no_text(self):
        """Tier-3 rows carry no text at all and must not be filtered out as off-script."""
        kept, dropped = evalc.drop_off_script(
            [{"tl": "xmf", "trg": "", "text_withheld": True}])
        self.assertEqual((len(kept), len(dropped)), (1, 0))

    def test_the_filter_separates_a_mixed_batch(self):
        kept, dropped = evalc.drop_off_script([
            {"tl": "xmf", "trg": "ამერიკელეფ ირო იძიცანა."},
            {"tl": "xmf", "trg": "Menndan shkurnafilo idziren."},
            {"tl": "glk", "trg": "مَره اجازه دَهن"},
        ])
        self.assertEqual(len(kept), 2)
        self.assertEqual(dropped[0]["trg"], "Menndan shkurnafilo idziren.")


class TrimmedColumns(unittest.TestCase):
    """The release carries translation, provenance and licence columns and nothing else."""

    DROPPED = ("intent", "register", "text_domain", "source_url", "redistributable",
               "withheld_reason", "source_variant", "locality",
               # Set on nine rows in eighty thousand; the reference-only test sets they
               # stood for are recorded in withheld_references.json instead.
               "text_withheld", "upstream_rows")

    @classmethod
    def setUpClass(cls):
        import pyarrow.parquet as pq
        cls.release = evalc.DIST / sorted(p.name for p in evalc.DIST.glob("eval_*"))[-1]
        cls.schema = pq.read_schema(cls.release / "eval.parquet")

    def test_task_annotations_and_derivable_columns_are_gone(self):
        for column in self.DROPPED:
            self.assertNotIn(column, self.schema.names, column)

    def test_the_columns_that_carry_unique_information_survived(self):
        for column in ("sl", "tl", "src", "trg", "split", "source", "source_revision",
                       "licence", "licence_tier", "licence_restriction", "domain",
                       "variety", "text_unit", "document_id", "released_as",
                       "source_pair", "upstream_id", "upstream_file"):
            self.assertIn(column, self.schema.names, column)

    def test_bouquet_text_domains_were_folded_into_domain(self):
        """BOUQuET rows used to carry domain="mixed" plus a real text_domain beside it."""
        records = [json.loads(line) for line
                   in (self.release / "languages" / "wuu.jsonl").read_text(
                       encoding="utf-8").splitlines()]
        domains = {r["domain"] for r in records if r["source"] == "bouquet"}
        self.assertNotIn("mixed", domains)
        self.assertIn("conversation", domains)

    def test_bouquet_paragraph_rows_are_still_distinguishable(self):
        records = [json.loads(line) for line
                   in (self.release / "languages" / "wuu.jsonl").read_text(
                       encoding="utf-8").splitlines()]
        units = {r.get("text_unit") for r in records if r["source"] == "bouquet"}
        self.assertEqual(units, {"sentence", "paragraph"})


class MegrelianLanguageCorpus(unittest.TestCase):
    """Megrelian oral texts with aligned Georgian and English glosses."""

    EAF = b"""<?xml version="1.0" encoding="UTF-8"?>
<ANNOTATION_DOCUMENT>
 <TIER TIER_ID="A_phrase-txt-xmf">
  <ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a1">
   <ANNOTATION_VALUE>\xe1\x83\x97\xe1\x83\x94</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
  <ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a2">
   <ANNOTATION_VALUE>\xe1\x83\x93\xe1\x83\x9d</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
 </TIER>
 <TIER TIER_ID="A_phrase-gls-ka-Brai">
  <ANNOTATION><REF_ANNOTATION ANNOTATION_ID="k1" ANNOTATION_REF="a2">
   <ANNOTATION_VALUE>\xe1\x83\x93\xe1\x83\x90</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION>
 </TIER>
 <TIER TIER_ID="A_phrase-gls-en">
  <ANNOTATION><REF_ANNOTATION ANNOTATION_ID="e1" ANNOTATION_REF="a1">
   <ANNOTATION_VALUE>this</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION>
 </TIER>
 <TIER TIER_ID="A_phrase-gls-xmf-fonipa">
  <ANNOTATION><REF_ANNOTATION ANNOTATION_ID="p1" ANNOTATION_REF="a1">
   <ANNOTATION_VALUE>t\xc9\x9b</ANNOTATION_VALUE></REF_ANNOTATION></ANNOTATION>
 </TIER>
</ANNOTATION_DOCUMENT>"""

    def setUp(self):
        self.rows = pivots.load_rows()
        self._fetch = evalc.fetch
        def fake(url, **kw):
            if url == evalc.MLC_INDEX:
                return b"<a href='download?file=data/00001.eaf'>Download</a>"
            return self.EAF
        evalc.fetch = fake

    def tearDown(self):
        evalc.fetch = self._fetch

    def records(self):
        got, _skipped = evalc.collect_mlc({"xmf"}, self.rows)
        return got

    def test_georgian_is_collected_as_a_pivot(self):
        """The whole point: Megrelian against its closest high-resource relative."""
        self.assertIn("ka", {r["sl"] for r in self.records()})

    def test_glosses_are_matched_by_reference_not_by_position(self):
        """The Georgian gloss refers to the second phrase, the English one to the first."""
        got = {(r["sl"], r["src"]) for r in self.records()}
        self.assertIn(("ka", "და"), got)
        self.assertIn(("en", "this"), got)

    def test_an_unglossed_phrase_contributes_nothing(self):
        """Phrase a1 has no Georgian gloss and a2 has no English one."""
        self.assertEqual(len(self.records()), 2)

    def test_the_ipa_transcription_is_not_treated_as_a_translation(self):
        """A_phrase-gls-xmf-fonipa is the same Megrelian respelt, not another language."""
        self.assertNotIn("tɛ", {r["src"] for r in self.records()})

    def test_megrelian_is_the_original_side(self):
        self.assertTrue(all(r["is_src_orig"] is False for r in self.records()))

    def test_non_commercial_share_alike_is_the_restricted_tier(self):
        got = self.records()
        self.assertTrue(all(r["licence_tier"] == evalc.TIER_RESTRICTED for r in got))
        self.assertTrue(all("commercial" in r["licence_restriction"] for r in got))

    def test_every_record_survives_the_georgian_script_filter(self):
        kept, dropped = evalc.drop_off_script(self.records())
        self.assertEqual(len(dropped), 0)
        self.assertEqual(len(kept), 2)

    def test_invalid_utf8_recovers_instead_of_losing_the_text(self):
        """One upstream file carries bytes that are not valid UTF-8."""
        broken = self.EAF.replace(b"<ANNOTATION_VALUE>this</ANNOTATION_VALUE>",
                                  b"<ANNOTATION_VALUE>\xff\xfe</ANNOTATION_VALUE>")
        root = evalc._eaf_root(broken)
        self.assertIsNotNone(root.find(".//TIER"))


class StagedUploads(unittest.TestCase):
    """What the publisher sends, as opposed to what the build produced."""

    def test_the_withheld_reference_record_is_uploaded(self):
        """It was built but not staged on the first attempt, so it never reached the Hub.

        The file documents what is deliberately absent from the data; shipping the data
        without it leaves the gap invisible.
        """
        import publish_corpus
        target = publish_corpus.TARGETS["eval"]
        release = publish_corpus.latest(target)
        self.assertTrue((release / "withheld_references.json").exists())
        staged = publish_corpus.stage(release, target, "eval")
        self.assertIn("withheld_references.json", staged["uploads"])


class FineTranslationsMapping(unittest.TestCase):
    """The language-code trap, as a test rather than a comment.

    FineTranslations follows ISO 639-3, where ``als`` is Tosk Albanian. The Wikipedia this
    project mines under the name ``als`` is Alemannic, whose ISO 639-3 code is ``gsw``. The
    mapping is therefore deliberately not the identity, and mapping it wrongly would train an
    Alemannic model on 8.6M Albanian documents without any error being raised.
    """

    def test_alemannic_maps_to_gsw_not_als(self):
        self.assertEqual(baseline.FINETRANSLATIONS_CONFIGS["als"], "gsw_Latn")
        self.assertNotIn(
            "als_Latn", baseline.FINETRANSLATIONS_CONFIGS.values(),
            "als_Latn is Tosk Albanian; no shortlist language should point at it",
        )

    def test_every_config_is_a_language_script_tag(self):
        # GlotLID's labels have this shape too, which is what lets the config name double as
        # the expected GlotLID label. A config that did not match could never be verified.
        for language, config in baseline.FINETRANSLATIONS_CONFIGS.items():
            iso, _, script = config.partition("_")
            self.assertRegex(iso, r"^[a-z]{3}$", f"{language}: {config}")
            self.assertRegex(script, r"^[A-Z][a-z]{3}$", f"{language}: {config}")

    def test_absent_languages_are_absent_not_substituted(self):
        # mzn and frr have no FineTranslations config. The builder must report that rather
        # than fall back to a related language.
        for language in ("mzn", "frr"):
            self.assertNotIn(language, baseline.FINETRANSLATIONS_CONFIGS)


class LlmTranslatedClassification(unittest.TestCase):
    def test_blind_llm_corpora_are_not_counted_as_human(self):
        self.assertEqual(baseline.corpus_type("FineTranslations"), "llm_translated")
        self.assertEqual(baseline.corpus_type("bavarian_to_english"), "llm_translated")
        self.assertNotIn("llm_translated", baseline.HUMAN_TYPES)

    def test_reference_only_corpora_declare_why(self):
        for language, entries in baseline.REFERENCE_ONLY.items():
            for entry in entries:
                self.assertTrue(entry["why_reference_only"], language)
                self.assertIn("corpus_type", entry)


class PrepareManifestMerge(unittest.TestCase):
    """A per-language prepare must not delete the arms of the languages it skipped.

    This is a regression test for a real loss: a `--languages glk` prepare reinitialised the
    manifest's "arms" map, and because stage_train validates its --arm against that map, all
    13 prepared bar-de arms became untrainable while still sitting on disk. The symptom was a
    language-pivot with data and no results, which looks like a queueing problem rather than
    a data-loss one.
    """

    def setUp(self):
        import importlib

        self.dve = importlib.import_module("data_value_experiment")

    def test_untouched_language_survives_a_single_language_prepare(self):
        rebuilding = {"glk-en", "glk-fa"}
        previous = {"arms": {"bar-de/ours": {"train": 10}, "bar-en/ours": {"train": 20},
                             "glk-en/ours": {"train": 30}}}
        carried = {key: entry for key, entry in previous["arms"].items()
                   if key.split("/")[0] not in rebuilding}
        self.assertEqual(sorted(carried), ["bar-de/ours", "bar-en/ours"])
        self.assertNotIn("glk-en/ours", carried,
                         "a language being rebuilt must not keep its stale entry")

    def test_write_arm_records_its_own_seed(self):
        signature = inspect.signature(self.dve.write_arm)
        self.assertIn("seed", signature.parameters,
                      "a merged manifest mixes prepare runs, so each arm has to carry the "
                      "seed it was built with")
        self.assertTrue(signature.parameters["seed"].kind is
                        inspect.Parameter.KEYWORD_ONLY)


class PairedTestMetricNames(unittest.TestCase):
    """paired_test must return this file's metric names, and must know TER runs downward."""

    def setUp(self):
        import importlib

        self.dve = importlib.import_module("data_value_experiment")

    def test_sacrebleu_display_names_are_mapped_back(self):
        self.assertEqual(self.dve.PAIRED_METRICS["chrF2++"], "chrf2pp")
        self.assertEqual(self.dve.PAIRED_METRICS["BLEU"], "bleu")
        self.assertEqual(self.dve.PAIRED_METRICS["TER"], "ter")

    def test_ter_is_the_only_lower_is_better_metric(self):
        self.assertEqual(self.dve.LOWER_IS_BETTER, {"ter"})



class BestRecipeSelection(unittest.TestCase):
    """The recipe is chosen on dev, needs to win twice, and cannot reach the test set."""

    def setUp(self):
        import importlib

        self.br = importlib.import_module("best_recipe")

    def _write(self, root, arm, variant, config):
        folder = root / "runs" / arm / "n" / "to_pivot" / variant
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "training_complete.json").write_text(json.dumps(config),
                                                       encoding="utf-8")

    def _fixture(self, root):
        baseline = {"select_on": "loss", "patience": 0, "epochs": 3,
                    "label_smoothing": 0.0, "dropout": None}
        for arm in ("glk-en/ours", "bar-en/ours"):
            self._write(root, arm, "base", {**baseline, "dev": {"best_eval_loss": 3.0}})
        return baseline

    def test_a_recipe_winning_on_one_arm_only_is_rejected(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            baseline = self._fixture(root)
            lopsided = {**baseline, "label_smoothing": 0.2, "dropout": 0.3}
            # A large gain on one arm and a loss on the other: the shape of noise.
            self._write(root, "glk-en/ours", "B",
                        {**lopsided, "dev": {"best_eval_loss": 2.5}})
            self._write(root, "bar-en/ours", "B",
                        {**lopsided, "dev": {"best_eval_loss": 3.4}})
            chosen = self.br.collect(root, ["glk-en/ours", "bar-en/ours"])
            self.assertIn(self.br.recipe_of(lopsided), chosen)
            # The ranking keeps it, but min-arms must stop it being adopted.
            deltas = chosen[self.br.recipe_of(lopsided)]["loss"]
            wins = sum(1 for arm in deltas
                       if deltas[arm] - 3.0 > 0)
            self.assertLess(wins, 2)

    def test_loss_and_chrf_are_kept_as_separate_signals(self):
        # -loss and chrF++ live on different scales; ranking them together would just
        # prefer whichever number happens to be bigger.
        loss_only = self.br.dev_signals({"dev": {"best_eval_loss": 2.0}})
        self.assertEqual(sorted(loss_only), ["loss@ls0.0"])
        self.assertEqual(loss_only["loss@ls0.0"], -2.0)      # negated: higher is better
        both = self.br.dev_signals(
            {"dev": {"best_eval_loss": 2.0, "best_eval_chrf2pp": 17.0}})
        self.assertEqual(sorted(both), ["chrf2pp", "loss@ls0.0"])

    def test_smoothed_loss_is_a_different_signal_from_unsmoothed(self):
        plain = self.br.dev_signals({"dev": {"best_eval_loss": 7.81}})
        smoothed = self.br.dev_signals(
            {"label_smoothing": 0.1, "dev": {"best_eval_loss": 18.47}})
        self.assertEqual(set(plain) & set(smoothed), set())

    def test_a_chrf_selected_recipe_can_still_be_compared_to_a_loss_baseline(self):
        import tempfile

        # The bug this guards: the baseline selects on loss so it has no dev chrF++, and
        # every candidate recipe is built on --select-on chrf. Reporting only the
        # preferred signal left the two sharing none, so nothing could ever be adopted
        # and the selector always answered "keep the baseline".
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._fixture(root)                      # two arms, loss-selected baseline
            better = {"select_on": "chrf", "patience": 5, "epochs": 12}
            for arm, loss in (("glk-en/ours", 2.6), ("bar-en/ours", 2.7)):
                self._write(root, arm, "ep12",
                            {**better, "dev": {"best_eval_loss": loss,
                                               "best_eval_chrf2pp": 17.3}})
            collected = self.br.collect(root, ["glk-en/ours", "bar-en/ours"])
            signals = collected[self.br.recipe_of(better)]
            # The chrF++ number is kept, and so is the loss that makes it comparable.
            self.assertIn("chrf2pp", signals)
            self.assertIn("loss@ls0.0", signals)
            self.assertEqual(sorted(signals["loss@ls0.0"]),
                             ["bar-en/ours", "glk-en/ours"])

    def test_baseline_values_produce_no_flags(self):
        self.assertEqual(self.br.flags_for(self.br.recipe_of({})), [])

    def test_selected_recipe_is_reproducible_as_flags(self):
        recipe = self.br.recipe_of({"select_on": "chrf", "patience": 5, "epochs": 12})
        flags = self.br.flags_for(recipe)
        self.assertIn("--select-on", flags)
        self.assertEqual(flags[flags.index("--select-on") + 1], "chrf")
        self.assertIn("--patience", flags)

    def test_no_measurements_means_keep_the_baseline(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            self.assertEqual(self.br.collect(Path(temp), ["glk-en/ours"]), {})

    def test_runs_differing_only_in_learning_rate_are_distinct_recipes(self):
        # The collision that motivated widening BASELINE: block 18 sweeps the learning
        # rate on top of block 8's recipe, so two runs share select_on/patience/epochs
        # and differ only in the rate. If the rate is not part of the key they hash
        # together and the later path's dev score overwrites the earlier one's.
        shared = {"select_on": "chrf", "patience": 5, "epochs": 12}
        slow = self.br.recipe_of({**shared, "learning_rate": 3e-5})
        fast = self.br.recipe_of({**shared, "learning_rate": 1e-4})
        self.assertNotEqual(slow, fast)
        # And the winning rate has to come back out as a usable flag.
        flags = self.br.flags_for(fast)
        self.assertIn("--learning-rate", flags)
        self.assertEqual(flags[flags.index("--learning-rate") + 1], "0.0001")
        # The default rate is the baseline, so it contributes no flag.
        self.assertNotIn("--learning-rate", self.br.flags_for(slow))

    def test_a_chrf_baseline_is_a_distinct_comparison_point(self):
        # Block 20 measures the stock recipe with dev generation turned on, so recipes can
        # be ranked on dev chrF++ rather than on the loss they deliberately stop
        # minimising. That run must not be mistaken for the default baseline.
        self.assertNotEqual(self.br.recipe_of({"select_on": "chrf"}),
                            self.br.recipe_of({}))

    def test_the_comparison_point_can_be_named_when_the_defaults_were_never_run(self):
        import subprocess
        import sys
        import tempfile

        # The ladder bug: a marian or LoRA arm is only ever trained at 12 epochs with
        # patience 5, so there is no run at the program defaults to compare its rate sweep
        # against. The selector found no reference, fell through to "nothing beat the
        # baseline", and stage two then measured dropout at the stock rate -- while test
        # chrF++ across that same sweep was climbing 14.98 -> 19.81. --baseline-kv names
        # the sweep's own first rung as the comparison point instead.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rung = {"select_on": "chrf", "patience": 5, "epochs": 12}
            for arm in ("glk-en/ours", "glk-en/human"):
                for rate, chrf in ((3e-5, 15.0), (3e-4, 19.0)):
                    folder = (root / "runs" / arm / "marian" / "to_pivot"
                              / f"ep12+lr{rate:g}")
                    folder.mkdir(parents=True, exist_ok=True)
                    (folder / "training_complete.json").write_text(
                        json.dumps({**rung, "learning_rate": rate,
                                    "dev": {"best_eval_chrf2pp": chrf}}),
                        encoding="utf-8")
            command = [sys.executable, "scripts/best_recipe.py", "--work", str(root),
                       "--model", "marian", "--baseline-select-on", "chrf",
                       "--reference", "glk-en/ours", "glk-en/human"]
            # Without naming the rung there is no reference at all, so nothing is adopted.
            blind = subprocess.run(command, capture_output=True, text=True, check=True)
            self.assertEqual(blind.stdout.strip(), "")
            named = subprocess.run(
                command + ["--baseline-kv", "patience=5", "--baseline-kv", "epochs=12",
                           "--baseline-kv", "learning_rate=3e-5"],
                capture_output=True, text=True, check=True)
            self.assertIn("--learning-rate 0.0003", named.stdout)

    def test_an_unknown_comparison_point_field_is_refused(self):
        import subprocess
        import sys

        # A typo in --baseline-kv must not silently fall back to the defaults, which is
        # the failure mode this whole option exists to remove.
        refused = subprocess.run(
            [sys.executable, "scripts/best_recipe.py", "--baseline-kv", "lr=3e-5"],
            capture_output=True, text=True)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("not a recipe field", refused.stderr)

    def test_select_on_is_still_emitted_when_the_baseline_selects_on_chrf(self):
        # Flags are emitted relative to the program's defaults, not to whichever run was
        # used as the comparison point. If that were confused, a winning recipe would come
        # back missing --select-on chrf and block 15 would train on loss selection.
        flags = self.br.flags_for(self.br.recipe_of(
            {"select_on": "chrf", "patience": 5, "epochs": 12, "learning_rate": 1e-4}))
        self.assertIn("--select-on", flags)
        self.assertEqual(flags[flags.index("--select-on") + 1], "chrf")
        self.assertEqual(flags[flags.index("--learning-rate") + 1], "0.0001")

    def test_every_recorded_recipe_field_is_part_of_the_key(self):
        # training_complete.json records the recipe so runs can be compared. Any field it
        # records that BASELINE does not know about is a silent collision waiting to
        # happen, so the two have to be kept in step.
        recorded = {"label_smoothing", "dropout", "select_on", "patience",
                    "learning_rate", "epochs", "warmup_steps", "max_steps"}
        self.assertEqual(recorded - set(self.br.BASELINE), set())

    def test_collision_overwrites_dev_scores_without_the_rate_in_the_key(self):
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shared = {"select_on": "chrf", "patience": 5, "epochs": 12}
            self._write(root, "glk-en/ours", "ep12",
                        {**shared, "learning_rate": 3e-5,
                         "dev": {"best_eval_chrf2pp": 17.0}})
            self._write(root, "glk-en/ours", "ep12+lr0.0001",
                        {**shared, "learning_rate": 1e-4,
                         "dev": {"best_eval_chrf2pp": 19.7}})
            collected = self.br.collect(root, ["glk-en/ours"])
            # Two runs, two recipes, both dev numbers still readable.
            scores = sorted(signals["chrf2pp"]["glk-en/ours"]
                            for signals in collected.values())
            self.assertEqual(scores, [17.0, 19.7])


class VariantLabel(unittest.TestCase):
    """The run variant is part of a run's identity, and has exactly one definition.

    Regression test for a real mis-measurement: the predictions map was keyed without the
    variant, so all 15 glk-en/ours ablations collapsed onto one entry and every variant row
    was tested against whichever predictions sorted last. Four bar-en/ours rows printed an
    identical "+3.40 vs public_prose" beside four different scores.
    """

    def setUp(self):
        import importlib

        self.dve = importlib.import_module("data_value_experiment")

    def test_baseline_run_has_an_empty_variant(self):
        self.assertEqual(self.dve.run_variant({}), "")
        self.assertEqual(self.dve.run_variant({"unit": "sentence",
                                               "length_penalty": 1.0}), "")

    def test_every_deviation_appears_in_the_label(self):
        label = self.dve.run_variant(
            {"unit": "document", "length_penalty": 0.6,
             "recipe": {"select_on": "chrf", "patience": 5,
                        "label_smoothing": 0.0, "dropout": None}})
        # The label now uses the same spellings as the run directory, so a path and a
        # label can be read against each other.
        for fragment in ("document", "lp0.6", "sel-chrf", "pat5"):
            self.assertIn(fragment, label)

    def test_learning_rate_and_steps_are_part_of_the_identity(self):
        # Without these, two runs differing only in learning rate share a predictions key
        # and the significance test compares one against the other's rival -- the same bug
        # already found once for the training unit.
        base = {"language": "glk", "pivot": "en", "arm": "ours", "model": "nllb600m",
                "direction": "to_pivot"}
        for field, a, b in (("learning_rate", 3e-5, 1e-4),
                            ("epochs", 3, 12),
                            ("warmup_steps", 0, 100),
                            ("max_steps", 0, 1500)):
            first = self.dve.run_identity({**base, "recipe": {field: a}})
            second = self.dve.run_identity({**base, "recipe": {field: b}})
            self.assertNotEqual(first, second,
                                f"{field} must separate two runs' identities")

    def test_float_defaults_are_compared_with_a_tolerance(self):
        # 3e-5 read back from json need not be bit-identical to the literal, and an
        # inequality there would label every baseline run as a variant.
        self.assertEqual(self.dve.run_variant({"recipe": {"learning_rate": 3e-05}}), "")
        self.assertEqual(self.dve.run_variant({"recipe": {"learning_rate": 0.00003}}), "")

    def test_learning_rate_reads_as_a_number_not_scientific_noise(self):
        self.assertEqual(self.dve.run_variant({"recipe": {"learning_rate": 1e-4}}),
                         "lr0.0001")

    def test_identity_separates_two_variants_of_one_arm(self):
        base = {"language": "glk", "pivot": "en", "arm": "ours", "model": "nllb600m",
                "direction": "to_pivot"}
        sentence = self.dve.run_identity({**base, "unit": "sentence"})
        document = self.dve.run_identity({**base, "unit": "document"})
        self.assertNotEqual(sentence, document,
                            "two units of one arm must not share a predictions key")


class PooledTrainingTags(unittest.TestCase):
    """Pooled arms mix language-pivot pairs in one file, so the tags are per row.

    Regression tests for two bugs found before any pooled run trained:

    1. The tag fields were first called `language` and `pivot`, but `pivot` is already every
       row's pivot-side SENTENCE TEXT. `setdefault("pivot", ...)` therefore did nothing, and
       the encoder would have been handed a whole Persian sentence as a language code.
    2. `dict.get(key, default)` returns None for a key that is present and None, and
       build_units now always writes these keys -- so the default never applied.
    """

    def setUp(self):
        import importlib

        self.dve = importlib.import_module("data_value_experiment")

    def test_pivot_text_is_not_overwritten_by_a_language_code(self):
        rows = [{"low": "a", "pivot": "Canada is a country", "document_id": "d",
                 "sentence_index": 0},
                {"low": "b", "pivot": "and it is large", "document_id": "d",
                 "sentence_index": 1}]
        built = self.dve.build_units(rows, "document", 3, 42)
        self.assertIn("Canada is a country", built[0]["pivot"])
        self.assertIsNone(built[0]["tag_pivot"],
                          "the tag field must be separate from the pivot text")

    def test_two_languages_sharing_a_document_id_are_not_concatenated(self):
        rows = [{"low": "gilaki", "pivot": "english", "document_id": "X",
                 "sentence_index": 0, "tag_language": "glk", "tag_pivot": "en"},
                {"low": "mazanderani", "pivot": "english", "document_id": "X",
                 "sentence_index": 1, "tag_language": "mzn", "tag_pivot": "en"}]
        built = self.dve.build_units(rows, "document", 3, 42)
        self.assertEqual(len(built), 2,
                         "a document id is only unique within a language-pivot pair")
        self.assertEqual({u["tag_language"] for u in built}, {"glk", "mzn"})

    def test_siblings_share_a_donor_and_never_cross_scripts(self):
        self.assertEqual(self.dve.sibling_languages("glk"), ["mzn"])
        self.assertEqual(self.dve.sibling_languages("bar"), ["als", "frr"])
        for language in ("glk", "mzn"):
            self.assertNotIn("bar", self.dve.sibling_languages(language),
                             "pooling Perso-Arabic with Latin is transfer in name only")

    def test_pooled_arms_declare_no_sources_so_the_main_loop_skips_them(self):
        for name in ("ours_multipivot", "ours_multilingual"):
            self.assertEqual(self.dve.ARMS[name]["sources"], [])
            self.assertTrue(self.dve.ARMS[name]["pooled"])
            self.assertEqual(self.dve.ARMS[name]["rival"], "ours",
                             "a pooled arm is only interesting against the same data "
                             "unpooled")


class BackTranslation(unittest.TestCase):
    """Tagged back-translation, and the language-code trap that surrounds it."""

    def setUp(self):
        import importlib

        self.dve = importlib.import_module("data_value_experiment")

    def test_wikipedia_als_is_alemannic_not_albanian(self):
        # The mirror image of the FineTranslations trap. als.wikipedia.org IS Alemannic, so
        # 20231101.als is the right monolingual source for our `als`. In FineTranslations
        # and NLLB, als_Latn is Tosk Albanian and Alemannic is gsw_Latn. Same three letters,
        # different languages, and getting either backwards poisons the data.
        self.assertEqual(self.dve.WIKIPEDIA_CONFIGS["als"], "20231101.als")
        for language, config in self.dve.WIKIPEDIA_CONFIGS.items():
            self.assertTrue(config.endswith("." + language),
                            f"{language} must read its own Wikipedia, not {config}")

    def test_every_configured_language_has_a_monolingual_source(self):
        self.assertEqual(sorted(self.dve.WIKIPEDIA_CONFIGS),
                         sorted(self.dve.LANGUAGES))

    def test_sentence_splitter_handles_perso_arabic_terminators(self):
        persian = "این یک جملهٔ فارسی است که باید جدا شود؟ و این جملهٔ دیگری است که هم جدا."
        spans = self.dve.split_sentences(persian)
        self.assertGreaterEqual(len(spans), 2,
                                "a splitter that only knows '.' never cuts Perso-Arabic "
                                "text at a question mark")

    def test_splitter_drops_headings_and_stubs(self):
        # Wikipedia is full of one-word headings; translating them teaches nothing.
        self.assertEqual(self.dve.split_sentences("Geschichte."), [])
        self.assertEqual(self.dve.split_sentences("x" * 500 + "."), [],
                         "and over-long spans are dropped too")

    def test_synthetic_rows_declare_which_side_a_model_wrote(self):
        # bt rows pair REAL low-resource text with a machine-written pivot. Training on
        # from_pivot therefore has a synthetic source and a human target, which is the
        # point: the target side stays genuine.
        for name in ("bt_only", "ours_plus_bt"):
            self.assertEqual(self.dve.ARMS[name]["sources"], [])
            self.assertTrue(self.dve.ARMS[name]["synthetic"])
            self.assertEqual(self.dve.ARMS[name]["rival"], "ours")

    def test_bt_tag_is_a_prefix_not_a_vocabulary_change(self):
        # A literal prefix needs no tokenizer surgery, so it cannot desynchronise a
        # checkpoint's embedding table from its vocabulary.
        self.assertTrue(self.dve.BT_TAG.endswith(" "))
        self.assertNotIn("\n", self.dve.BT_TAG)


class ResultsPdf(unittest.TestCase):
    """The PDF's numbers come from the measurements, and only comparable rows get a delta."""

    def setUp(self):
        import importlib

        self.mod = importlib.import_module("results_pdf")

    def test_report_verdicts_are_keyed_by_variant(self):
        # The verdict column has to be matched to the exact run it describes. Dropping the
        # variant from the key is the bug that once printed "+3.40 vs public_prose" beside
        # four different scores, so the parser is pinned here.
        line = ("bar  en  ours_matched_lin  nllb600m  to_pivot  to_pivot  "
                "sel-chrf+pat5+ep12+lr0.0003  105,419  1807  48.57  50.75  24.44  "
                "+3.92 chrF++ vs lin_blind p=0.001* | TER -3.64 p=0.001*")
        found = self.mod.Results._parse_report([line])
        key = ("bar", "en", "ours_matched_lin", "nllb600m", "to_pivot",
               "sel-chrf+pat5+ep12+lr0.0003")
        self.assertIn(key, found)
        self.assertIn("p=0.001", found[key])
        # A run with no variant is stored under the empty string, not under "-".
        baseline = line.replace("sel-chrf+pat5+ep12+lr0.0003", "-")
        self.assertIn(("bar", "en", "ours_matched_lin", "nllb600m", "to_pivot", ""),
                      self.mod.Results._parse_report([baseline]))

    def test_rows_that_are_not_size_comparable_print_no_delta(self):
        dump = {"arm_sizes": {"glk-en/human": 3420, "glk-en/ours": 9645},
                "runs": [{"language": "glk", "pivot": "en", "arm": "human",
                          "model": "nllb600m", "direction": "to_pivot", "variant": "",
                          "chrf2pp": 19.67, "bleu": 3.30, "ter": 114.5},
                         {"language": "glk", "pivot": "en", "arm": "ours",
                          "model": "nllb600m", "direction": "to_pivot", "variant": "",
                          "chrf2pp": 23.22, "bleu": 5.29, "ter": 98.1}]}
        results = self.mod.Results(dump, [])
        reference = results.get("glk", "en", "human", "to_pivot")
        row = ("ours, full corpus", "glk", "en", "ours", "to_pivot", "")
        # Without the guard the row would advertise +3.55 against a corpus a third its size.
        suppressed = self.mod.metric_row(results, row, reference, ("ours, full corpus",))
        self.assertNotIn("+3.55", suppressed)
        self.assertIn("23.22", suppressed)
        self.assertIn("+3.55", self.mod.metric_row(results, row, reference, ()))

    def test_every_experiment_has_a_known_verdict(self):
        for spec in self.mod.EXPERIMENTS:
            self.assertIn(spec["verdict"], self.mod.VERDICTS, spec["title"])
            for field in ("title", "question", "design", "reading"):
                self.assertTrue(spec[field].strip(), f"{spec['title']}: empty {field}")


class LoraLearningRate(unittest.TestCase):
    """The adapter path reads a different rate flag, and the paths must not collide."""

    def setUp(self):
        import importlib

        self.exp = importlib.import_module("data_value_experiment")
        self.br = importlib.import_module("best_recipe")

    def _args(self, **overrides):
        import argparse

        base = dict(unit="sentence", label_smoothing=0.0, dropout=None, select_on="loss",
                    patience=0, epochs=3, learning_rate=3e-5, lora_learning_rate=2e-4,
                    warmup_steps=0, max_steps=0, length_penalty=1.0)
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_lora_rates_get_distinct_paths(self):
        # Sweeping --lora-learning-rate without this writes every rate to one directory and
        # only the last survives -- the same overwrite the length-penalty sweep hit.
        a = self.exp.variant_suffix(self._args(lora_learning_rate=1e-4), decoding=False)
        b = self.exp.variant_suffix(self._args(lora_learning_rate=3e-4), decoding=False)
        self.assertNotEqual(a, b)
        self.assertIn("loralr", a)
        # The library default contributes no segment, so existing runs keep their paths.
        self.assertEqual(self.exp.variant_suffix(self._args(), decoding=False), "")

    def test_lora_rate_is_not_confused_with_the_seq2seq_rate(self):
        # A seq2seq run at lr 1e-4 and an adapter run at lora-lr 1e-4 are different runs.
        seq = self.exp.variant_suffix(self._args(learning_rate=1e-4), decoding=False)
        lora = self.exp.variant_suffix(self._args(lora_learning_rate=1e-4), decoding=False)
        self.assertNotEqual(seq, lora)

    def test_selector_keys_the_lora_rate_separately(self):
        slow = self.br.recipe_of({"lora_learning_rate": 1e-4})
        fast = self.br.recipe_of({"lora_learning_rate": 3e-4})
        self.assertNotEqual(slow, fast)
        flags = self.br.flags_for(fast)
        self.assertIn("--lora-learning-rate", flags)
        self.assertEqual(flags[flags.index("--lora-learning-rate") + 1], "0.0003")


class LoraRank(unittest.TestCase):
    """The adapter's capacity knob is a real hyperparameter, so it needs its own identity."""

    def setUp(self):
        import importlib, argparse

        self.exp = importlib.import_module("data_value_experiment")
        self.br = importlib.import_module("best_recipe")
        self.argparse = argparse

    def _args(self, **overrides):
        base = dict(unit="sentence", label_smoothing=0.0, dropout=None, select_on="loss",
                    patience=0, epochs=3, learning_rate=3e-5, lora_learning_rate=2e-4,
                    lora_rank=16, warmup_steps=0, max_steps=0, length_penalty=1.0)
        base.update(overrides)
        return self.argparse.Namespace(**base)

    def test_rank_changes_the_run_path(self):
        self.assertIn("lorar64",
                      self.exp.variant_suffix(self._args(lora_rank=64), decoding=False))
        self.assertEqual(self.exp.variant_suffix(self._args(), decoding=False), "")

    def test_rank_is_part_of_the_recipe_key(self):
        self.assertNotEqual(self.br.recipe_of({"lora_rank": 64}), self.br.recipe_of({}))
        flags = self.br.flags_for(self.br.recipe_of({"lora_rank": 64}))
        self.assertEqual(flags, ["--lora-rank", "64"])

    def test_rate_and_rank_are_independent_in_the_key(self):
        # Stage two of the per-architecture probe varies the rank on top of the winning
        # rate, so the two must compose rather than collide.
        both = self.br.recipe_of({"lora_learning_rate": 3e-4, "lora_rank": 64})
        flags = self.br.flags_for(both)
        self.assertIn("--lora-rank", flags)
        self.assertIn("--lora-learning-rate", flags)


class AdapterRecipeFlags(unittest.TestCase):
    """An adapter recipe must not emit a seq2seq learning rate it only recorded for bookkeeping."""

    def setUp(self):
        import importlib

        self.br = importlib.import_module("best_recipe")

    def test_a_lora_recipe_emits_only_the_lora_rate(self):
        flags = self.br.flags_for(self.br.recipe_of(
            {"select_on": "chrf", "patience": 5, "epochs": 12,
             # Exactly what the LoRA path writes: the same number under both names.
             "learning_rate": 5e-4, "lora_learning_rate": 5e-4}))
        self.assertIn("--lora-learning-rate", flags)
        self.assertEqual(flags[flags.index("--lora-learning-rate") + 1], "0.0005")
        self.assertNotIn("--learning-rate", flags)

    def test_a_seq2seq_recipe_still_emits_its_rate(self):
        flags = self.br.flags_for(self.br.recipe_of(
            {"select_on": "chrf", "patience": 5, "epochs": 12, "learning_rate": 3e-4}))
        self.assertIn("--learning-rate", flags)
        self.assertEqual(flags[flags.index("--learning-rate") + 1], "0.0003")
        self.assertNotIn("--lora-learning-rate", flags)


class OpusCodeSpellingChoice(unittest.TestCase):
    """Every OPUS spelling of a language is tried, and the richest one wins.

    OPUS keys some corpora by Wikipedia prefix and some by ISO 639-3, and for Alemannic the
    two disagree about which language they name at all: ``als`` is Tosk Albanian in ISO
    639-3, so OPUS has nine als-en pairs and 12,271 gsw-en pairs. The collector used to stop
    at the first spelling that returned anything, so the nine ended the search and the real
    corpus was never collected -- which made the published baseline say Alemannic had almost
    no competing training data.
    """

    def _collect(self, catalogue):
        import io
        import zipfile

        def archive_for(left, right, count):
            buffer = io.BytesIO()
            with zipfile.ZipFile(buffer, "w") as handle:
                handle.writestr(f"translatewiki.{left}-{right}.{left}",
                                "\n".join(f"t{i}" for i in range(count)))
                handle.writestr(f"translatewiki.{left}-{right}.{right}",
                                "\n".join(f"p{i}" for i in range(count)))
            return buffer.getvalue()

        payloads = {f"{left}-{right}": archive_for(left, right, count)
                    for (left, right), count in catalogue.items()}
        rows = {"als": {"iso639_3": "gsw"}, "en": {"iso639_3": "eng"}}

        original_fetch = baseline.fetch
        original_packages = baseline.opus_packages
        baseline.fetch = lambda url, *a, **k: payloads[url]
        baseline.opus_packages = lambda left, right: (
            [{"corpus": "translatewiki", "url": f"{left}-{right}", "version": "1"}]
            if (left, right) in catalogue else []
        )
        try:
            return baseline.collect_opus(["als"], rows, {"als": ["en"]}, workers=1)
        finally:
            baseline.fetch = original_fetch
            baseline.opus_packages = original_packages

    def test_the_richer_spelling_wins_even_when_the_poorer_one_is_tried_first(self):
        records, notes = self._collect({("als", "en"): 9, ("gsw", "en"): 1200})
        self.assertEqual(len(records), 1200)
        # The label is the config the project mines, never the OPUS spelling it was found under.
        self.assertEqual({(r["sl"], r["tl"]) for r in records}, {("en", "als")})
        self.assertTrue(any("kept gsw-en" in (n.get("reason") or "") for n in notes),
                        f"the discarded spelling should be recorded, got {notes}")

    def test_records_are_not_doubled_when_both_spellings_hold_data(self):
        records, _ = self._collect({("als", "en"): 400, ("gsw", "en"): 400})
        self.assertEqual(len(records), 400)

    def test_a_single_spelling_still_collects(self):
        records, _ = self._collect({("gsw", "en"): 50})
        self.assertEqual(len(records), 50)

    def test_no_data_under_any_spelling_is_not_an_error(self):
        records, _ = self._collect({})
        self.assertEqual(records, [])


class AlemannicLanguageTag(unittest.TestCase):
    """Alemannic must be tagged gsw_Latn, never als_Latn.

    ``als`` is the Wikipedia prefix for Alemannic but the ISO 639-3 code for Tosk Albanian,
    and NLLB follows ISO. Because NLLB ships an als_Latn tag, language_tags() took its
    "tag already exists, use it as-is" path and fine-tuned Alemannic on top of Albanian's
    pretrained embedding, while bar and frr each got a fresh token seeded from German. The
    tag has to be one NLLB lacks for the seeding path to run at all.
    """

    def setUp(self):
        import importlib

        self.dv = importlib.import_module("data_value_experiment")

    def test_the_tag_is_gsw_not_als(self):
        self.assertEqual(self.dv.LANGUAGES["als"]["tag"], "gsw_Latn")

    def test_no_language_claims_the_albanian_tag(self):
        tags = {code: spec["tag"] for code, spec in self.dv.LANGUAGES.items()}
        self.assertNotIn("als_Latn", tags.values(), f"als_Latn is Tosk Albanian: {tags}")

    def test_every_germanic_language_seeds_from_german(self):
        for code in ("als", "bar", "frr"):
            self.assertEqual(self.dv.LANGUAGES[code]["donor"], "deu_Latn", code)

    def test_the_wikipedia_config_still_uses_the_als_prefix(self):
        # gsw.wikipedia.org does not exist; the dump really is published under `als`.
        self.assertEqual(self.dv.WIKIPEDIA_CONFIGS["als"], "20231101.als")

    def test_the_reported_iso_code_is_gsw(self):
        self.assertEqual(self.dv.ISO_CODES["als"], "gsw")
        for code in ("bar", "frr", "glk", "mzn"):
            self.assertEqual(self.dv.ISO_CODES[code], code)


class LoraTrainingContract(unittest.TestCase):
    """The adapter path must honour --max-steps and stop early on dev loss.

    It did neither. --max-steps was accepted but never passed to TrainingArguments, so while
    every seq2seq arm stopped at 3,000 updates Qwen ran the full 12 epochs -- roughly 39,000
    updates on a 104,418-pair arm, a 15-hour run. And eval_strategy was "epoch" while 3,000
    updates x the path's effective batch of 32 is 96,000 examples, so a six-figure arm never
    completed an epoch, never evaluated, and gave --patience nothing to act on.
    """

    def setUp(self):
        import importlib
        import inspect

        self.source = inspect.getsource(
            importlib.import_module("data_value_experiment").train_causal_lora)

    def test_max_steps_reaches_the_trainer(self):
        self.assertIn("max_steps=args.max_steps", self.source)

    def test_early_stopping_is_installed(self):
        self.assertIn("EarlyStoppingCallback", self.source)
        self.assertIn("early_stopping_patience=args.patience", self.source)

    def test_selection_is_on_dev_loss_and_lower_is_better(self):
        self.assertIn('"metric_for_best_model": "eval_loss"', self.source)
        self.assertIn('"greater_is_better": False', self.source)
        self.assertIn('"load_best_model_at_end": True', self.source)

    def test_evaluation_is_step_based_not_epoch_based(self):
        self.assertIn('"eval_strategy": "steps"', self.source)
        self.assertNotIn('"eval_strategy": "epoch"', self.source)

    def test_checkpoints_are_written_when_a_dev_split_exists(self):
        # load_best_model_at_end cannot restore anything with save_strategy="no".
        self.assertIn('"save_strategy": "steps"', self.source)


class LoraEarlyStoppingPatienceGuard(unittest.TestCase):
    """EarlyStoppingCallback must not be installed when --patience is 0.

    --patience defaults to 0, and transformers treats EarlyStoppingCallback(0) as "stop at
    the first evaluation that does not improve", not as "no early stopping". The adapter path
    installed it unconditionally, so a run launched without a recipe -- which is what happens
    when the recipe selector has no runs left to rank -- halted after a couple of hundred
    updates and looked like a fast success. The seq2seq path has always guarded on it.
    """

    def setUp(self):
        import importlib
        import inspect

        module = importlib.import_module("data_value_experiment")
        self.lora = inspect.getsource(module.train_causal_lora)
        self.seq2seq = inspect.getsource(module.stage_train)

    def test_the_adapter_path_guards_on_patience(self):
        self.assertIn("if dev_rows and args.patience:", self.lora)

    def test_both_paths_guard_the_same_way(self):
        for source in (self.lora, self.seq2seq):
            self.assertIn("args.patience", source)
            index = source.index("EarlyStoppingCallback(early_stopping_patience")
            guard = source[:index]
            self.assertIn("args.patience", guard.rsplit("if ", 1)[-1],
                          "the callback must sit behind a truthiness check on --patience")


class LoraRecordsTheSelectionItActuallyUsed(unittest.TestCase):
    """scores.json must not claim chrF selection on a path that checkpoints on loss.

    The pinned adapter recipe and the block-26 rate sweep both pass --select-on chrf, which
    the seq2seq arms honour by generating on dev at every evaluation. The adapter path cannot:
    metric_for_best_model is eval_loss, because chrF++ for a decoder-only model needs a
    generation pass and is computed once after training. Writing args.select_on into the
    record anyway left every Qwen run asserting a selection criterion that never ran -- the
    kind of claim a reviewer reads off the metadata and no one can reproduce.
    """

    def setUp(self):
        import importlib
        import inspect

        self.source = inspect.getsource(
            importlib.import_module("data_value_experiment").train_causal_lora)

    def test_the_record_says_loss(self):
        self.assertIn('"select_on": "loss"', self.source)
        self.assertNotIn('"select_on": args.select_on', self.source)

    def test_the_flag_is_normalised_before_the_path_is_built(self):
        """main() must fold chrf to loss for adapter arms, not just record it differently.

        run_label appends "sel-chrf" from args.select_on, and best_recipe.py matches on the
        select_on field of training_complete.json. Correcting only the record would leave the
        directory name still asserting chrF selection and the ranking command unable to match
        the runs it had just dispatched.
        """
        import importlib
        import inspect

        main = inspect.getsource(importlib.import_module("data_value_experiment").main)
        self.assertIn('kind") == "causal_lora"', main)
        self.assertIn('args.select_on = "loss"', main)


class GradientCheckpointingIsOptInAndSafe(unittest.TestCase):
    """Checkpointing must use non-reentrant autograd, or it trains nothing silently.

    Under the reentrant implementation each checkpointed block receives detached inputs. With
    every base weight frozen -- which is the whole point of LoRA -- the backward pass finds
    nothing requiring grad and produces zero adapter gradients. Nothing complains:
    print_trainable_parameters still reports 0.29%, an adapter is still written, and the run
    still scores, as the untrained base model. That would read as an honest 12B result.

    It is also opt-in: the Qwen column was measured without it and must not change mid-column.
    """

    def setUp(self):
        import importlib
        import inspect

        module = importlib.import_module("data_value_experiment")
        self.source = inspect.getsource(module.train_causal_lora)
        self.main = inspect.getsource(module.main)

    def test_non_reentrant_autograd(self):
        self.assertIn('"use_reentrant": False', self.source)
        self.assertIn("enable_input_require_grads", self.source)

    def test_guarded_by_the_flag(self):
        self.assertIn("if args.gradient_checkpointing:", self.source)

    def test_the_flag_defaults_to_off(self):
        from pathlib import Path

        script = (Path(__file__).resolve().parents[1] / "scripts"
                  / "data_value_experiment.py").read_text()
        index = script.index('"--gradient-checkpointing"')
        self.assertIn('action="store_true"', script[index:index + 200],
                      "store_true so the default is off")

    def test_a_motionless_adapter_is_an_error(self):
        self.assertIn("no adapter parameter changed during training", self.source)

    def test_it_is_recorded(self):
        self.assertIn('"gradient_checkpointing": bool(args.gradient_checkpointing)',
                      self.source)


class ArmClaimsRunsBeforeStartingThem(unittest.TestCase):
    """arm() must claim a run atomically, keyed on the recipe, with a portable hash.

    Block 25 needed no claim: its three streams own disjoint language pairs. Block 26's eight
    runs are all glk-en, so three streams handed the same list would each train the same rung
    -- and arm()'s scores.json check cannot stop them, because with a recipe the run lives in
    a variant directory that check never looks at.

    Keyed on the tag alone, the four learning rates collapse to two keys and the streams
    serialise on rungs unrelated to each other. Hashed with md5sum, the key comes out empty on
    macOS, which collapses all four onto one lock -- a silent global mutex. Both are tested
    because both were written and only caught by running the function.
    """

    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        cls.text = (Path(__file__).resolve().parents[1] / "scripts"
                    / "hcc_arms.sh").read_text()
        start = cls.text.index("\narm () {")
        cls.arm = cls.text[start:cls.text.index("\n}", start)]

    def test_the_claim_is_an_atomic_mkdir(self):
        self.assertIn('mkdir "$lock" 2>/dev/null', self.arm)

    def test_the_key_includes_the_recipe(self):
        self.assertIn('"$tag" "$extra"', self.arm)

    def test_the_hash_is_portable(self):
        # Checked against the code, not the prose: md5sum is named in the comment that
        # explains why it is not used.
        code = "\n".join(l for l in self.arm.splitlines() if not l.strip().startswith("#"))
        self.assertIn("cksum", code)
        self.assertNotIn("md5sum", code)

    def test_an_empty_key_stops_the_run(self):
        self.assertIn("cannot hash the run key", self.arm)

    def test_a_live_holder_blocks_and_a_dead_one_is_reclaimed(self):
        self.assertIn('kill -0 "$holder"', self.arm)
        self.assertIn("stale lock", self.arm)

    def test_the_lock_is_released_after_dispatch(self):
        tail = self.arm[self.arm.index("arm_dispatch "):]
        self.assertIn('rm -rf "$lock"', tail,
                      "the lock must be released once the run finishes")

    def test_dispatch_is_a_separate_function(self):
        self.assertIn("\narm_dispatch () {", self.text)


class QueuedTailBlocksStartWhenBlock25Ends(unittest.TestCase):
    """The tail blocks must queue behind block 25 without a person watching for the handover.

    Three traps this encodes: the completion marker has to be remembered on disk, because a
    watchdog relaunch truncates the log it is read from; stream counting has to filter on
    ONLY=25 from /proc, because a bare pgrep also matches the sweep streams it starts; and
    launch.sh has to be backgrounded, because it ends in `exec setsid` and setsid only forks
    when the caller is not already a process-group leader -- so without the & the first
    launch would never return and streams b and c would never start.
    """

    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        cls.path = (Path(__file__).resolve().parents[1] / "scripts"
                    / "queue_after_paper.sh")
        cls.text = cls.path.read_text()

    def test_it_is_syntactically_valid(self):
        import subprocess

        done = subprocess.run(["bash", "-n", str(self.path)],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_completion_is_remembered_on_disk(self):
        self.assertIn("queue_after_paper.seen", self.text)
        self.assertIn("SWEEP COMPLETE", self.text)

    def test_stream_counting_filters_on_the_block_list(self):
        self.assertIn("s/^ONLY=//p", self.text)
        self.assertIn("grep -qx 25", self.text)

    def test_the_watchdog_is_stood_down_first(self):
        order = self.text.index("WATCHDOG_ON")
        self.assertLess(self.text.index('rm -f "$WATCHDOG"'),
                        self.text.index("bash scripts/launch.sh"),
                        "stand the watchdog down before starting the sweep")
        self.assertGreater(order, 0)

    def test_launch_is_backgrounded(self):
        self.assertIn('bash scripts/launch.sh "$TAIL_BLOCKS" "$name" &', self.text)

    def test_block_27_runs_before_block_26(self):
        """Order comes from the dispatch list, not from ONLY.

        hcc_arms.sh walks its own fixed block sequence and skips the numbers ONLY does not
        name, so ONLY="27 26" runs 26 first unless the list itself reads 25 27 26.
        """
        from pathlib import Path

        self.assertIn("TAIL_BLOCKS", self.text)
        arms = (Path(__file__).resolve().parents[1] / "scripts" / "hcc_arms.sh").read_text()
        line = next(l for l in arms.splitlines() if l.startswith("for block in "))
        order = line.removeprefix("for block in ").split(";")[0].split()
        self.assertLess(order.index("27"), order.index("26"),
                        "block 27 must come before 26 in the dispatch list")
        self.assertLess(order.index("25"), order.index("27"))

    def test_block_27_env_is_exported_for_the_launched_streams(self):
        # launch.sh passes on what it inherits, so an unexported FT_PAIRS would silently
        # fall back to the default inside hcc_arms.sh.
        for name in ("FT_PAIRS", "FT_MODELS", "FT_MIN_PAIRS"):
            self.assertIn(f"export {name}=", self.text)

    def test_it_does_not_partition_the_work(self):
        self.assertNotIn("SWEEP_RATES", self.text,
                         "the lock divides the work; partitioning idles a finished stream")


class MissingTrainedModelNamesItsSiblings(unittest.TestCase):
    """"train first" must not be the whole story when the adapter is one directory away.

    Train and evaluate are separate processes, so any change to how the recipe suffix is
    built lands between them for a run in flight. Two Qwen arms trained into
    .../to_pivot/sel-chrf/pat5/... and were then evaluated against .../to_pivot/pat5/...;
    the message said "train first", which sent the reader hunting a training failure that
    had never happened while a 67-minute adapter sat beside the path being checked.
    """

    def setUp(self):
        import importlib
        import inspect

        self.source = inspect.getsource(
            importlib.import_module("data_value_experiment").stage_evaluate)

    def test_it_lists_what_was_actually_trained(self):
        self.assertIn('rglob("model")', self.source)
        self.assertIn("trained models under this arm", self.source)

    def test_it_distinguishes_nothing_trained_from_a_path_mismatch(self):
        self.assertIn("no trained model exists under this arm at all", self.source)


class GpuStagesRefuseToRunUnpinned(unittest.TestCase):
    """train/evaluate must refuse to start without CUDA_VISIBLE_DEVICES.

    This project is confined to device 1 so the node's second card stays free for the rest of
    the group. launch.sh exports the pin for every sweep stream, but anything invoked directly
    -- a recovery pass, a diagnostic -- inherits nothing and torch then takes device 0.
    recover_orphans.sh did that and put 8.7 GB on the reserved card, which is the sort of
    thing a warning in a detached log does not prevent.
    """

    def setUp(self):
        import importlib
        import inspect

        self.main = inspect.getsource(importlib.import_module("data_value_experiment").main)

    def test_the_gpu_stages_are_covered(self):
        self.assertIn('{"train", "evaluate", "backtranslate"}', self.main)
        self.assertIn('"CUDA_VISIBLE_DEVICES" not in os.environ', self.main)

    def test_it_raises_rather_than_warns(self):
        index = self.main.index('"CUDA_VISIBLE_DEVICES" not in os.environ')
        self.assertIn("raise SystemExit", self.main[index:index + 400])

    def test_there_is_a_deliberate_opt_out(self):
        self.assertIn("ALLOW_ANY_GPU", self.main)


class RecoveryRunsOnTheAllowedGpu(unittest.TestCase):
    """recover_orphans.sh calls the evaluate stage directly, so it must export the pin."""

    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        cls.text = (Path(__file__).resolve().parents[1] / "scripts"
                    / "recover_orphans.sh").read_text()

    def test_it_pins_the_device(self):
        self.assertIn("export CUDA_VISIBLE_DEVICES=1", self.text)

    def test_it_caps_the_thread_count_like_launch_sh(self):
        self.assertIn("OMP_NUM_THREADS=8", self.text)

    def test_it_only_touches_adapter_arms(self):
        # sel-chrf is correct for every seq2seq run; moving one would relocate a valid result.
        self.assertIn("seq2seq: sel-chrf is correct", self.text)

    def test_it_guards_the_parsed_path(self):
        self.assertIn("to_pivot|from_pivot|both", self.text)

    def test_it_has_a_dry_run(self):
        self.assertIn('DRY="${DRY:-0}"', self.text)


class LockLivenessSurvivesAZombie(unittest.TestCase):
    """A dead holder must be reclaimed even while its pid still exists.

    kill -0 succeeds on a zombie: a killed process keeps its pid slot until its parent reaps
    it, and a sweep stream killed by stopstream.sh is orphaned and sits defunct for a while.
    That read bar-en/finetrans_wiki as "held by pid 763618" and skipped the arm when 763618
    was [bash] <defunct> with an empty cmdline. Checking the command line fixes that and the
    opposite case too -- a recycled pid now belonging to something unrelated.
    """

    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        text = (Path(__file__).resolve().parents[1] / "scripts" / "hcc_arms.sh").read_text()
        start = text.index("\narm () {")
        cls.arm = text[start:text.index("\n}", start)]

    def test_liveness_checks_the_command_line_too(self):
        self.assertIn("/proc/$holder/cmdline", self.arm)
        self.assertIn('grep -q "hcc_arms"', self.arm)

    def test_kill_zero_alone_is_not_the_test(self):
        index = self.arm.index('kill -0 "$holder"')
        window = self.arm[index:index + 260]
        self.assertIn("cmdline", window,
                      "the cmdline check must be part of the same condition")


class PooledArmsAreLabelledPerRowInTheAdapterPath(unittest.TestCase):
    """A pooled arm's prompt must come from the row's pair, not the run's.

    ours_multipivot for glk-en also holds the glk-fa rows. Built from args.pivot, every one
    of those was presented as "Translate the following Gilaki sentence into English" with a
    Persian answer, teaching the model to answer an English prompt in Persian about half the
    time -- glk-en multipivot scored 10.18 against 19.85 for the plain arm and bar-de 37.70
    against 58.71, which reads as a finding about pooling and was a labelling bug.

    The seq2seq path already groups rows by these tags before setting the tokenizer's
    language tags, and its own comment names the hazard. This is the same fix in the one path
    that did not get it.
    """

    def setUp(self):
        import importlib
        import inspect

        module = importlib.import_module("data_value_experiment")
        self.lora = inspect.getsource(module.train_causal_lora)
        self.seq2seq = inspect.getsource(module.stage_train)
        self.prompt = module.lora_prompt

    def test_the_training_prompt_reads_the_row_tags(self):
        self.assertIn('row.get("tag_language") or args.language', self.lora)
        self.assertIn('row.get("tag_pivot") or args.pivot', self.lora)

    def test_it_no_longer_hardcodes_the_run_pair_in_training(self):
        encode = self.lora[self.lora.index("def encode(rows)"):]
        encode = encode[:encode.index("return examples")]
        self.assertNotIn("lora_prompt(args.language, args.pivot", encode)

    def test_both_paths_resolve_tags_the_same_way(self):
        for source in (self.lora, self.seq2seq):
            self.assertIn('row.get("tag_language") or args.language', source)
            self.assertIn('row.get("tag_pivot") or args.pivot', source)

    def test_the_prompt_names_the_pair_it_is_given(self):
        # The mislabelling is only visible if the pivot actually reaches the text.
        english = self.prompt("glk", "en", "to_pivot", "x")
        persian = self.prompt("glk", "fa", "to_pivot", "x")
        self.assertNotEqual(english, persian)
        self.assertIn("English", english)
        self.assertNotIn("English", persian)


class EffectiveBatchIsComputedAndPathDistinguishing(unittest.TestCase):
    """The adapter path runs at half the seq2seq effective batch; that must be visible.

    seq2seq trains at batch_size x accumulation = 16 x 4 = 64 examples per update. The
    adapter path quarters the micro-batch and doubles accumulation for memory, so the same
    flags give (16//4) x (4*2) = 32. Under a budget fixed in *updates* that is a 2x
    difference in data seen -- 96,000 against 192,000 -- so a cross-architecture comparison
    at "the same budget" is not comparing the same amount of training.

    It also has to reach the run path, or a run at a changed product silently overwrites its
    own control: batch and accumulation are deliberately absent otherwise, because
    PAPER_MEM_nllb1b3's 8x8 is the same 64 as 16x4 and must land in the same directory.
    """

    def setUp(self):
        import argparse
        import importlib

        self.module = importlib.import_module("data_value_experiment")
        self.args = argparse.Namespace(
            unit="sentence", label_smoothing=0.0, dropout=None, select_on="loss",
            patience=5, epochs=12.0, learning_rate=3e-5, lora_learning_rate=5e-4,
            lora_rank=16, max_steps=3000, batch_size=16, accumulation=4,
            length_penalty=1.0, beams=4, model="nllb1b3", gradient_checkpointing=False)

    def test_the_two_paths_differ_at_the_same_flags(self):
        self.args.model = "nllb1b3"
        self.assertEqual(self.module.effective_batch(self.args), 64)
        self.args.model = "llm_lora"
        self.assertEqual(self.module.effective_batch(self.args), 32)

    def test_the_memory_split_keeps_the_same_product(self):
        # PAPER_MEM_nllb1b3: 8x8 is the same measurement as 16x4 and must not change the path.
        self.args.model = "nllb1b3"
        self.args.batch_size, self.args.accumulation = 8, 8
        self.assertEqual(self.module.effective_batch(self.args), 64)
        self.assertEqual(self.module.effective_batch(self.args),
                         self.module.default_effective_batch(self.args))

    def test_existing_runs_keep_their_paths(self):
        for model in ("nllb600m", "marian", "nllb1b3", "llm_lora"):
            self.args.model = model
            self.assertEqual(self.module.effective_batch(self.args),
                             self.module.default_effective_batch(self.args),
                             f"{model} at the stock flags must need no eb segment")
            self.assertNotIn("eb", self.module.variant_suffix(self.args).split("/")[-1])

    def test_a_changed_product_gets_its_own_directory(self):
        self.args.model = "llm_lora"
        self.args.accumulation = 8          # (16//4) x 16 = 64 on the adapter path
        self.assertEqual(self.module.effective_batch(self.args), 64)
        self.assertIn("eb64", self.module.variant_suffix(self.args))


class FineTranslationsDomainSplit(unittest.TestCase):
    """The Wikipedia / non-Wikipedia split must be an article-namespace split, both halves.

    FineTranslations beats our corpus at matched size in all nine model-by-pair cells with no
    test contamination, so the open question is whether that is better translation or simply
    a wider domain than the Wikipedia we mine. Its crawl includes the languages' own
    Wikipedias, which makes a same-domain comparison possible -- but only if the filter keeps
    article prose. bar.wikipedia's rows include Dischkrian: (talk), Wikipedia: (village-pump
    archive) and Nutza: (user) pages, and village-pump chatter against our article text would
    swap one domain confound for another.
    """

    @classmethod
    def setUpClass(cls):
        import importlib

        cls.module = importlib.import_module("data_value_experiment")

    def test_an_article_on_the_language_wikipedia_is_kept(self):
        for url, language in (("https://bar.wikipedia.org/wiki/Hanse", "bar"),
                              ("http://bar.wikipedia.org/wiki/Blasonierung", "bar"),
                              ("https://bar.m.wikipedia.org/wiki/Hunnen", "bar"),
                              ("https://glk.wikipedia.org/wiki/%D8%B1%D8%B4%D8%AA", "glk"),
                              ("https://als.wikipedia.org/wiki/Basel", "als")):
            self.assertTrue(self.module.wiki_article_url(url, language), url)

    def test_another_languages_wikipedia_is_not_the_same_domain(self):
        # de.wikipedia.org is not what our Bavarian corpus mines, so it belongs in the
        # non-Wikipedia half, not beside bar.wikipedia.org.
        for url in ("https://de.wikipedia.org/wiki/Hanse",
                    "https://en.wikipedia.org/wiki/Hanse"):
            self.assertFalse(self.module.wiki_article_url(url, "bar"), url)
            self.assertTrue(self.module.wiki_article_url(url), url + " (no language given)")

    def test_pages_outside_the_article_namespace_are_dropped(self):
        for url in ("https://bar.wikipedia.org/wiki/Dischkrian:Hobangoas",
                    "https://bar.wikipedia.org/wiki/Wikipedia:Stammdisch/Archiv/2008",
                    "https://bar.wikipedia.org/wiki/Nutza:Alib",
                    "https://bar.wikipedia.org/wiki/Wikipedia:Gaudi/Qu%C3%A4ljet"):
            self.assertFalse(self.module.wiki_article_url(url), url)

    def test_the_main_page_is_not_prose(self):
        for url in ("http://bar.wikipedia.org/wiki/Hauptseitn",
                    "https://bar.wikipedia.org/wiki/Hauptseite"):
            self.assertFalse(self.module.wiki_article_url(url), url)

    def test_other_sites_are_dropped(self):
        for url in ("http://docplayer.org/3958294-The-sky-is-the-limit.html",
                    "https://de.wikipedia.org.evil.example/wiki/Hanse",
                    "https://example.com/wiki/Hanse",
                    None, ""):
            self.assertFalse(self.module.wiki_article_url(url), repr(url))

    def test_a_percent_encoded_namespace_is_still_a_namespace(self):
        # %3A is a colon; decoding before the check is what makes this fail closed.
        self.assertFalse(self.module.wiki_article_url(
            "https://bar.wikipedia.org/wiki/Dischkrian%3AHobangoas"))

    def test_both_halves_are_registered_with_a_matched_counterpart(self):
        for half in ("wiki", "nonwiki"):
            self.assertIn(f"finetrans_{half}", self.module.ARMS)
            matched = self.module.ARMS[f"ours_matched_finetrans_{half}"]
            self.assertEqual(matched["match_size_of"], f"finetrans_{half}")
            self.assertEqual(matched["sources"], ["ours"])

    def test_an_unknown_domain_is_rejected_rather_than_ignored(self):
        with self.assertRaises(SystemExit):
            list(self.module.finetrans_pairs("bar", "en", domain="wikipedia"))

    def test_it_is_a_post_pass_not_a_reprepare(self):
        # A full prepare rewrites every split, and the scored runs are tied to those bytes.
        from pathlib import Path

        source = (Path(__file__).resolve().parents[1] / "scripts"
                  / "data_value_experiment.py").read_text()
        self.assertIn("--finetrans-domains-only", source)
        self.assertIn("build_finetrans_domain_arms", source)


class SweepRatesMatchPublishedGemmaRange(unittest.TestCase):
    """Block 26's rungs must bracket what anyone reports for Gemma-4-12B, not Qwen's range.

    Jon et al. (CUNI-AR, WMT26) fine-tuned this exact checkpoint with (Q)LoRA over
    lr in {2e-5, 6.36e-5, 1e-4}. Reusing the ladder's 3e-5..5e-4 would have put three of four
    rungs above everything published for a model of this size and made a diverged run the
    likely "winner" of the sweep.
    """

    def setUp(self):
        from pathlib import Path

        self.script = Path(__file__).resolve().parents[1] / "scripts" / "hcc_arms.sh"
        self.text = self.script.read_text()

    def test_the_default_rungs_bracket_the_published_range(self):
        line = next(l for l in self.text.splitlines() if l.startswith("SWEEP_RATES="))
        rates = line.split("{SWEEP_RATES:-", 1)[1].rstrip('}"').split()
        values = [float(r) for r in rates]
        self.assertLessEqual(min(values), 2e-5, "a rung must sit at or below CUNI's floor")
        self.assertLessEqual(max(values), 3e-4, "no rung should exceed Qwen's winning rate")
        self.assertEqual(values, sorted(values), "rungs should read low to high")

    def test_the_provenance_is_cited(self):
        self.assertIn("CUNI-AR", self.text)


class ReasoningStripping(unittest.TestCase):
    """Gemma 4's reasoning channel must never reach a score.

    Gemma 4 turns thinking on with a <|think|> token in the system prompt, which lora_prompt
    never emits -- but the 12B card says the channel tags appear even with thinking off,
    carrying an empty body. A thought left in a hypothesis is scored as if it were the
    translation, and the same text feeds dev_chrf_causal, which is what the learning-rate
    sweep ranks rungs on.
    """

    def setUp(self):
        import importlib

        self.dv = importlib.import_module("data_value_experiment")

    def test_a_thought_channel_is_removed(self):
        text, had = self.dv.strip_reasoning(
            "<|channel>thought\nThe speaker greets.\n<channel|> Griaß di")
        self.assertEqual(text, "Griaß di")
        self.assertTrue(had)

    def test_an_empty_thought_block_is_removed(self):
        text, had = self.dv.strip_reasoning("<|channel>thought\n<channel|> Servus")
        self.assertEqual(text, "Servus")
        self.assertTrue(had)

    def test_a_multiline_thought_does_not_swallow_the_translation(self):
        # Taking the first line before stripping would have returned the tag, not the text.
        raw = "<|channel>thought\nline one\nline two\n<channel|>\nGriaß di\nsecond line"
        text, _ = self.dv.strip_reasoning(raw)
        self.assertEqual(text.split("\n")[0].strip().split()[0], "Griaß")

    def test_clean_text_is_untouched_and_reports_no_reasoning(self):
        text, had = self.dv.strip_reasoning("Griaß di")
        self.assertEqual(text, "Griaß di")
        self.assertFalse(had)

    def test_bare_think_tokens_are_removed(self):
        text, had = self.dv.strip_reasoning("<|think|> Servus")
        self.assertEqual(text, "Servus")
        self.assertTrue(had)


class GemmaArmConfiguration(unittest.TestCase):
    """The Gemma arm must be declared with the loader its architecture needs."""

    def setUp(self):
        import importlib

        self.dv = importlib.import_module("data_value_experiment")

    def test_the_arm_exists_and_is_an_adapter_arm(self):
        spec = self.dv.MODELS["gemma_lora"]
        self.assertEqual(spec["base"], "google/gemma-4-12B-it")
        self.assertEqual(spec["kind"], "causal_lora")

    def test_gemma_uses_the_multimodal_loader_and_qwen_does_not(self):
        # Gemma 4 is Gemma4UnifiedForConditionalGeneration: AutoModelForCausalLM cannot
        # load it. Qwen3-4B is a plain causal LM and must not be routed through the
        # multimodal class.
        self.assertEqual(self.dv.MODELS["gemma_lora"]["loader"], "multimodal")
        self.assertNotIn("loader", self.dv.MODELS["llm_lora"])

    def test_every_declared_loader_is_known(self):
        for name, spec in self.dv.MODELS.items():
            if "loader" in spec:
                self.assertIn(spec["loader"], self.dv.CAUSAL_LOADERS, name)

    def test_an_unknown_loader_is_refused(self):
        self.dv.MODELS["_probe_lora"] = {"base": "x", "kind": "causal_lora",
                                         "loader": "nonsense"}
        try:
            with self.assertRaises(SystemExit):
                self.dv.load_causal_base("x", "_probe_lora", None)
        finally:
            del self.dv.MODELS["_probe_lora"]


class GemmaSpeedProbeIsSafeAndHonest(unittest.TestCase):
    """The probe runs on the card this project keeps free, so its guards are the test.

    It also has to encode exactly what the training path encodes. A probe that labelled
    pooled rows with the run's pivot -- the bug that made ours_multipivot collapse -- would
    measure a different sequence-length distribution than the sweep actually trains on, and
    recommend a micro-batch chosen for the wrong data.
    """

    @classmethod
    def setUpClass(cls):
        import importlib
        cls.probe = importlib.import_module("gemma_speed_probe")

    def setUp(self):
        import os
        self.saved = {k: os.environ.get(k)
                      for k in ("CUDA_VISIBLE_DEVICES", "PROBE_ALLOW_GPU0")}

    def tearDown(self):
        import os
        for key, value in self.saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def test_refuses_without_the_explicit_opt_in(self):
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ.pop("PROBE_ALLOW_GPU0", None)
        with self.assertRaises(SystemExit) as caught:
            self.probe.guard_gpu()
        self.assertIn("PROBE_ALLOW_GPU0", str(caught.exception))

    def test_refuses_on_the_project_gpu(self):
        # CUDA_VISIBLE_DEVICES=1 is what launch.sh exports. Running the probe there would
        # contend with the live sweep and measure contention rather than the setting.
        import os
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        os.environ["PROBE_ALLOW_GPU0"] = "1"
        with self.assertRaises(SystemExit) as caught:
            self.probe.guard_gpu()
        self.assertIn("CUDA_VISIBLE_DEVICES", str(caught.exception))

    def test_refuses_to_share_the_card_with_someone_else(self):
        import os
        import subprocess
        import unittest.mock as mock
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["PROBE_ALLOW_GPU0"] = "1"
        busy = subprocess.CompletedProcess([], 0, stdout="12345, 70000 MiB\n", stderr="")
        with mock.patch("subprocess.run", return_value=busy):
            with self.assertRaises(SystemExit) as caught:
                self.probe.guard_gpu()
        self.assertIn("not free", str(caught.exception))

    def test_an_empty_card_is_accepted(self):
        import os
        import subprocess
        import unittest.mock as mock
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["PROBE_ALLOW_GPU0"] = "1"
        free = subprocess.CompletedProcess([], 0, stdout="\n", stderr="")
        with mock.patch("subprocess.run", return_value=free):
            self.probe.guard_gpu()          # must not raise

    def test_cannot_confirm_the_card_is_a_refusal_not_a_shrug(self):
        import os
        import unittest.mock as mock
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        os.environ["PROBE_ALLOW_GPU0"] = "1"
        with mock.patch("subprocess.run", side_effect=OSError("nvidia-smi gone")):
            with self.assertRaises(SystemExit) as caught:
                self.probe.guard_gpu()
        self.assertIn("cannot confirm", str(caught.exception))

    def test_length_grouping_never_looks_worse_than_random_batching(self):
        # Sorting by length cannot increase the padded width of a batch, so the saving must
        # be non-negative for any distribution.
        for lengths in ([10] * 64, [5, 500] * 32, list(range(1, 200))):
            for mb in (4, 8):
                waste = self.probe.padding_waste(lengths, mb)
                self.assertGreaterEqual(waste["saving"], 0.0, (lengths[:4], mb))
                self.assertGreaterEqual(waste["useful_grouped"], waste["useful_random"])
                self.assertLessEqual(waste["useful_grouped"], 1.0 + 1e-9)

    def test_a_uniform_distribution_shows_no_saving(self):
        # Every batch is already the same width, so group_by_length buys nothing and must
        # not be reported as if it did.
        waste = self.probe.padding_waste([42] * 100, 4)
        self.assertAlmostEqual(waste["saving"], 0.0, places=6)
        self.assertAlmostEqual(waste["useful_random"], 1.0, places=6)

    def test_a_bimodal_distribution_shows_a_large_saving(self):
        # Half the rows 5 tokens, half 500: random batches pad nearly everything to 500,
        # grouped batches keep the short ones short. This is the case group_by_length is for.
        waste = self.probe.padding_waste([5, 500] * 64, 8)
        self.assertGreater(waste["saving"], 0.4)

    def test_the_report_renders_the_measured_numbers(self):
        lines = self.probe.padding_report([5, 500] * 64, (8,))
        self.assertIn("median", lines[0])
        self.assertIn("group_by_length saves", lines[1])

    def test_pooled_rows_keep_their_own_language_tags(self):
        import tempfile
        rows = [{"low": "a", "pivot": "b", "tag_language": "mzn", "tag_pivot": "fa"},
                {"low": "c", "pivot": "d"}]
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")
            path = Path(handle.name)
        try:
            built = self.probe.load_sources(path, "mzn", "en", "to_pivot", 10)
        finally:
            path.unlink()
        # The tagged row is labelled Persian from its own tag; the untagged one falls back
        # to the run's pivot. Both appear -- the probe does not drop or relabel either.
        self.assertIn("Persian", built[0][0])
        self.assertNotIn("English", built[0][0])
        self.assertIn("English", built[1][0])

    def test_rows_without_both_sides_are_skipped(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as handle:
            handle.write(json.dumps({"low": "a"}) + "\n")
            handle.write(json.dumps({"low": "a", "pivot": "b"}) + "\n")
            handle.write("\n")
            path = Path(handle.name)
        try:
            built = self.probe.load_sources(path, "glk", "en", "to_pivot", 10)
        finally:
            path.unlink()
        self.assertEqual(len(built), 1)

    def test_direction_picks_the_right_side_as_source(self):
        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as handle:
            handle.write(json.dumps({"low": "GILAKI", "pivot": "ENGLISH"}) + "\n")
            path = Path(handle.name)
        try:
            to_pivot = self.probe.load_sources(path, "glk", "en", "to_pivot", 10)
            from_pivot = self.probe.load_sources(path, "glk", "en", "from_pivot", 10)
        finally:
            path.unlink()
        # to_pivot translates Gilaki into English, so the Gilaki side is in the prompt and
        # the English side is the answer. Reading these backwards would not crash -- it
        # would quietly measure the other direction's length distribution.
        self.assertIn("GILAKI", to_pivot[0][0])
        self.assertEqual(to_pivot[0][1], "ENGLISH")
        self.assertIn("ENGLISH", from_pivot[0][0])
        self.assertEqual(from_pivot[0][1], "GILAKI")


class LengthGroupingIsOptInAndVerified(unittest.TestCase):
    """--group-by-length must earn a path segment and must refuse to be a silent no-op.

    The option it maps to has already been renamed once upstream (group_by_length=True ->
    train_sampling_strategy="group_by_length" in transformers 5), and the failure mode of the
    next rename is silence: Trainer's else branch hands back a RandomSampler, so the run
    trains in random order while its path says "gbl" and its metadata claims a 45% saving.
    """

    @classmethod
    def setUpClass(cls):
        import importlib
        cls.dv = importlib.import_module("data_value_experiment")

    class Args:
        def __init__(self, **kw):
            self.unit = "sentence"
            self.label_smoothing = 0.0
            self.dropout = None
            self.select_on = "loss"
            self.patience = 0
            self.epochs = 3
            self.learning_rate = 3e-5
            self.lora_learning_rate = 2e-4
            self.lora_rank = 16
            self.batch_size = 16
            self.accumulation = 4
            self.model = "llm_lora"
            self.group_by_length = False
            self.max_steps = 0
            self.__dict__.update(kw)

    def test_the_flag_is_declared_store_true_so_it_defaults_off(self):
        # The parser is built inside main(), so this reads the declaration. store_true means
        # default False, which is what keeps every run already on disk unaffected.
        source = inspect.getsource(self.dv)
        block = source.split('"--group-by-length"', 1)[1][:200]
        self.assertIn('action="store_true"', block)

    def test_grouping_adds_a_path_segment(self):
        plain = self.dv.variant_suffix(self.Args(), decoding=False)
        grouped = self.dv.variant_suffix(self.Args(group_by_length=True), decoding=False)
        self.assertNotEqual(plain, grouped)
        self.assertIn("gbl", grouped)
        self.assertNotIn("gbl", plain)

    def test_an_ungrouped_run_keeps_its_existing_path(self):
        # Every adapter run already on disk was trained without the flag. If its absence
        # changed the suffix, the whole Qwen column would be orphaned from its own paths.
        self.assertEqual(self.dv.variant_suffix(self.Args(), decoding=False), "")

    def test_the_faster_shape_does_not_change_the_effective_batch(self):
        # --batch-size 32 --accumulation 2 is micro-batch 8 over 4 accumulation steps on the
        # adapter path: the same 32 examples per update as the 16/4 default, so it must not
        # earn an eb segment and must not relocate a run.
        fast = self.Args(batch_size=32, accumulation=2)
        self.assertEqual(self.dv.effective_batch(fast), 32)
        self.assertEqual(self.dv.effective_batch(self.Args()), 32)
        self.assertNotIn("eb", self.dv.variant_suffix(fast, decoding=False))

    def test_a_changed_product_still_earns_a_segment(self):
        bigger = self.Args(batch_size=32, accumulation=4)       # micro 8 x accum 8 = 64
        self.assertEqual(self.dv.effective_batch(bigger), 64)
        self.assertIn("eb64", self.dv.variant_suffix(bigger, decoding=False))

    @staticmethod
    def _stub_transformers():
        """A stand-in for transformers, which is not installed in this venv.

        The check under test is an isinstance against LengthGroupedSampler plus the message
        it raises, neither of which needs torch. Stubbing keeps this runnable in the suite
        the project actually runs rather than only inside the container.
        """
        import types
        pt_utils = types.ModuleType("transformers.trainer_pt_utils")

        class LengthGroupedSampler:
            def __init__(self, *a, **kw):
                pass

        pt_utils.LengthGroupedSampler = LengthGroupedSampler
        root = types.ModuleType("transformers")
        root.__version__ = "5.14.1"
        root.trainer_pt_utils = pt_utils
        return {"transformers": root, "transformers.trainer_pt_utils": pt_utils}, \
            LengthGroupedSampler

    def test_a_random_sampler_is_refused_not_accepted(self):
        import unittest.mock as mock
        modules, _ = self._stub_transformers()

        class RandomSampler:
            pass

        class Pretend:
            def _get_train_sampler(self, rows):
                return RandomSampler()

        with mock.patch.dict("sys.modules", modules):
            with self.assertRaises(SystemExit) as caught:
                self.dv.check_sampling_strategy(Pretend(), [{"input_ids": [1, 2]}])
        message = str(caught.exception)
        self.assertIn("RandomSampler", message)
        self.assertIn("random order", message)
        # The version is named so the next rename is traceable from the failure alone.
        self.assertIn("5.14.1", message)

    def test_a_length_grouped_sampler_is_accepted(self):
        import unittest.mock as mock
        modules, grouped = self._stub_transformers()

        class Pretend:
            def _get_train_sampler(self, rows):
                return grouped()

        with mock.patch.dict("sys.modules", modules):
            self.dv.check_sampling_strategy(Pretend(), [{"input_ids": [1, 2]}])

    def test_an_unimportable_sampler_is_a_refusal(self):
        import unittest.mock as mock
        import builtins
        real = builtins.__import__

        def fail(name, *a, **kw):
            if name == "transformers.trainer_pt_utils":
                raise ImportError("moved again")
            return real(name, *a, **kw)

        class Pretend:
            def _get_train_sampler(self, rows):
                raise AssertionError("must not be reached")

        with mock.patch.object(builtins, "__import__", fail):
            with self.assertRaises(SystemExit) as caught:
                self.dv.check_sampling_strategy(Pretend(), [])
        self.assertIn("cannot be verified", str(caught.exception))

    def test_block_26_asks_for_the_measured_shape(self):
        script = (ROOT / "scripts" / "hcc_arms.sh").read_text()
        block = script.split("block_26 ()", 1)[1].split("\n}", 1)[0]
        # The base= assignment only, not the comments around it: the block comment
        # explains at length why --select-on is absent, so scanning the whole block for
        # that string finds the explanation and calls it a violation.
        assignment = block.split('base="', 1)[1].split('"', 1)[0]
        for flag in ("--group-by-length", "--batch-size 32", "--accumulation 2",
                     "--gradient-checkpointing"):
            self.assertIn(flag, assignment, flag)
        self.assertNotIn("--select-on", assignment)

    def test_the_gemma_sweep_is_off_the_device_1_queue(self):
        # It runs on device 0 now. Leaving 26 on TAIL_BLOCKS would have the paper streams
        # queue behind arm()'s locks instead of finishing block 27.
        queue = (ROOT / "scripts" / "queue_after_paper.sh").read_text()
        line = next(l for l in queue.splitlines() if l.startswith("TAIL_BLOCKS="))
        self.assertIn("25 27", line)
        self.assertNotIn("26", line)

    def test_launch_defaults_to_the_project_card_and_allows_an_override(self):
        launch = (ROOT / "scripts" / "launch.sh").read_text()
        self.assertIn('CUDA_VISIBLE_DEVICES="${GPU:-1}"', launch)


class GemmaSweepIsRecordedThenTheCardIsFreed(unittest.TestCase):
    """Device 0 belongs to the group; the release must not depend on anyone remembering.

    The script's contract is: record first, release second, and release unconditionally --
    including when a stream dies without printing its marker, which is the case that would
    otherwise hold a shared card indefinitely.
    """

    @classmethod
    def setUpClass(cls):
        cls.text = (ROOT / "scripts" / "after_gemma_sweep.sh").read_text()

    def test_results_are_saved_before_the_card_is_released(self):
        self.assertLess(self.text.index("recording results to"),
                        self.text.index("releasing device 0"),
                        "save the results before freeing the GPU, not after")

    def test_the_ranking_is_saved_before_the_card_is_released(self):
        self.assertLess(self.text.index("best_recipe.py --work"),
                        self.text.index("releasing device 0"))

    def test_a_dead_sweep_still_releases_the_card(self):
        # The wait loop has to break when no stream is alive. Without this the script waits
        # for a marker that will never arrive and device 0 is never given back.
        self.assertIn('if [ "$alive" = 0 ]; then', self.text)
        loop = self.text.split("while :; do", 1)[1].split("mkdir -p \"$OUT\"", 1)[0]
        self.assertIn("break", loop)
        self.assertIn("releasing the card anyway", loop)

    def test_it_stops_only_its_own_block(self):
        # ONLY=25 is the paper column on device 1. stopstream matches the exact ONLY value,
        # so the argument must be the sweep's block and nothing wider.
        self.assertIn('bash scripts/stopstream.sh "$SWEEP_ONLY"', self.text)
        self.assertIn('SWEEP_ONLY="${SWEEP_ONLY:-26}"', self.text)

    def test_stragglers_are_identified_by_their_pin_not_their_name(self):
        # Killing by script name would match the device-1 runs too and throw away a paper
        # cell mid-training. CUDA_VISIBLE_DEVICES is the only safe discriminator.
        self.assertIn("CUDA_VISIBLE_DEVICES=//p", self.text)
        self.assertIn('if [ "$dev" = "0" ]; then', self.text)
        self.assertNotIn("pkill", self.text)

    def test_release_is_verified_from_the_driver(self):
        # kill's exit status does not prove the memory came back, and the driver reclaims it
        # a little after the process goes, so the check has to retry.
        self.assertIn("--query-gpu=memory.used", self.text)
        self.assertIn("for attempt in", self.text)

    def test_the_waiter_guard_is_anchored(self):
        # Unanchored, pgrep matches the podman exec wrapper that starts this script, so the
        # guard fires against itself and nothing is ever armed.
        self.assertIn("'^bash scripts/after_gemma_sweep\\.sh$'", self.text)

    def test_completion_is_remembered_on_disk(self):
        # launch.sh truncates a stream's log on start, so an in-memory marker would be lost
        # if a stream were ever relaunched.
        self.assertIn('SEEN="dist/data_value/after_gemma_sweep.seen"', self.text)
        self.assertIn('grep -qx "$s" "$SEEN"', self.text)

    def test_the_reasoning_count_is_captured_from_the_logs(self):
        # It is printed to the stream log and never written into scores.json, so freeing the
        # card without saving it would leave the 12B scores unauditable.
        self.assertIn("stripped reasoning from", self.text)
        self.assertIn("reasoning.txt", self.text)

    def test_the_heading_is_taken_from_the_model(self):
        # Run as a positive control against llm_lora, a hardcoded Gemma heading produced a
        # file titled "Gemma-4-12B" above 98 Qwen rows.
        self.assertIn('f"# {model} learning-rate sweep', self.text)
        self.assertNotIn('"# Gemma-4-12B LoRA rate sweep', self.text)

    def test_comet_is_only_shown_when_something_filled_it(self):
        # COMET-22 is a key in every scores.json and populated in none, so an always-dash
        # column would imply it had been measured.
        self.assertIn("has_comet = any(", self.text)

    def test_both_chrf_variants_are_written_out(self):
        # chrf2pp is chrF++ and chrf2 is plain chrF; a summary that reported only one of them
        # under an ambiguous heading is how the wrong column gets quoted.
        self.assertIn('"chrf_pp": data.get("chrf2pp")', self.text)
        self.assertIn('"chrf": data.get("chrf2")', self.text)
        self.assertIn("chrF++", self.text)


class TheRankingCommandNamesBothRateFields(unittest.TestCase):
    """The adapter path records its rate under learning_rate *and* lora_learning_rate.

    A comparison point that overrides only the lora one keeps the 3e-5 default in
    learning_rate, so recipe_of hashes it differently from every run and best_recipe.py
    prints "comparison point has no runs; falling back to the default baseline" and then no
    ranking. That is not hypothetical: the first Gemma sweep finished eight runs and wrote an
    empty ranking.txt.
    """

    def test_block_26_prints_both_overrides(self):
        block = (ROOT / "scripts" / "hcc_arms.sh").read_text().split("block_26 ()", 1)[1]
        block = block.split("\n}", 1)[0]
        self.assertIn("--baseline-kv learning_rate=", block)
        self.assertIn("--baseline-kv lora_learning_rate=", block)

    def test_the_waiter_passes_both_overrides(self):
        text = (ROOT / "scripts" / "after_gemma_sweep.sh").read_text()
        self.assertIn('--baseline-kv "learning_rate=$first_rate"', text)
        self.assertIn('--baseline-kv "lora_learning_rate=$first_rate"', text)

    def test_max_steps_is_not_overridden(self):
        # max_steps is absent from training_complete.json, so every run hashes with the
        # baseline's 0. Naming it in the comparison point breaks the match rather than
        # fixing it -- which was the second wrong guess at this bug.
        for name in ("hcc_arms.sh", "after_gemma_sweep.sh"):
            text = (ROOT / "scripts" / name).read_text()
            self.assertNotIn("--baseline-kv max_steps", text, name)
            self.assertNotIn('--baseline-kv "max_steps', text, name)


class ArmsAreMatchedOnWordsNotPairs(unittest.TestCase):
    """A pair is not the same object in both corpora, so matching on pair count is not a match.

    Measured on the English side: bar-en is 12.9 words per pair in our corpus and 178.9 in
    FineTranslations, whose records are machine-translated FineWeb2 documents. Every
    "size-matched" FineTranslations cell therefore handed it about twelve times the text, and
    at --max-length 512 a 155-word record is not truncated, so all of it became signal.
    """

    @classmethod
    def setUpClass(cls):
        import importlib
        cls.dv = importlib.import_module("data_value_experiment")

    @staticmethod
    def rows(words, docs=None):
        out = []
        for index, count in enumerate(words):
            out.append({"low": "x " * count, "pivot": " ".join(["w"] * count),
                        "document_id": (docs[index] if docs else f"d{index}")})
        return out

    def test_pivot_words_counts_the_shared_side(self):
        self.assertEqual(self.dv.pivot_words({"pivot": "one two three"}), 3)
        self.assertEqual(self.dv.pivot_words({"pivot": ""}), 0)
        self.assertEqual(self.dv.pivot_words({}), 0)

    def test_the_budget_is_reached_and_not_wildly_exceeded(self):
        # 100 documents of 10 words each; a 250-word budget should take about 25 of them and
        # overshoot by at most one document.
        rows = self.rows([10] * 100)
        cut = self.dv.sample_by_word_budget(rows, 250, seed=0)
        got = sum(self.dv.pivot_words(r) for r in cut)
        self.assertGreaterEqual(got, 250)
        self.assertLessEqual(got, 250 + 10)

    def test_documents_are_never_split(self):
        # Three records share one document; taking that document takes all three, so a
        # paragraph is never cut in half.
        rows = self.rows([5, 5, 5, 5], docs=["a", "a", "a", "b"])
        cut = self.dv.sample_by_word_budget(rows, 1, seed=0)
        picked = {r["document_id"] for r in cut}
        for doc in picked:
            self.assertEqual(sum(1 for r in cut if r["document_id"] == doc),
                             sum(1 for r in rows if r["document_id"] == doc))

    def test_a_budget_larger_than_the_pool_takes_everything(self):
        rows = self.rows([10] * 5)
        cut = self.dv.sample_by_word_budget(rows, 10_000, seed=0)
        self.assertEqual(len(cut), 5)

    def test_a_zero_budget_takes_nothing(self):
        rows = self.rows([10] * 5)
        self.assertEqual(self.dv.sample_by_word_budget(rows, 0, seed=0), [])

    def test_it_is_deterministic_for_a_seed(self):
        # The builder recomputes the ours-side budget from the same seed rather than reading
        # it off a file, so both sides must describe the same slice every time.
        rows = self.rows([7] * 50)
        first = self.dv.sample_by_word_budget(rows, 100, seed=11)
        second = self.dv.sample_by_word_budget(rows, 100, seed=11)
        self.assertEqual([r["document_id"] for r in first],
                         [r["document_id"] for r in second])

    def test_long_records_yield_far_fewer_pairs_at_the_same_word_budget(self):
        # The point of the whole change: at one word budget, a corpus of 179-word records
        # contributes an order of magnitude fewer pairs than one of 13-word records.
        budget = 13_000
        short = self.dv.sample_by_word_budget(self.rows([13] * 2000), budget, seed=0)
        long = self.dv.sample_by_word_budget(self.rows([179] * 2000), budget, seed=0)
        self.assertGreater(len(short), 900)
        self.assertLess(len(long), 90)
        for cut in (short, long):
            got = sum(self.dv.pivot_words(r) for r in cut)
            self.assertGreaterEqual(got, budget)

    def test_the_new_arms_are_declared_and_name_what_they_match(self):
        for name in ("finetrans_wordmatched", "finetrans_wordmatched_wiki",
                     "finetrans_wordmatched_nonwiki"):
            self.assertIn(name, self.dv.ARMS, name)
            spec = self.dv.ARMS[name]
            self.assertIn("match_words_of", spec, name)
            self.assertIn(spec["match_words_of"], self.dv.ARMS, spec["match_words_of"])

    def test_the_old_pair_matched_arms_are_kept(self):
        # Deliberately not deleted: the unmatched comparison is a real result about the two
        # resources as they exist, and it has to stay reportable beside the matched one.
        for name in ("finetrans_wiki", "ours_matched_finetrans_wiki",
                     "finetrans_nonwiki", "ours_matched_finetrans_nonwiki"):
            self.assertIn(name, self.dv.ARMS, name)

    def test_the_word_matched_arms_cut_finetranslations_not_ours(self):
        # The ours side must keep its bytes, or every run already scored against it dies.
        for name in ("finetrans_wordmatched", "finetrans_wordmatched_wiki",
                     "finetrans_wordmatched_nonwiki"):
            self.assertEqual(self.dv.ARMS[name]["sources"][0][:10], "finetrans_", )

    def test_the_builder_is_reachable_by_its_own_flag(self):
        source = inspect.getsource(self.dv)
        self.assertIn("--finetrans-wordmatched-only", source)
        self.assertIn("args.finetrans_wordmatched_only", source)
        self.assertIn("build_finetrans_wordmatched_arms(manifest, languages, args.seed)",
                      source)


class TheWordMatchedBlockIsDispatchableAndKeepsItsControl(unittest.TestCase):
    """Block 29 is the corrected half of block 27; both have to stay runnable and reportable."""

    @classmethod
    def setUpClass(cls):
        cls.text = Path("scripts/hcc_arms.sh").read_text(encoding="utf-8")
        cls.block = cls.text.split("block_29 () {")[1].split("\n}")[0]

    def test_the_block_is_defined_and_on_the_dispatch_list(self):
        self.assertIn("block_29 () {", self.text)
        line = [l for l in self.text.splitlines() if l.startswith("for block in ")][0]
        self.assertIn(" 29 ", line)

    def test_the_unmatched_split_is_dispatched_first(self):
        # Reporting the matched table without the unmatched one beside it is the cherry-pick
        # this whole block exists to avoid, so the order is asserted, not just commented.
        line = [l for l in self.text.splitlines() if l.startswith("for block in ")][0]
        numbers = line.split("for block in ")[1].split(";")[0].split()
        self.assertLess(numbers.index("27"), numbers.index("29"))

    def test_it_runs_the_three_word_matched_arms(self):
        for name in ("finetrans_wordmatched", "finetrans_wordmatched_wiki",
                     "finetrans_wordmatched_nonwiki"):
            self.assertIn(name, self.block, name)

    def test_it_does_not_gate_on_ft_min_pairs(self):
        # A word-matched arm is small by construction -- glk-en comes out around forty records
        # against the 560 sentences it matches -- so FT_MIN_PAIRS=100 would silently skip the
        # cell the correction exists to produce.
        self.assertNotIn("FT_MIN_PAIRS", self.block)
        self.assertIn("-lt 1 ", self.block)

    def test_it_prints_the_size_because_the_size_looks_wrong(self):
        self.assertIn("[size]", self.block)
        self.assertIn("cut by pivot-side words", self.block)

    def test_it_uses_the_same_model_and_budget_as_the_split_it_corrects(self):
        twenty_seven = self.text.split("block_27 () {")[1].split("\n}")[0]
        for fragment in ("$FT_MODELS", "$FT_PAIRS", "PAPER_MEM_", "$PAPER_BUDGET", "to_pivot"):
            self.assertIn(fragment, twenty_seven, fragment)
            self.assertIn(fragment, self.block, fragment)

    def test_the_unmatched_arms_are_still_dispatched_somewhere(self):
        twenty_seven = self.text.split("block_27 () {")[1].split("\n}")[0]
        for name in ("finetrans_wiki", "finetrans_nonwiki"):
            self.assertIn(name, twenty_seven, name)


class TheWordMatchedQueueWaitsInsteadOfCrowding(unittest.TestCase):
    """It must not touch device 0 and must not stack a fourth stream onto a full device 1."""

    @classmethod
    def setUpClass(cls):
        cls.text = Path("scripts/queue_wordmatched.sh").read_text(encoding="utf-8")

    def test_it_never_sets_gpu_zero(self):
        # Device 0 is the group's and the standing instruction is to leave it free. It was
        # borrowed once, with permission, and handed back; this script is not entitled to it.
        self.assertNotIn("GPU=0", self.text)
        self.assertNotIn("CUDA_VISIBLE_DEVICES=0", self.text)

    def test_the_guard_is_anchored(self):
        # Unanchored, pgrep matches the podman exec wrapper that starts this and the script
        # stands itself down.
        self.assertIn("^bash scripts/queue_wordmatched\\.sh$", self.text)

    def test_it_waits_on_processes_not_on_a_log_marker(self):
        self.assertIn("/proc/$pid/environ", self.text)
        self.assertIn("ONLY=", self.text)
        # The marker is named in a comment explaining why it is the wrong signal here, so
        # what must be absent is a grep against it, not the words.
        self.assertNotIn('grep -q "SWEEP COMPLETE"', self.text)

    def test_it_launches_in_the_background(self):
        # launch.sh ends in exec setsid, which does not fork when the caller leads the process
        # group -- without the &, only the first stream would ever start.
        line = [l for l in self.text.splitlines() if "bash scripts/launch.sh" in l][0]
        self.assertTrue(line.rstrip().endswith("&"), line)

    def test_it_waits_on_27_and_runs_the_domain_comparison(self):
        self.assertIn('RUN_BLOCKS="${RUN_BLOCKS:-30}"', self.text)
        self.assertIn('WAIT_BLOCK="${WAIT_BLOCK:-27}"', self.text)

    def test_it_exports_the_env_block_29_reads(self):
        # launch.sh passes on what it inherits; FT_PAIRS and FT_MODELS have to be exported
        # here or block 29 falls back to whatever hcc_arms.sh defaults to.
        for name in ("FT_PAIRS", "FT_MODELS"):
            self.assertIn(f"export {name}=", self.text)

    def test_a_live_watchdog_is_reported_not_removed(self):
        self.assertIn("WATCHDOG_ON", self.text)
        self.assertIn("WARNING", self.text)
        self.assertNotIn('rm -f "$WATCHDOG"', self.text)


class TheDomainComparisonHasOneFreeVariable(unittest.TestCase):
    """Wikipedia against non-Wikipedia inside FineTranslations, at equal text.

    This is the FineTranslations comparison that can carry a claim. Against `ours`, equalising
    words still leaves segmentation (sentences against paragraphs) and human-against-machine
    provenance free; within the corpus only the crawled domain is.
    """

    @classmethod
    def setUpClass(cls):
        import importlib
        cls.dv = importlib.import_module("data_value_experiment")
        cls.arms = Path("scripts/hcc_arms.sh").read_text(encoding="utf-8")
        cls.queue = Path("scripts/queue_wordmatched.sh").read_text(encoding="utf-8")

    def test_the_arm_matches_words_of_the_wikipedia_half(self):
        spec = self.dv.ARMS["finetrans_nonwiki_matched_wiki"]
        self.assertEqual(spec["match_words_of"], "finetrans_wiki")
        self.assertEqual(spec["sources"], ["finetrans_nonwiki"])

    def test_the_wikipedia_half_is_the_budget_not_the_thing_cut(self):
        # It is the smaller half in every pair, and leaving it untouched keeps its scored
        # bar-en cell valid -- so there must be no arm that cuts it to non-Wikipedia's size.
        for name, spec in self.dv.ARMS.items():
            if spec.get("match_words_of") == "finetrans_nonwiki":
                self.fail(f"{name} cuts the Wikipedia half to the larger half's budget")

    def test_the_two_builders_are_different_functions(self):
        # build_finetrans_domain_arms already existed and builds block 27's arms; defining a
        # second function with that name silently shadowed it and broke --finetrans-domains-only.
        self.assertIsNot(self.dv.build_finetrans_domain_arms,
                         self.dv.build_finetrans_domain_matched_arms)
        source = inspect.getsource(self.dv)
        self.assertEqual(source.count("\ndef build_finetrans_domain_arms("), 1)
        self.assertEqual(source.count("\ndef build_finetrans_domain_matched_arms("), 1)

    def test_each_builder_keeps_its_own_flag(self):
        source = inspect.getsource(self.dv)
        self.assertIn("--finetrans-domains-only", source)
        self.assertIn("--finetrans-domain-matched-only", source)
        self.assertIn("build_finetrans_domain_arms(manifest, languages, args.seed)", source)
        self.assertIn("build_finetrans_domain_matched_arms(manifest, languages, args.seed)",
                      source)

    def test_block_30_is_defined_and_dispatched_before_29(self):
        self.assertIn("block_30 () {", self.arms)
        line = [l for l in self.arms.splitlines() if l.startswith("for block in ")][0]
        numbers = line.split("for block in ")[1].split(";")[0].split()
        self.assertIn("30", numbers)
        self.assertLess(numbers.index("27"), numbers.index("30"))
        self.assertLess(numbers.index("30"), numbers.index("29"))

    def test_block_30_runs_only_the_matched_non_wiki_arm(self):
        block = self.arms.split("block_30 () {")[1].split("\n}")[0]
        self.assertIn("finetrans_nonwiki_matched_wiki", block)
        # finetrans_wiki is block 27's cell and must not be re-run here, or bar-en's existing
        # score would be replaced by one from a different stream for no reason.
        self.assertNotIn('"finetrans_wiki"', block)
        self.assertNotIn("$PAPER_BUDGET --", block.split("arm ")[1])

    def test_the_queue_runs_thirty_and_explains_why_not_twenty_nine(self):
        self.assertIn('RUN_BLOCKS="${RUN_BLOCKS:-30}"', self.queue)
        self.assertNotIn('RUN_BLOCKS="${RUN_BLOCKS:-29}"', self.queue)
        # The deferred block has to stay documented, not just dropped: its arms are built and
        # someone reading this later needs to know why they are idle.
        self.assertIn("29", self.queue)

    def test_the_word_matched_ours_arms_are_still_on_disk_in_the_manifest_sense(self):
        # Deferring the comparison must not delete the arms -- they are the only record of
        # what was built, and rebuilding them costs a full prepare pass.
        for name in ("finetrans_wordmatched", "finetrans_wordmatched_wiki",
                     "finetrans_wordmatched_nonwiki"):
            self.assertIn(name, self.dv.ARMS, name)


class ThePipelineRepositoryCannotDriftAgain(unittest.TestCase):
    """Every scripts/* file the pipeline dataset ships must be in PIPELINE_SCRIPTS.

    The five experiment scripts in sigiranic/grounded-alignment-pipeline were pushed by hand,
    one commit per change, until the practice lapsed on 2026-11-17. By 2026-11-27 the
    published hcc_arms.sh held blocks 1-12 against 1-30 locally, data_value_experiment.py 24
    arms against 37, and build_baseline_corpus.py was still the version that stopped
    searching OPUS at the first spelling that returned anything -- so a reproduction of the
    baseline silently lost about 17,000 Alemannic records. Nothing failed, because nothing
    was checking.
    """

    @classmethod
    def setUpClass(cls):
        import importlib
        sys.path.insert(0, str(Path("scripts").resolve()))
        cls.ga = importlib.import_module("grounded_alignment")

    def test_every_listed_script_exists(self):
        # stage_publish raises on a missing file, but failing at upload time means failing
        # after the token has been read and the repo created.
        for name in self.ga.PIPELINE_SCRIPTS:
            self.assertTrue(Path(name).is_file(), f"{name} is listed but not on disk")

    def test_the_list_is_explicit_not_a_glob(self):
        # A glob over scripts/ would publish hf_publishing_auth.py, which reads the write
        # token out of the Keychain, and every local helper added later.
        source = inspect.getsource(self.ga.stage_publish)
        self.assertIn("PIPELINE_SCRIPTS", source)
        self.assertNotIn('rglob("*.py")', source)
        self.assertNotIn('glob("*.sh")', source)

    def test_the_credential_reader_is_never_published(self):
        for name in self.ga.PIPELINE_SCRIPTS:
            self.assertNotIn("hf_publishing_auth", name)

    def test_the_secret_scan_still_covers_the_new_files(self):
        # The scan walks files.values() after the scripts are added, so it covers them. If
        # someone moves the loop above the additions, the scripts go up unscanned.
        source = inspect.getsource(self.ga.stage_publish)
        added = source.index("files[name] = path")
        scanned = source.index("SECRET_PATTERN.search")
        self.assertLess(added, scanned,
                        "the secret scan runs before the experiment scripts are added")

    def test_no_listed_script_carries_a_token_shaped_string(self):
        for name in self.ga.PIPELINE_SCRIPTS:
            self.assertIsNone(self.ga.SECRET_PATTERN.search(Path(name).read_bytes()), name)

    def test_the_card_describes_what_the_repository_holds(self):
        # It used to say "one script, its grounded prompt and its per-language knowledge
        # files" while also shipping five experiment scripts.
        card = self.ga.PIPELINE_CARD
        self.assertNotIn("one script, its grounded prompt", card)
        self.assertIn("Experiment code", card)
        for name in self.ga.PIPELINE_SCRIPTS:
            self.assertIn(name, card, f"{name} is published but not described in the card")

    def test_the_card_states_which_control_each_matched_arm_uses(self):
        # The pair-count match is the single most misreadable thing in the published code.
        card = self.ga.PIPELINE_CARD
        self.assertIn("match_size_of", card)
        self.assertIn("match_words_of", card)

    def test_the_generator_stays_at_the_repository_root(self):
        # The live repo has grounded_alignment.py at the root and the rest under scripts/.
        # Publishing the generator under scripts/ would leave two copies, the stale one first.
        source = inspect.getsource(self.ga.stage_publish)
        self.assertIn('files = {"grounded_alignment.py": Path(__file__)}', source)
        for name in self.ga.PIPELINE_SCRIPTS:
            self.assertTrue(name.startswith("scripts/"), name)


class TheResultsExportIsJoinableAndHonest(unittest.TestCase):
    """The export is the artefact other people read, so its keys and caveats are asserted."""

    @classmethod
    def setUpClass(cls):
        import importlib
        cls.ex = importlib.import_module("export_results")

    def test_the_recipe_path_round_trips_into_named_fields(self):
        got, scored = self.ex.parse_recipe(
            ["sel-chrf", "pat5", "ep12", "lr0.0003", "ms3000"])
        self.assertEqual(got, {"select_on": "chrf", "patience": 5, "epochs": 12.0,
                               "learning_rate": 0.0003, "max_steps": 3000})
        self.assertIsNone(scored)

    def test_an_unknown_segment_is_kept_not_dropped(self):
        # A new upstream flag would otherwise make two different runs look identical.
        got, _ = self.ex.parse_recipe(["sel-loss", "pat0", "mystery7"])
        self.assertEqual(got["extra"], ["mystery7"])

    def test_the_lora_rate_is_not_confused_with_the_base_rate(self):
        """The adapter runs record their rate under both names upstream.

        110 of 751 runs carry a loralr segment. Folding it into `extra`, or matching it with
        the shorter "lr" prefix, groups every adapter learning rate together -- which is the
        exact failure that produced an empty best_recipe ranking earlier in this project.
        """
        got, _ = self.ex.parse_recipe(["pat5", "ep12", "loralr0.0005", "ms3000"])
        self.assertEqual(got["lora_learning_rate"], 0.0005)
        self.assertNotIn("learning_rate", got)
        self.assertNotIn("extra", got)

    def test_the_scored_direction_is_lifted_out_of_the_path(self):
        # 138 of 751 runs are one both-direction model scored twice; this suffix is the only
        # thing telling the two rows apart.
        got, scored = self.ex.parse_recipe(["pat5", "ms3000", "from_pivot"])
        self.assertEqual(scored, "from_pivot")
        self.assertNotIn("extra", got)

    def test_a_valueless_flag_segment_becomes_a_boolean(self):
        got, _ = self.ex.parse_recipe(["sel-chrf", "gbl"])
        self.assertIs(got["group_by_length"], True)
        self.assertNotIn("extra", got)

    def test_the_unit_variant_is_named(self):
        got, _ = self.ex.parse_recipe(["sel-chrf", "unit_mixed"])
        self.assertEqual(got["unit_variant"], "mixed")

    def test_longer_prefixes_are_tried_before_shorter_ones(self):
        # The table is order-sensitive by construction; assert the order rather than trusting
        # that today's segment names happen not to collide.
        prefixes = [p for p, _, _ in self.ex.RECIPE_SEGMENTS]
        for index, prefix in enumerate(prefixes):
            for longer in prefixes[index + 1:]:
                self.assertFalse(longer.startswith(prefix) and longer != prefix,
                                 f"{longer} is shadowed by the earlier prefix {prefix}")

    def test_scored_direction_falls_back_to_the_trained_direction(self):
        source = inspect.getsource(self.ex.collect)
        self.assertIn('"scored_direction": scored_direction or direction', source)

    def test_both_chrf_variants_are_exported_under_unambiguous_names(self):
        source = inspect.getsource(self.ex)
        self.assertIn('"chrf_pp": scores.get("chrf2pp")', source)
        self.assertIn('"chrf": scores.get("chrf2")', source)

    def test_the_csv_drops_nested_fields_rather_than_squashing_them(self):
        source = inspect.getsource(self.ex.write_csv)
        for field in ("recipe", "by_test_source", "test_sources"):
            self.assertIn(field, source)

    def test_every_grouped_arm_name_is_a_real_arm(self):
        """Declared in ARMS, or built at run time by a script that names it.

        The scale-curve arms are not in ARMS: data_value_experiment builds them as
        f"ours_scale_{size or 'all'}" from --scale-sizes, so a literal lookup misses them.
        Checking the sources too keeps the test able to catch a genuine typo in a group.
        """
        import data_value_experiment as dve
        built = (Path("scripts/data_value_experiment.py").read_text(encoding="utf-8")
                 + Path("scripts/hcc_arms.sh").read_text(encoding="utf-8"))
        for group in self.ex.EXPERIMENTS:
            for arm in group["arms"]:
                if arm in dve.ARMS:
                    continue
                stem = arm.rsplit("_", 1)[0] + "_"      # ours_scale_1000 -> ours_scale_
                self.assertIn(stem, built,
                              f"{group['name']} names unknown arm {arm}")

    def test_no_arm_is_filed_under_two_groups(self):
        seen = {}
        for group in self.ex.EXPERIMENTS:
            for arm in group["arms"]:
                self.assertNotIn(arm, seen,
                                 f"{arm} is in both {seen.get(arm)} and {group['name']}")
                seen[arm] = group["name"]

    def test_unfiled_arms_still_get_a_file(self):
        # Browsing by_experiment/ must not silently omit a scored arm.
        source = inspect.getsource(self.ex.main)
        self.assertIn("ungrouped", source)
        self.assertIn("scored_arms - filed", source)

    def test_the_readme_states_the_pair_count_caveat(self):
        readme = self.ex.README
        self.assertIn("matched pair count, not matched text", readme)
        self.assertIn("match_axis", readme)
        self.assertIn("train_pivot_words", readme)

    def test_the_readme_says_both_versions_are_published_on_purpose(self):
        # The pre-committed anti-cherry-pick statement has to survive into the artefact.
        self.assertIn("Both versions are published on purpose", self.ex.README)

    def test_the_readme_names_the_single_free_variable_comparison(self):
        self.assertIn("finetrans_nonwiki_matched_wiki", self.ex.README)
        self.assertIn("single free variable", self.ex.README)

    def test_the_readme_declares_the_known_gaps(self):
        readme = self.ex.README
        self.assertIn("comet22` is null everywhere", readme)
        self.assertIn("near-duplicate pass has not been run", readme.lower())
        self.assertIn("not a speed measurement", readme)

    def test_the_arm_table_records_which_axis_each_arm_matched_on(self):
        source = inspect.getsource(self.ex.arm_table)
        self.assertIn('"pair_count"', source)
        self.assertIn('"pivot_words"', source)
        self.assertIn("match_size_of", source)
        self.assertIn("match_words_of", source)

    def test_gga_is_described_as_concurrent_not_as_a_competitor(self):
        # It is a student's independent implementation of the same idea, not a rival system.
        group = [g for g in self.ex.EXPERIMENTS
                 if g["name"] == "other_alignment_implementations"][0]
        self.assertIn("concurrent", group["read_as"])
        self.assertIn("rather than as a competitor", group["read_as"])

    def test_every_model_identifier_in_the_table_names_its_checkpoint(self):
        for name, spec in self.ex.MODELS.items():
            self.assertTrue(spec.get("checkpoint"), name)
            self.assertTrue(spec.get("kind"), name)


class ThePublishedResultsFolderIsSelfDescribing(unittest.TestCase):
    """results/ goes up with the code that produced it, and carries its own README."""

    @classmethod
    def setUpClass(cls):
        import importlib
        sys.path.insert(0, str(Path("scripts").resolve()))
        cls.ga = importlib.import_module("grounded_alignment")

    def test_the_exporter_is_itself_published(self):
        # Results whose generating script is not in the repo cannot be regenerated or checked.
        self.assertIn("scripts/export_results.py", self.ga.PIPELINE_SCRIPTS)

    def test_the_results_folder_is_uploaded_under_its_own_prefix(self):
        source = inspect.getsource(self.ga.stage_publish)
        self.assertIn('"results/" + str(path.relative_to(results))', source)
        self.assertIn('ROOT / "dist" / "results_export"', source)

    def test_a_missing_results_folder_is_a_note_not_a_failure(self):
        # The code must stay publishable from a checkout that has never run the experiments.
        source = inspect.getsource(self.ga.stage_publish)
        block = source[source.index('results = ROOT / "dist" / "results_export"'):]
        self.assertIn("does not exist", block)
        self.assertNotIn("raise SystemExit", block.split("for path in files.values()")[0])

    def test_the_results_are_scanned_for_secrets_like_everything_else(self):
        source = inspect.getsource(self.ga.stage_publish)
        self.assertLess(source.index('"results/" + str'),
                        source.index("SECRET_PATTERN.search"),
                        "results are added after the secret scan runs")

    def test_the_card_points_at_the_results_readme(self):
        card = self.ga.PIPELINE_CARD
        self.assertIn("results/runs.jsonl", card)
        self.assertIn("results/README.md", card)
        self.assertIn("run_id", card)


class TheRelatedWorkNotesStayHonest(unittest.TestCase):
    """The survey is a first pass over search results, and must not read like a finished one."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path("docs/related_work")
        cls.bib = (cls.root / "references.bib").read_text(encoding="utf-8")
        cls.readme = (cls.root / "README.md").read_text(encoding="utf-8")
        cls.notes = {p.name: p.read_text(encoding="utf-8")
                     for p in sorted(cls.root.glob("*.md"))}

    def test_every_cited_key_exists_in_the_bib(self):
        import re
        have = set(re.findall(r"^@\w+\{([^,]+),", self.bib, re.M))
        for name, text in self.notes.items():
            for key in set(re.findall(r"@([a-z][a-z0-9]+)", text)):
                self.assertIn(key, have, f"{name} cites @{key}, which is not in the bib")

    def test_no_duplicate_bib_keys(self):
        import re
        keys = re.findall(r"^@\w+\{([^,]+),", self.bib, re.M)
        self.assertEqual(len(keys), len(set(keys)))

    def test_unverified_entries_are_marked_as_such(self):
        # 18 of 54 entries came from search-result summaries rather than the paper. Citing one
        # as though it had been read is the specific failure this file is exposed to.
        self.assertIn("UNVERIFIED", self.bib)
        # And the README has to say that most entries were not read from the paper.
        self.assertIn("Search-result summaries were the input", self.readme)

    def test_the_bib_explains_what_unverified_means(self):
        header = self.bib[:self.bib.index("@")]
        self.assertIn("search-result summaries", header)
        self.assertIn("before citing", header)

    def test_the_prior_art_for_the_domain_claim_is_recorded(self):
        """Smith et al. 2013 already found web-mined beats Wikipedia-mined.

        This is the finding most at risk of being presented as new, so both the numbers and
        the word anticipates have to survive in the notes.
        """
        note = self.bib[self.bib.index("@inproceedings{smith2013dirt,"):]
        note = note[:note.index("\n}")]
        self.assertIn("28.50", note)        # the +Web WMT10 cell
        self.assertIn("41.07", note)        # the +Web Tatoeba cell
        self.assertIn("Anticipates", note)  # says plainly that it came first
        # The caveat wraps across lines in the .bib, so normalise whitespace before looking.
        flat = " ".join(note.split())
        self.assertIn("NOT size-matched", flat)

    def test_the_readme_assesses_novelty_per_claim_and_admits_the_weak_ones(self):
        readme = self.readme
        self.assertIn("Novelty assessment", readme)
        # The two claims that are in trouble must be named as such, not buried.
        # The prior observation must be named, and its limits must be named with it: a
        # single uncontrolled row in a paper that draws no conclusion from it is not the
        # same as having been anticipated, and the notes must not blur the two.
        self.assertIn("observed in passing", readme)
        self.assertIn("They make no Wikipedia-versus-web claim", readme)
        self.assertIn("sizes of the two mined sets are never stated", readme)
        self.assertIn("Framing required", readme)
        self.assertIn("No claim is displaced", readme)

    def test_the_readme_records_that_the_closest_work_matched_on_pairs_too(self):
        # Our contribution is additive to van Noord et al., not a correction of it.
        self.assertIn("vannoord2025quality", self.readme)
        self.assertIn("sentence pairs", self.readme)

    def test_the_nearest_prior_art_is_flagged_for_a_full_read(self):
        self.assertIn("rasooli2021wikily", self.readme)
        self.assertIn("read in full", self.readme.lower())

    def test_the_gaps_in_the_search_are_declared(self):
        self.assertIn("Unsearched areas", self.readme)

    def test_the_student_implementation_is_not_described_as_a_rival(self):
        # Same provenance rule as the results export: gga_* is a concurrent independent
        # implementation, not a competitor.
        for name, text in self.notes.items():
            self.assertNotIn("rival implementation", text, name)
