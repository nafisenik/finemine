"""Tests for the FineWiki translation-resource audit."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import lang_audit_build as build  # noqa: E402
import lang_audit_overlap as overlap  # noqa: E402
import lang_audit_sources as audit_sources  # noqa: E402
import shortlist_pivots  # noqa: E402
import stage_audit_extras as extras  # noqa: E402


class CodeReconciliation(unittest.TestCase):
    def setUp(self):
        iso = {
            "part1_to_part3": {"fa": "fas", "de": "deu", "en": "eng", "no": "nor",
                               "sq": "sqi"},
            "codes": {
                "fas": {"name": "Persian", "scope": "M", "part1": "fa", "part2b": "per"},
                "deu": {"name": "German", "scope": "I", "part1": "de", "part2b": "ger"},
                "eng": {"name": "English", "scope": "I", "part1": "en", "part2b": "eng"},
                "glk": {"name": "Gilaki", "scope": "I", "part1": None, "part2b": None},
                "mzn": {"name": "Mazanderani", "scope": "I", "part1": None, "part2b": None},
                "bar": {"name": "Bavarian", "scope": "I", "part1": None, "part2b": None},
                "sgs": {"name": "Samogitian", "scope": "I", "part1": None, "part2b": None},
                "nor": {"name": "Norwegian", "scope": "M", "part1": "no", "part2b": "nor"},
                "nob": {"name": "Norwegian Bokmal", "scope": "I", "part1": "nb", "part2b": "nob"},
                # The als/gsw collision: 'als' is Tosk Albanian, 'gsw' is the Alemannic wiki.
                "als": {"name": "Tosk Albanian", "scope": "I", "part1": None, "part2b": None},
                "gsw": {"name": "Swiss German", "scope": "I", "part1": None, "part2b": None},
                "sqi": {"name": "Albanian", "scope": "M", "part1": "sq", "part2b": "alb"},
            },
        }
        macro = {
            "members": {"fas": ["pes", "prs"], "nor": ["nno", "nob"], "sqi": ["als", "aln"]},
            "individual_to_macro": {"pes": "fas", "prs": "fas", "nob": "nor", "nno": "nor",
                                    "als": "sqi", "aln": "sqi"},
        }
        # Glottolog indexes the member variety 'pes', never the macrolanguage 'fas'.
        glottolog = {"iso_to_glottocode": {"glk": "gila1241", "pes": "west2369",
                                           "deu": "stan1295"}}
        self.index = build.CodeIndex(iso, macro, glottolog)

    def test_macrolanguage_genealogy_falls_back_to_a_named_member(self):
        resolved = self.index.resolve("fa")
        self.assertEqual(resolved["iso639_3"], "fas")
        self.assertEqual(resolved["glottocode"], "west2369")
        self.assertIn("pes", resolved["glottolog_proxy_note"])

    def test_language_with_its_own_glottocode_gets_no_proxy_note(self):
        resolved = self.index.resolve("glk")
        self.assertEqual(resolved["glottocode"], "gila1241")
        self.assertIsNone(resolved["glottolog_proxy_note"])

    def test_two_letter_prefix_resolves_to_three_letter_code(self):
        resolved = self.index.resolve("de")
        self.assertEqual(resolved["iso639_3"], "deu")
        self.assertEqual(resolved["iso639_1"], "de")
        self.assertIsNone(resolved["code_note"])

    def test_three_letter_prefix_is_kept(self):
        for code in ("glk", "mzn", "bar"):
            self.assertEqual(self.index.resolve(code)["iso639_3"], code)

    def test_macrolanguage_members_join_flores_style_codes(self):
        resolved = self.index.resolve("fa")
        self.assertEqual(resolved["iso639_3"], "fas")
        self.assertIn("pes", resolved["code_aliases"])
        self.assertEqual(build._match(set(resolved["code_aliases"]), ["pes_Arab", "deu_Latn"]),
                         ["pes_Arab"])

    def test_nonstandard_prefix_uses_a_documented_override(self):
        resolved = self.index.resolve("bat_smg")
        self.assertEqual(resolved["iso639_3"], "sgs")
        self.assertTrue(resolved["code_note"])

    def test_colliding_prefix_resolves_to_the_wikis_own_language(self):
        # als.wikipedia.org is Alemannic German; ISO 639-3 'als' is Tosk Albanian.
        resolved = self.index.resolve("als")
        self.assertEqual(resolved["iso639_3"], "gsw")
        self.assertTrue(resolved["code_note"])

    def test_colliding_prefix_never_claims_the_other_languages_resources(self):
        resolved = self.index.resolve("als")
        aliases = set(resolved["code_aliases"])
        self.assertNotIn("als", aliases)
        # FLORES-200, FLORES+ and NLLB-200 all publish 'als_Latn' for Tosk Albanian.
        self.assertEqual(build._match(aliases, ["als_Latn", "deu_Latn"]), [])
        # Catalogues that do list Alemannic under its own code still match.
        self.assertEqual(build._match(aliases, ["gsw", "als"]), ["gsw"])

    def test_albanian_still_claims_its_own_flores_entry(self):
        # The fix must not strand Tosk Albanian's evaluation data: sq.wikipedia.org is the
        # Albanian wiki, and 'sqi' is a macrolanguage whose member 'als' owns als_Latn.
        resolved = self.index.resolve("sq")
        self.assertEqual(resolved["iso639_3"], "sqi")
        self.assertEqual(build._match(set(resolved["code_aliases"]), ["als_Latn"]), ["als_Latn"])

    def test_collective_prefix_without_a_code_stays_unmatched(self):
        resolved = self.index.resolve("nah")
        self.assertIsNone(resolved["iso639_3"])
        self.assertTrue(resolved["code_note"])
        self.assertEqual(build._match(set(resolved["code_aliases"]), ["nci_Latn", "deu_Latn"]), [])

    def test_unknown_prefix_does_not_raise(self):
        resolved = self.index.resolve("zzzz")
        self.assertIsNone(resolved["iso639_3"])
        self.assertIn("zzzz", resolved["code_aliases"])

    def test_script_base_strips_script_and_region(self):
        self.assertEqual(build._script_base("pes_Arab"), "pes")
        self.assertEqual(build._script_base("pt-BR"), "pt")
        self.assertEqual(build._script_base("eng"), "eng")

    def test_script_tag_that_carries_the_language_is_not_stripped(self):
        # Google Translate ships 'pa' (Gurmukhi) and 'pa-Arab' (Shahmukhi) separately; the
        # Shahmukhi variety is Western Punjabi, the language of pnb.wikipedia.org.
        self.assertEqual(build._script_base("pa-Arab"), "pnb")
        self.assertEqual(build._match({"pnb"}, ["pa", "pa-Arab"]), ["pa-Arab"])
        # Eastern Punjabi keeps 'pa' and must not also claim the Shahmukhi entry.
        self.assertEqual(build._match({"pan", "pa"}, ["pa", "pa-Arab"]), ["pa"])

    def test_retired_iso_codes_used_by_google_are_mapped(self):
        # Google Translate ships Hebrew as 'iw' and Javanese as 'jw', codes retired in 1989.
        self.assertEqual(build._script_base("iw"), "heb")
        self.assertEqual(build._script_base("jw"), "jav")
        self.assertEqual(build._match({"heb", "he"}, ["iw", "ja"]), ["iw"])

    def test_flores_plus_filipino_code_matches_the_tagalog_wiki(self):
        # FLORES+ renamed FLORES-200's 'tgl_Latn' to 'fil_Latn'.
        self.assertEqual(build._match({"tgl"}, ["fil_Latn"]), ["fil_Latn"])

    def test_matching_is_not_a_prefix_match(self):
        aliases = {"nb", "nob"}
        self.assertEqual(build._match(aliases, ["nso_Latn", "nob_Latn"]), ["nob_Latn"])


class PrefixCollisionsAgainstSitematrix(unittest.TestCase):
    """Re-derive the prefix/code disagreements from the cached sitematrix.

    The Wikimedia sitematrix is authoritative for which language code each wikipedia.org
    subdomain belongs to, so it can confirm the hand-written tables rather than duplicating
    them. If a future snapshot introduces another prefix whose ISO 639-3 meaning differs from
    the wiki's actual language, this fails instead of silently crediting the wrong resources.
    """

    @classmethod
    def setUpClass(cls):
        path = build.CACHE / "sources" / "wikimedia_sitematrix.json"
        iso_path = build.CACHE / "sources" / "iso639_3.json"
        if not path.exists() or not iso_path.exists():
            raise unittest.SkipTest("catalogue snapshots not present")
        sitematrix = json.loads(path.read_text(encoding="utf-8"))["data"]
        cls.languages = sitematrix.get("languages", sitematrix)
        iso = json.loads(iso_path.read_text(encoding="utf-8"))["data"]
        cls.codes = iso.get("codes", iso)

    def _prefix_to_code(self):
        import re

        mapping = {}
        for code, info in self.languages.items():
            url = info.get("wikipedia_url")
            if not url:
                continue
            match = re.match(r"https?://([^.]+)\.wikipedia\.org", url)
            if match:
                mapping.setdefault(match.group(1), code)
        return mapping

    def test_every_colliding_prefix_is_declared(self):
        found = set()
        for prefix, code in self._prefix_to_code().items():
            if prefix == code:
                continue
            prefix_name = (self.codes.get(prefix) or {}).get("name")
            code_name = (self.codes.get(code) or {}).get("name")
            # A collision is a prefix that is a real ISO 639-3 code for another language.
            if prefix_name and code_name and prefix_name != code_name:
                found.add(prefix.replace("-", "_"))
        self.assertEqual(found, build.COLLIDING_PREFIXES)

    def test_overrides_agree_with_the_sitematrix(self):
        mapping = self._prefix_to_code()
        for prefix, (iso3, _note) in build.PREFIX_OVERRIDES.items():
            code = mapping.get(prefix.replace("_", "-")) or mapping.get(prefix)
            if code is None or code == prefix.replace("_", "-") or iso3 is None:
                continue  # Wikimedia offers no distinct code, so the override stands alone.
            self.assertEqual(
                iso3, code,
                f"{prefix}: override says {iso3}, sitematrix says {code}",
            )


class NewickParsing(unittest.TestCase):
    def test_ancestor_paths_are_root_to_leaf(self):
        paths = audit_sources._parse_newick_paths("((a:1,b:1)inner:1,c:1)root:1;")
        self.assertEqual(paths["a"], ["root", "inner", "a"])
        self.assertEqual(paths["c"], ["root", "c"])
        self.assertEqual(paths["root"], ["root"])

    def test_multiple_nesting_levels(self):
        paths = audit_sources._parse_newick_paths("(((x:1)y:1)z:1)top:1;")
        self.assertEqual(paths["x"], ["top", "z", "y", "x"])


class AliasDirectionality(unittest.TestCase):
    """A macrolanguage may claim its members' resources; a member may not claim the parent's."""

    def setUp(self):
        iso = {
            "part1_to_part3": {"ar": "ara", "fa": "fas"},
            "codes": {
                "ara": {"name": "Arabic", "scope": "M", "part1": "ar", "part2b": "ara"},
                "arz": {"name": "Egyptian Arabic", "scope": "I", "part1": None, "part2b": None},
                "fas": {"name": "Persian", "scope": "M", "part1": "fa", "part2b": "per"},
            },
        }
        macro = {
            "members": {"ara": ["arb", "ary", "arz"], "fas": ["pes", "prs"]},
            "individual_to_macro": {"arb": "ara", "ary": "ara", "arz": "ara",
                                    "pes": "fas", "prs": "fas"},
        }
        self.index = build.CodeIndex(iso, macro, {"iso_to_glottocode": {}})

    def test_macrolanguage_claims_its_members(self):
        resolved = self.index.resolve("fa")
        self.assertIn("pes", resolved["code_aliases"])
        self.assertIn("prs", resolved["code_aliases"])

    def test_member_does_not_claim_its_macrolanguage(self):
        resolved = self.index.resolve("arz")
        self.assertEqual(resolved["code_aliases"], ["arz"])
        self.assertNotIn("ara", resolved["code_aliases"])
        self.assertNotIn("ar", resolved["code_aliases"])

    def test_macrolanguage_codes_are_disclosed_separately(self):
        resolved = self.index.resolve("arz")
        self.assertEqual(sorted(resolved["macrolanguage_aliases"]), ["ar", "ara"])

    def test_a_standard_arabic_test_set_does_not_match_egyptian_arabic(self):
        aliases = set(self.index.resolve("arz")["code_aliases"])
        self.assertFalse(build._config_matches("ar-en", aliases))
        self.assertFalse(build._config_matches("arb_Arab", aliases))
        self.assertTrue(build._config_matches("arz_Arab", aliases))

    def test_pair_configs_match_either_side(self):
        aliases = {"glk"}
        self.assertTrue(build._config_matches("en-glk", aliases))
        self.assertTrue(build._config_matches("glk_en", aliases))
        self.assertFalse(build._config_matches("en-mzn", aliases))

    def test_region_suffixes_are_stripped(self):
        self.assertTrue(build._config_matches("en-ar_EG", {"ar"}))


class BenchmarkTable(unittest.TestCase):
    def setUp(self):
        self.registry = {
            "x/configs": {
                "url": "https://example.invalid/configs",
                "role": "evaluation",
                "declared_access": "open",
                "gated": False,
                "license": "cc-by-4.0",
                "coverage_mode": "configs",
                "note": "n",
                "configs": {
                    "en-glk": {"test": 100, "dev": 20},
                    "glk-fa": {"test": 5},
                    "en-mzn": {"test": 900},
                },
                "card_languages": [],
                "per_language_rows": {},
                "errors": [],
            },
            "x/card": {
                "url": "https://example.invalid/card",
                "role": "training",
                "declared_access": "open",
                "gated": False,
                "license": None,
                "coverage_mode": "card_languages",
                "note": "n",
                "configs": {},
                "card_languages": ["glk", "deu"],
                "per_language_rows": {"train": 6193},
                "errors": [],
            },
            "x/unreadable": {
                "url": "https://example.invalid/unreadable",
                "role": "mixed",
                "declared_access": "gated_terms",
                "gated": "auto",
                "license": None,
                "coverage_mode": "none",
                "note": "n",
                "configs": {},
                "card_languages": ["glk"],
                "per_language_rows": {},
                "errors": [],
            },
        }

    def test_matched_configs_are_summed_and_others_ignored(self):
        table = build.benchmark_table({"glk"}, self.registry, {})
        entry = table["x/configs"]
        self.assertEqual(entry["configs"], ["en-glk", "glk-fa"])
        self.assertEqual(entry["sentences"], {"test": 105, "dev": 20})

    def test_card_coverage_uses_the_per_language_row_count(self):
        table = build.benchmark_table({"glk"}, self.registry, {})
        self.assertTrue(table["x/card"]["covered"])
        self.assertEqual(table["x/card"]["sentences"], {"train": 6193})

    def test_uncovered_language_gets_no_sentences(self):
        table = build.benchmark_table({"nap"}, self.registry, {})
        self.assertFalse(table["x/configs"]["covered"])
        self.assertEqual(table["x/configs"]["sentences"], {})
        self.assertFalse(table["x/card"]["covered"])

    def test_unreadable_repository_records_why_counts_are_missing(self):
        table = build.benchmark_table({"glk"}, self.registry, {})
        entry = table["x/unreadable"]
        self.assertTrue(entry["covered"])
        self.assertEqual(entry["sentences"], {})
        self.assertIn("gated", entry["sentences_unavailable_reason"])

    def test_override_replaces_coverage_and_counts(self):
        table = build.benchmark_table(
            {"glk"}, self.registry,
            {"x/unreadable": {"covered": True, "sentences": {"test": 1000},
                              "counts_measured_from": "an open mirror"}},
        )
        self.assertEqual(table["x/unreadable"]["sentences"], {"test": 1000})
        self.assertEqual(table["x/unreadable"]["counts_measured_from"], "an open mirror")


class CountMirrorsAndSupersededSets(unittest.TestCase):
    """Neither a mirror nor a superseded release may contribute a second sentence count."""

    def test_count_mirror_is_not_reported_as_coverage(self):
        benchmarks = {
            "mteb/flores": {
                "url": "u", "role": "evaluation", "declared_access": "open",
                "coverage_mode": "card_languages", "card_languages": ["glk"],
                "split_roles": {"dev": "dev", "devtest": "test"},
                "per_language_rows": {"glk": {"dev": 997, "devtest": 1012}},
                "note": "mirror", "reports_coverage": False, "configs": {},
            },
            "openlanguagedata/flores_plus": {
                "url": "u", "role": "evaluation", "declared_access": "gated_terms",
                "coverage_mode": "card_languages", "card_languages": ["glk"],
                "split_roles": {}, "per_language_rows": {}, "note": "canonical",
                "configs": {},
            },
        }
        table = build.benchmark_table({"glk"}, benchmarks, {})
        self.assertNotIn("mteb/flores", table)
        self.assertIn("openlanguagedata/flores_plus", table)

    def test_registry_marks_the_flores_mirror_as_a_non_reporting_entry(self):
        entry = next(b for b in audit_sources.BENCHMARK_REGISTRY if b["id"] == "mteb/flores")
        self.assertIs(entry["reports_coverage"], False)
        plus = next(b for b in audit_sources.BENCHMARK_REGISTRY
                    if b["id"] == "openlanguagedata/flores_plus")
        self.assertNotIn("reports_coverage", plus)

    def test_curated_benchmarks_declare_their_overlap(self):
        config = json.loads(
            (ROOT / "configs" / "community_benchmarks.json").read_text(encoding="utf-8")
        )
        entries = {b["id"]: b for b in config["benchmarks"]}
        # NaLiBaSID republishes xSID's Bavarian and Lithuanian sentences.
        self.assertEqual(entries["nalibasid"]["supersedes"], {"xsid": ["bar", "lit"]})
        # Its Bavarian total is the de-duplicated union, not the sum of the parts.
        self.assertEqual(entries["nalibasid"]["test_sentences_by_language"]["bar"], 1694)
        self.assertEqual(entries["xsid"]["test_sentences_by_language"]["bar"], 500)
        for entry in config["benchmarks"]:
            self.assertTrue(entry["counts_measured_from"])
            self.assertTrue(entry.get("revision"))


class TrainingSaturation(unittest.TestCase):
    def test_training_total_combines_opus_benchmarks_and_professional_sets(self):
        row = _row(opus_sentence_pairs_total=1000, benchmark_train_sentences=500,
                   professional_parallel_sentences=863)
        build.add_derived([row])
        self.assertEqual(row["training_sentences_public"], 2363)
        self.assertFalse(row["training_data_saturated"])

    def test_saturation_flag_trips_above_the_documented_threshold(self):
        row = _row(opus_sentence_pairs_total=build.TRAINING_SATURATION_SENTENCES + 1)
        build.add_derived([row])
        self.assertTrue(row["training_data_saturated"])

    def test_abundant_training_data_lowers_the_score(self):
        scarce = _row(finewiki_config="a", in_flores_plus=True, finewiki_articles=50_000,
                      wikipedia_articles_live=50_000, opus_sentence_pairs_total=1_000)
        saturated = _row(finewiki_config="b", in_flores_plus=True, finewiki_articles=50_000,
                         wikipedia_articles_live=50_000,
                         opus_sentence_pairs_total=200_000_000)
        build.add_derived([scarce, saturated])
        self.assertGreater(scarce["opportunity_score"], saturated["opportunity_score"])

    def test_article_threshold_uses_the_finewiki_snapshot_not_the_live_wiki(self):
        row = _row(finewiki_articles=8_000, wikipedia_articles_live=900_000)
        build.add_derived([row])
        self.assertFalse(row["meets_article_threshold"])

    def test_article_ceiling_excludes_very_large_wikis(self):
        # A 1.6M-article wiki such as Egyptian Arabic is an active, well-served community,
        # not the under-served case this audit looks for.
        row = _row(finewiki_articles=build.MAX_ARTICLES_FOR_MINING + 1,
                   wikipedia_articles_live=build.MAX_ARTICLES_FOR_MINING + 1)
        build.add_derived([row])
        self.assertFalse(row["meets_article_threshold"])
        self.assertTrue(row["articles_above_ceiling"])

    def test_article_band_accepts_a_mid_sized_wiki(self):
        row = _row(finewiki_articles=50_000, wikipedia_articles_live=50_000)
        build.add_derived([row])
        self.assertTrue(row["meets_article_threshold"])
        self.assertFalse(row["articles_above_ceiling"])

    def test_professional_data_alone_is_a_weaker_evidence_tier(self):
        row = _row(professional_parallel_sentences=863)
        build.add_derived([row])
        self.assertFalse(row["has_translation_test_set"])
        self.assertTrue(row["has_professional_parallel_data"])
        self.assertEqual(row["evaluation_evidence"], "professional_parallel_only")


class ClassificationPaths(unittest.TestCase):
    def test_direct_tree_path_is_used_when_present(self):
        path, source = build._classification_path(
            "gila1241", {"family_id": "indo1319"}, {"gila1241": ["indo1319", "gila1241"]}
        )
        self.assertEqual(source, "classification_tree")
        self.assertEqual(path, ["indo1319", "gila1241"])

    def test_dialect_level_languoid_borrows_its_language_path(self):
        path, source = build._classification_path(
            "serb1264",
            {"family_id": "indo1319", "language_id": "sout1528"},
            {"sout1528": ["indo1319", "slav1255", "sout1528"]},
        )
        self.assertEqual(source, "via_parent_language")
        self.assertEqual(path[-1], "serb1264")
        self.assertEqual(path[:3], ["indo1319", "slav1255", "sout1528"])

    def test_languoid_with_no_tree_keeps_only_its_family(self):
        path, source = build._classification_path("basq1248", {"family_id": "basq1248"}, {})
        self.assertEqual(source, "family_only")
        self.assertEqual(path, ["basq1248", "basq1248"])

    def test_no_glottocode_gives_an_empty_path(self):
        self.assertEqual(build._classification_path(None, {}, {}), ([], "none"))


class TatoebaIndexing(unittest.TestCase):
    def test_availability_comes_from_the_test_file_listing(self):
        # The tier tables bucket pairs by training size and omit most of the release, so a
        # pair with test data but no training data must still be found.
        tatoeba = {
            "tiers": {},
            "no_test_data": {},
            "test_pairs": {"pairs": ["bar-deu", "eng-sco"]},
        }
        index = build._tatoeba_index(tatoeba)
        self.assertEqual(index["bar"]["test_pairs"], 1)
        self.assertEqual(index["bar"]["test_partners"], ["deu"])
        self.assertEqual(index["sco"]["test_pairs"], 1)
        # No English pair in any tier, so no comparable tier is reported for Bavarian.
        self.assertIsNone(index["bar"]["english"])

    def test_tier_tables_alone_no_longer_imply_a_test_set(self):
        tatoeba = {
            "tiers": {"lowest": {"pairs": {"bar-deu": {"test": 94, "dev": None,
                                                       "train": 500}}}},
            "no_test_data": {},
            "test_pairs": {"pairs": []},
        }
        index = build._tatoeba_index(tatoeba)
        self.assertEqual(index["bar"]["test_pairs"], 0)

    def test_same_language_pairs_are_not_translation_directions(self):
        tatoeba = {"tiers": {}, "no_test_data": {},
                   "test_pairs": {"pairs": ["gsw-gsw", "eng-gsw"]}}
        index = build._tatoeba_index(tatoeba)
        self.assertEqual(index["gsw"]["test_pairs"], 1)
        self.assertEqual(index["gsw"]["test_partners"], ["eng"])

    def test_english_pair_is_recorded_with_its_tier(self):
        tatoeba = {
            "tiers": {
                "higher": {"pairs": {"afr-eng": {"test": 1374, "dev": 1000, "train": 90000}}},
            },
            "no_test_data": {},
            "test_pairs": {"pairs": ["afr-eng"]},
        }
        index = build._tatoeba_index(tatoeba)
        self.assertEqual(index["afr"]["english"]["tier"], "higher")
        self.assertEqual(index["afr"]["english"]["test"], 1374)
        self.assertEqual(index["eng"]["test_pairs"], 1)


class OverlapMath(unittest.TestCase):
    def test_shared_item_counts_and_partner_ranking(self):
        import numpy as np

        order = ["en", "fa", "glk"]
        # en and fa share items 1 and 2; fa and glk share 2 and 3.
        arrays = {
            "en": np.array([1, 2, 5], dtype=np.int64),
            "fa": np.array([1, 2, 3], dtype=np.int64),
            "glk": np.array([2, 3], dtype=np.int64),
        }
        overlap.QID_DIR.mkdir(parents=True, exist_ok=True)
        import tempfile

        with tempfile.TemporaryDirectory() as temp:
            original = overlap.QID_DIR
            overlap.QID_DIR = Path(temp)
            try:
                for name, array in arrays.items():
                    np.save(overlap.QID_DIR / f"{name}.npy", array)
                counted, shared, sizes, distinct = overlap.overlap_matrix(order)
                self.assertEqual(counted, order)
                self.assertEqual(distinct, 4)
                index = {n: i for i, n in enumerate(order)}
                self.assertEqual(shared[index["en"]][index["fa"]], 2)
                self.assertEqual(shared[index["fa"]][index["glk"]], 2)
                self.assertEqual(shared[index["en"]][index["glk"]], 1)
                report = overlap.partner_report(counted, shared, sizes)
                self.assertEqual(report["glk"]["shared_with_en"], 1)
                self.assertEqual(
                    [p["language"] for p in report["glk"]["top_partners_excluding_en"]], ["fa"]
                )
                self.assertEqual(report["glk"]["unique_wikidata_items"], 2)
            finally:
                overlap.QID_DIR = original

    def test_qid_parsing_ignores_blanks_and_deduplicates(self):
        import pyarrow as pa

        column = pa.array(["Q7", "Q7", "", None, "Q12", "notaqid", "Q"])
        parsed = overlap._parse_qids(column)
        self.assertEqual(parsed.tolist(), [7, 12])


def _row(**overrides):
    row = {
        "finewiki_config": "xx",
        "classification_path": ["fam", "sub", "xx"],
        "wikipedia_articles_live": 10_000,
        "finewiki_articles": 10_000,
        "in_google_translate": False,
        "in_microsoft_translator": False,
        "in_nllb200": False,
        "in_madlad400": False,
        "in_flores_plus": False,
        "in_ntrex": False,
        "in_smol_smoldoc": False,
        "in_smol_smolsent": False,
        "in_gatitos": False,
        "in_sacrebleu": False,
        "tatoeba_has_test_set": False,
        "in_community_benchmark": False,
        "opus_sentence_pairs_total": 0,
        "article_overlap": {"top_partners": []},
        "coverage_material_items": 0,
        "coverage_material_partners": [],
        "evaluation_sentences_available": 0,
        "professional_parallel_sentences": 0,
        "benchmark_train_sentences": 0,
        "hub_focused_translation_datasets": 0,
    }
    row.update(overrides)
    return row


class DerivedState(unittest.TestCase):
    def test_anchor_requires_commercial_mt_benchmark_and_size(self):
        anchor = _row(
            finewiki_config="de", in_google_translate=True, in_flores_plus=True,
            wikipedia_articles_live=2_000_000, classification_path=["fam", "sub", "de"],
        )
        small = _row(
            finewiki_config="yy", in_google_translate=True, in_flores_plus=True,
            wikipedia_articles_live=10,
        )
        derived = build.add_derived([anchor, small])
        self.assertEqual(derived["high_resource_anchors"], ["de"])
        self.assertTrue(anchor["is_high_resource_anchor"])
        self.assertFalse(small["is_high_resource_anchor"])

    def test_closest_relative_is_the_anchor_sharing_the_longest_path(self):
        anchor_close = _row(
            finewiki_config="fa", in_google_translate=True, in_flores_plus=True,
            wikipedia_articles_live=1_000_000,
            classification_path=["indo", "iran", "west", "fa"],
        )
        anchor_far = _row(
            finewiki_config="en", in_google_translate=True, in_flores_plus=True,
            wikipedia_articles_live=6_000_000,
            classification_path=["indo", "germ", "en"],
        )
        target = _row(
            finewiki_config="glk",
            classification_path=["indo", "iran", "west", "casp", "glk"],
            article_overlap={"top_partners": [
                {"language": "en", "shared_items": 40_000},
                {"language": "fa", "shared_items": 30_000},
            ]},
        )
        build.add_derived([anchor_close, anchor_far, target])
        self.assertEqual(target["closest_related_high_resource_language"], "fa")
        self.assertEqual(target["closest_relative_shared_classification_nodes"], 3)
        self.assertEqual(target["closest_relative_shared_articles"], 30_000)
        # The best practical pivot is whichever anchor shares the most articles.
        self.assertEqual(target["best_pivot_language"], "en")
        self.assertEqual(target["best_pivot_shared_articles"], 40_000)

    def test_tiers_follow_the_documented_rules(self):
        high = _row(finewiki_config="a", in_google_translate=True, in_flores_plus=True,
                    wikipedia_articles_live=200_000)
        medium = _row(finewiki_config="b", in_nllb200=True)
        low = _row(finewiki_config="c", in_gatitos=True)
        very_low = _row(finewiki_config="d")
        build.add_derived([high, medium, low, very_low])
        self.assertEqual(
            [high["resource_tier"], medium["resource_tier"], low["resource_tier"],
             very_low["resource_tier"]],
            ["high", "medium", "low", "very_low"],
        )

    def test_simple_english_is_excluded_from_the_ranking(self):
        simple = _row(finewiki_config="simple", in_google_translate=True,
                      wikipedia_articles_live=250_000)
        other = _row(finewiki_config="glk")
        build.add_derived([simple, other])
        self.assertIsNone(simple["opportunity_rank"])
        self.assertTrue(simple["excluded_from_ranking_reason"])
        self.assertEqual(other["opportunity_rank"], 1)

    def test_commercial_support_lowers_the_opportunity_score(self):
        served = _row(finewiki_config="a", in_google_translate=True, in_flores_plus=True,
                      wikipedia_articles_live=50_000, opus_sentence_pairs_total=2_000_000)
        underserved = _row(finewiki_config="b", in_flores_plus=True,
                           wikipedia_articles_live=50_000, opus_sentence_pairs_total=500)
        build.add_derived([served, underserved])
        self.assertGreater(underserved["opportunity_score"], served["opportunity_score"])

    def test_test_set_count_and_flags_agree(self):
        row = _row(in_flores_plus=True, in_ntrex=True, tatoeba_has_test_set=True)
        build.add_derived([row])
        self.assertTrue(row["has_translation_test_set"])
        self.assertEqual(row["translation_test_set_count"], 3)


class FlatProjection(unittest.TestCase):
    def test_dictionaries_become_json_strings_in_declared_column_order(self):
        row = _row(
            wiki_prefix="xx", language_name="Example", autonym=None, script_direction="ltr",
            iso639_1=None, iso639_3="xxx", iso639_scope="I", macrolanguage=None,
            code_note=None, code_aliases=["xx", "xxx"], glottocode=None, glottolog_name=None,
            family_id=None, family_name=None, macroarea=None, is_isolate=False,
            classification_depth=3, finewiki_bytes_parquet=1, wikipedia_total_pages=2,
            wikipedia_edits=3, wikipedia_active_editors=4, wikipedia_closed=False,
            unique_wikidata_items=5, languages_sharing_any_article=6,
            shared_articles_with_en=7, top_partner_1=None, top_partner_1_shared_articles=None,
            top_partner_2=None, top_partner_2_shared_articles=None, tatoeba_tier=None,
            in_glot500=False, in_hplt2=False, opus_corpora_count=0, opus_partner_languages=0,
            opus_sentence_pairs_with_en=0,
            machine_translation={"google_translate": {"supported": False}},
            evaluation_sets={"flores_plus": {"available": False}},
            parallel_corpora={"opus": {"corpus_count": 0}},
            hub_presence={"dataset_count": 0, "translation_datasets": []},
            article_coverage={"own_items": 0, "greedy_selection": []},
            benchmarks={}, benchmarks_covering=[], benchmarks_covering_count=0,
            macrolanguage_has_commercial_mt=False,
            coverage_best_partner=None, coverage_best_partner_items=0,
            coverage_material_partner_count=0, coverage_material_share=0.0,
            coverage_ceiling_items=0, coverage_ceiling_share=0.0,
            coverage_items_unique_to_this_wiki=0,
            community_benchmarks=[], hub_datasets=0, hub_translation_datasets=0,
            hub_focused_translation_datasets=0,
        )
        build.add_derived([row])
        flat = build.flat_rows([row])[0]
        self.assertEqual(list(flat), build.COLUMN_ORDER)
        self.assertEqual(json.loads(flat["machine_translation_json"])["google_translate"]
                         ["supported"], False)
        self.assertEqual(json.loads(flat["article_overlap_json"])["top_partners"], [])
        self.assertIsInstance(flat["code_aliases"], list)

    def test_arrow_schema_covers_every_column_once(self):
        schema = build.arrow_schema()
        self.assertEqual(list(schema.names), build.COLUMN_ORDER)
        self.assertEqual(len(set(schema.names)), len(schema.names))


class StagedRebuildBundle(unittest.TestCase):
    """The audit release has to carry enough code to rebuild itself."""

    def test_every_bundled_file_exists_in_the_project(self):
        for path, role in extras.PIPELINE + extras.SUPPORTING:
            with self.subTest(path=path):
                self.assertTrue((ROOT / path).exists(), f"{path} is listed but missing")
                self.assertTrue(role.strip(), f"{path} has no stated role")

    def test_the_bundle_lists_each_file_once(self):
        paths = [path for path, _ in extras.PIPELINE + extras.SUPPORTING]
        self.assertEqual(len(paths), len(set(paths)))

    def test_the_pipeline_covers_the_whole_chain(self):
        listed = {path for path, _ in extras.PIPELINE}
        for required in (
            "scripts/lang_audit_sources.py",
            "scripts/lang_audit_build.py",
            "scripts/shortlist_pivots.py",
            "scripts/build_eval_corpus.py",
            "scripts/build_baseline_corpus.py",
        ):
            self.assertIn(required, listed)

    def test_no_bundled_file_carries_a_credential(self):
        # The publisher refuses to upload these, but failing here names the file.
        import re

        pattern = re.compile(rb"hf_[A-Za-z0-9]{20,}")
        for path, _ in extras.PIPELINE + extras.SUPPORTING:
            with self.subTest(path=path):
                self.assertIsNone(pattern.search((ROOT / path).read_bytes()))

    def test_sources_and_pipeline_scripts_are_run_in_dependency_order(self):
        order = [path for path, _ in extras.PIPELINE]
        self.assertLess(order.index("scripts/lang_audit_sources.py"),
                        order.index("scripts/lang_audit_build.py"))
        self.assertLess(order.index("scripts/lang_audit_build.py"),
                        order.index("scripts/shortlist_pivots.py"))
        self.assertLess(order.index("scripts/shortlist_pivots.py"),
                        order.index("scripts/build_eval_corpus.py"))
        self.assertLess(order.index("scripts/build_eval_corpus.py"),
                        order.index("scripts/build_baseline_corpus.py"))


class SelectedLanguageList(unittest.TestCase):
    """The published selection must agree with the audit it was derived from."""

    @classmethod
    def setUpClass(cls):
        cls.release = shortlist_pivots.latest_release()
        cls.data = extras.selected_languages(cls.release)

    def test_count_matches_the_audit_shortlist(self):
        shortlist = json.loads(
            (self.release / "shortlist.json").read_text(encoding="utf-8")
        )
        self.assertEqual(self.data["count"], shortlist["count"])
        self.assertEqual(
            [entry["finewiki_config"] for entry in self.data["languages"]],
            [entry["finewiki_config"] for entry in shortlist["languages"]],
        )

    def test_every_language_passed_every_gate(self):
        for entry in self.data["languages"]:
            with self.subTest(config=entry["finewiki_config"]):
                gates = entry["selection"]
                self.assertFalse(gates["has_commercial_mt"])
                self.assertNotEqual(gates["evaluation_evidence"], "none")
                self.assertTrue(gates["meets_article_threshold"])
                self.assertFalse(gates["training_data_saturated"])

    def test_every_language_has_english_as_a_pivot(self):
        for entry in self.data["languages"]:
            with self.subTest(config=entry["finewiki_config"]):
                self.assertIn("en", entry["pivots"])
                self.assertNotIn(entry["finewiki_config"], entry["pivots"])

    def test_languages_without_evaluation_data_are_named(self):
        empty = {
            entry["finewiki_config"] for entry in self.data["languages"]
            if entry["evaluation"]["records"] == 0
        }
        self.assertEqual(empty, set(self.data["without_any_test_data"]))
        self.assertEqual(
            self.data["with_evaluation_data"], self.data["count"] - len(empty)
        )

    def test_markdown_names_every_language(self):
        text = extras.selected_languages_markdown(self.data)
        for entry in self.data["languages"]:
            self.assertIn(f"`{entry['finewiki_config']}`", text)


if __name__ == "__main__":
    unittest.main()


class BouquetCoverage(unittest.TestCase):
    """BOUQuET's coverage is read from a file listing, because its data files are gated."""

    @classmethod
    def setUpClass(cls):
        cls.data = audit_sources.load("bouquet")
        release = shortlist_pivots.latest_release()
        cls.rows = shortlist_pivots.load_rows(release)

    def test_every_code_is_a_flores_style_code(self):
        for code in self.data["codes"]:
            self.assertRegex(code, r"^[a-z]{3}_[A-Za-z]{4}$")

    def test_a_language_under_two_scripts_keeps_both_codes(self):
        """The ISO part is what the audit joins on, so both spellings must survive."""
        for iso, codes in self.data["languages"].items():
            self.assertRegex(iso, r"^[a-z]{3}$")
            self.assertTrue(all(c.startswith(iso + "_") for c in codes))

    def test_the_file_listing_covers_fewer_languages_than_the_card_claims(self):
        """The card lists 374 languages; only the ones with benchmark files are covered.

        Trusting the card would credit ~100 languages with a test set they have no files
        for, which is exactly the error this audit exists to avoid.
        """
        self.assertLess(self.data["language_count"], self.data["card_language_count"])

    def test_both_levels_and_both_splits_are_present(self):
        self.assertEqual(self.data["levels"], ["paragraph_level", "sentence_level"])
        self.assertEqual(self.data["splits"], ["dev", "test"])

    def test_the_pagination_was_followed(self):
        """A single tree page caps at 1,000 entries; the benchmark alone has over 4,000."""
        self.assertGreater(self.data["pair_count"], 1000)

    def test_shortlist_languages_match_the_measured_coverage(self):
        """Three of the 22 have BOUQuET; Gilaki and Ladin do not."""
        covered = {iso for iso in ("azb", "wuu", "skr")}
        for iso in covered:
            self.assertIn(iso, self.data["languages"])
        for iso in ("glk", "lld"):
            self.assertNotIn(iso, self.data["languages"])

    def test_the_audit_reports_it_per_language(self):
        for config, expected in (("azb", True), ("wuu", True), ("skr", True),
                                 ("glk", False), ("lld", False)):
            entry = self.rows[config]["benchmarks"]["facebook/bouquet"]
            self.assertEqual(entry["covered"], expected, config)
            self.assertEqual(
                entry["coverage_established_from"],
                "benchmark_data file listing in the gated repository",
            )

    def test_no_sentence_counts_are_claimed(self):
        """Counting would mean reading gated files; coverage must stay reproducible."""
        entry = self.rows["azb"]["benchmarks"]["facebook/bouquet"]
        self.assertEqual(entry["sentences"], {})
