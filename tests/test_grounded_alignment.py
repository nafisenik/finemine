"""Tests for the grounded-alignment pipeline.

Nothing here touches the network or a model endpoint. The parts worth testing are the ones
that decide what goes into a prompt and what is allowed back out of it: segmentation, because
a wrong sentence boundary silently corrupts every pair built from that document; the numbered
round-trip, because a dropped line is the failure mode that looks like success; protected
spans, because translating a deliberately foreign string destroys information; and the
language plan, which three separate bugs got wrong in three different ways.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import grounded_alignment as ga  # noqa: E402


class Segmentation(unittest.TestCase):
    def test_document_rebuilds_from_sentences_and_separators(self):
        text = "Un gatto. Un altro gatto! E poi?"
        sentences, separators = ga.segment(text)
        self.assertEqual(len(sentences), len(separators))
        rebuilt = "".join(s + sep for s, sep in zip(sentences, separators)).strip()
        self.assertEqual(rebuilt, text)

    def test_abbreviation_does_not_end_a_sentence(self):
        sentences, _ = ga.segment("Da Hl. Hippolyt is da Patron.")
        self.assertEqual(sentences, ["Da Hl. Hippolyt is da Patron."])

    def test_text_before_an_abbreviation_is_not_lost(self):
        # The first version advanced the sentence start past the abbreviation as well as the
        # scan position, so "D Kiachn is oid." disappeared from the output entirely.
        sentences, _ = ga.segment("D Kiachn is oid. Da Hl. Hippolyt is da Patron.")
        self.assertEqual(sentences,
                         ["D Kiachn is oid.", "Da Hl. Hippolyt is da Patron."])

    def test_arabic_script_full_stop_splits(self):
        sentences, _ = ga.segment("می نام گیلکه. تو چی نام داری؟")
        self.assertEqual(len(sentences), 2)

    def test_ideographic_full_stop_splits(self):
        sentences, _ = ga.segment("我是上海人。你好。")
        self.assertEqual(len(sentences), 2)

    def test_headings_lists_and_coordinates_are_dropped(self):
        for line in ("# Tehran", "* a list item", "| cell |", "45.1234, 11.9876",
                     "https://example.org/x", "[[link]]"):
            with self.subTest(line=line):
                self.assertFalse(ga.is_prose_line(line))

    def test_prose_survives_the_filter(self):
        self.assertTrue(ga.is_prose_line("Gilan is a province in northern Iran."))

    def test_strip_title_heading_removes_only_the_first_line(self):
        self.assertEqual(ga.strip_title_heading("# Tehran\n\nTehran is a city."),
                         "Tehran is a city.")
        self.assertEqual(ga.strip_title_heading("No heading here."), "No heading here.")


class ProtectedSpans(unittest.TestCase):
    """Foreign-script spans are kept verbatim, but only when a parallel page agrees."""

    def test_han_span_confirmed_by_evidence_is_protected(self):
        spans = ga.protected_spans("شهر 上海 ایران.", ["The city of 上海 in China."],
                                   native={"ARABIC"}, target={"LATIN"})
        self.assertEqual(spans, ["上海"])

    def test_han_span_absent_from_evidence_is_not_protected(self):
        spans = ga.protected_spans("شهر 上海 ایران.", ["The city in China."],
                                   native={"ARABIC"}, target={"LATIN"})
        self.assertEqual(spans, [])

    def test_source_script_is_never_protected(self):
        spans = ga.protected_spans("گیلان ایران.", ["گیلان Gilan."],
                                   native={"ARABIC"}, target={"LATIN"})
        self.assertEqual(spans, [])

    def test_target_script_is_never_protected(self):
        spans = ga.protected_spans("گیلان Gilan.", ["Gilan."],
                                   native={"ARABIC"}, target={"LATIN"})
        self.assertEqual(spans, [])

    def test_georgian_source_protects_han_but_not_its_own_script(self):
        spans = ga.protected_spans("ქალაქი 上海 ჩინეთში.", ["The city 上海 in China."],
                                   native={"GEORGIAN"}, target={"LATIN"})
        self.assertEqual(spans, ["上海"])


class NumberedRoundTrip(unittest.TestCase):
    def test_round_trip(self):
        sentences = ["One.", "Two.", "Three."]
        parsed = ga.parse_numbered(ga.numbered(sentences), len(sentences))
        self.assertEqual(parsed, sentences)

    def test_translation_tags_are_stripped(self):
        parsed = ga.parse_numbered("<TRANSLATION>\n1\tEins.\n2\tZwei.\n</TRANSLATION>", 2)
        self.assertEqual(parsed, ["Eins.", "Zwei."])

    def test_a_merged_sentence_is_rejected(self):
        # Two source sentences answered with one line would silently misalign every
        # following pair, so it has to fail rather than be padded.
        self.assertIsNone(ga.parse_numbered("1\tEins und zwei.", 2))

    def test_an_extra_sentence_is_rejected(self):
        self.assertIsNone(ga.parse_numbered("1\tEins.\n2\tZwei.\n3\tDrei.", 2))

    def test_an_empty_line_is_rejected(self):
        self.assertIsNone(ga.parse_numbered("1\tEins.\n2\t", 2))

    def test_the_formatting_escape_is_honoured(self):
        self.assertIsNone(ga.parse_numbered("ERROR: formatting rule violated", 2))

    def test_dotted_and_bracketed_numbering_both_parse(self):
        self.assertEqual(ga.parse_numbered("1. Eins.\n2) Zwei.", 2), ["Eins.", "Zwei."])


class DocumentChecks(unittest.TestCase):
    def page(self, sentences, language="glk"):
        return {"language": language, "sentences": sentences,
                "separators": [" "] * len(sentences)}

    def languages(self):
        return {"glk": {"script_names": ["ARABIC"]}, "en": {"script_names": ["LATIN"]},
                "fa": {"script_names": ["ARABIC"]}}

    def test_untranslated_sentence_is_counted(self):
        page = self.page(["گیلان.", "ایران."])
        checks = ga.check_document(page, ["گیلان.", "Iran."], "en",
                                   protected=[], languages=self.languages())
        self.assertEqual(checks["identical_to_source"], 1)

    def test_source_script_leaking_into_an_english_translation_is_counted(self):
        page = self.page(["گیلان.", "ایران."])
        checks = ga.check_document(page, ["Gilan.", "ایران."], "en",
                                   protected=[], languages=self.languages())
        self.assertEqual(checks["source_script_leaks"], 1)
        self.assertEqual(checks["off_script_sentences"], 1)

    def test_a_dropped_protected_span_is_visible(self):
        page = self.page(["شهر 上海."])
        checks = ga.check_document(page, ["The city of Shanghai."], "en",
                                   protected=["上海"], languages=self.languages())
        self.assertEqual(checks["protected_spans"], 1)
        self.assertEqual(checks["protected_spans_kept"], 0)

    def test_a_kept_protected_span_is_visible(self):
        page = self.page(["شهر 上海."])
        checks = ga.check_document(page, ["The city of 上海."], "en",
                                   protected=["上海"], languages=self.languages())
        self.assertEqual(checks["protected_spans_kept"], 1)

    def test_arabic_script_target_does_not_flag_arabic_output(self):
        page = self.page(["گیلان."])
        checks = ga.check_document(page, ["گیلان استان."], "fa",
                                   protected=[], languages=self.languages())
        self.assertEqual(checks["off_script_sentences"], 0)
        self.assertEqual(checks["source_script_leaks"], 0)

    def test_empty_translations_are_counted(self):
        page = self.page(["a.", "b."])
        checks = ga.check_document(page, ["A.", "  "], "en",
                                   protected=[], languages=self.languages())
        self.assertEqual(checks["empty_translations"], 1)


class SmoldocShape(unittest.TestCase):
    """The record must stay readable by anything written for ``google/smol``."""

    def record(self):
        page = {"language": "glk", "sentences": ["گیلان.", "ایران."],
                "separators": [" ", " "], "wikidata_id": "Q1", "title": "گیلان",
                "url": "https://glk.wikipedia.org/wiki/x",
                "evidence": [{"language": "fa"}, {"language": "en"}]}
        return ga.smoldoc_record(page=page, target="en", translations=["Gilan.", "Iran."],
                                 strategy="grounded", model="claude-opus-5",
                                 checks={"sentences": 2}, protected=[])

    def test_smol_fields_are_present_and_aligned(self):
        record = self.record()
        for field in ("id", "sl", "tl", "srcs", "trgs", "sep", "factuality", "is_src_orig"):
            self.assertIn(field, record)
        self.assertEqual(len(record["srcs"]), len(record["trgs"]))
        self.assertEqual(len(record["srcs"]), len(record["sep"]))

    def test_the_low_resource_side_is_the_source(self):
        record = self.record()
        self.assertEqual(record["sl"], "glk")
        self.assertEqual(record["tl"], "en")
        self.assertTrue(record["is_src_orig"])

    def test_every_arrow_field_is_populated(self):
        record = self.record()
        self.assertEqual(sorted(record), sorted(name for name, _ in ga.ARROW_FIELDS))

    def test_the_record_matches_the_declared_arrow_schema(self):
        import pyarrow as pa

        table = pa.Table.from_pylist([self.record()], schema=ga.arrow_schema())
        self.assertEqual(table.num_rows, 1)


class LanguagePlan(unittest.TestCase):
    """Target selection, which was wrong three times for three different reasons."""

    @classmethod
    def setUpClass(cls):
        cls.plans = {code: ga.plan_languages(code, max_targets=2)
                     for code in ("glk", "xmf", "bar", "wuu", "lld", "nv", "pms", "mzn")}

    def test_english_is_always_first(self):
        for code, plan in self.plans.items():
            with self.subTest(code=code):
                self.assertEqual(plan["target_languages"][0], "en")

    def test_the_related_high_resource_language_is_the_second_target(self):
        expected = {"glk": "fa", "xmf": "ka", "bar": "de", "wuu": "zh", "lld": "it",
                    "pms": "fr", "mzn": "fa"}
        for code, second in expected.items():
            with self.subTest(code=code):
                self.assertEqual(self.plans[code]["target_languages"][1], second)

    def test_navajo_has_english_only(self):
        # Navajo's structural pivots contain no other eligible high-resource language, and
        # inventing one would be worse than a single target.
        self.assertEqual(self.plans["nv"]["target_languages"], ["en"])

    def test_a_small_relative_is_evidence_but_never_a_target(self):
        plan = self.plans["glk"]
        self.assertIn("mzn", plan["evidence_languages"])
        self.assertNotIn("mzn", plan["target_languages"])

    def test_central_kurdish_loses_to_persian_for_gilaki(self):
        # Glottolog's closest-relative answer for Gilaki is Kurdish, which has 66 thousand
        # parallel sentences against English where Persian has 125 million.
        self.assertNotIn("ckb", self.plans["glk"]["target_languages"])

    def test_bot_generated_wikis_are_excluded_from_evidence(self):
        for code, plan in self.plans.items():
            with self.subTest(code=code):
                self.assertNotIn("ceb", plan["evidence_languages"])

    def test_the_source_language_is_never_its_own_evidence_or_target(self):
        for code, plan in self.plans.items():
            with self.subTest(code=code):
                self.assertNotIn(code, plan["evidence_languages"])
                self.assertNotIn(code, plan["target_languages"])


class StrategyConfigs(unittest.TestCase):
    """Every strategy is a config file, so the files are what gets checked."""

    @classmethod
    def setUpClass(cls):
        cls.names = ga.available_strategies()
        cls.configs = {name: ga.strategy_config(name) for name in cls.names}

    def test_only_the_two_intended_strategies_exist(self):
        # `grounded` produces every arm in the paper. `forward` is its mirror with the two
        # languages exchanged, used only for the control arm that measures what changes when
        # the model writes the low-resource side (see scripts/forward_generation.py). A third
        # name appearing here means a stray or abandoned config is reachable from the CLI.
        self.assertEqual(set(self.names), {"grounded", "forward"})

    def test_every_strategy_declares_at_least_one_stage(self):
        for name, config in self.configs.items():
            with self.subTest(name=name):
                self.assertTrue(config.get("stages"))

    def test_the_grounded_strategy_interpolates_the_evidence(self):
        # Grounding is visible in the prompt itself: the parallel articles are interpolated
        # into one of its templates. If they ever stopped being, it would be a blind run.
        self.assertIn("{evidence}", json.dumps(self.configs["grounded"]))

    def test_every_stage_names_a_system_and_a_user_template(self):
        for name, config in self.configs.items():
            for stage in config["stages"]:
                with self.subTest(name=name, stage=stage.get("name")):
                    self.assertIn("system", stage)
                    self.assertIn("user", stage)

    def test_every_placeholder_in_a_template_is_one_the_runner_supplies(self):
        import re

        supplied = {"source_language_brief", "target_language_brief", "source_language",
                    "source_code", "target_language", "target_code", "title",
                    "sentence_count", "numbered_source", "evidence", "target_evidence",
                    "protected_spans", "draft", "notes"}
        for name, config in self.configs.items():
            for stage in config["stages"]:
                text = stage["system"] + stage["user"]
                for placeholder in set(re.findall(r"\{([a-z_]+)\}", text)):
                    with self.subTest(name=name, placeholder=placeholder):
                        self.assertIn(placeholder, supplied)


class LanguageConfigs(unittest.TestCase):
    def setUp(self):
        self.paths = sorted((ga.CONFIG / "languages").glob("*.json"))
        self.configs = {p.stem: ga.load_json(p) for p in self.paths}

    def test_every_language_the_plan_needs_has_a_config(self):
        sources = [c for c, v in self.configs.items() if v.get("role") == "source"]
        self.assertEqual(len(sources), 22)
        for code in sources:
            plan = ga.plan_languages(code, max_targets=2)
            for target in plan["target_languages"]:
                with self.subTest(code=code, target=target):
                    self.assertIn(target, self.configs)

    def test_every_config_declares_its_script(self):
        for code, config in self.configs.items():
            with self.subTest(code=code):
                self.assertTrue(config.get("script_names"))

    def test_the_declared_script_names_are_real_unicode_script_names(self):
        # ``script_names`` is compared against what ``script_of`` returns, so a typo here
        # would make every sentence in that language look off-script.
        known = set()
        for sample in ("a", "ا", "ა", "上", "क", "ਪ", "ا", "Ж", "א"):
            name = ga.script_of(sample)
            if name:
                known.add(name)
        known |= {"CJK", "BOPOMOFO", "HIRAGANA", "KATAKANA", "GREEK", "ARMENIAN"}
        for code, config in self.configs.items():
            for name in config["script_names"]:
                with self.subTest(code=code, script=name):
                    self.assertIn(name, known)

    def test_saraiki_writes_shahmukhi_and_its_punjabi_target_writes_gurmukhi(self):
        # The pair is a script change rather than a translation into the same alphabet, and
        # the prompt has to say so or the output comes back in Shahmukhi.
        self.assertEqual(self.configs["skr"]["script_names"], ["ARABIC"])
        self.assertEqual(self.configs["pa"]["script_names"], ["GURMUKHI"])


class TranscriptBackend(unittest.TestCase):
    """The offline backend, which is what makes a run auditable without an endpoint."""

    def test_an_unanswered_request_is_written_out_and_raises(self):
        client = ga.ModelClient(provider="transcript", model="test-model")
        with self.assertRaises(ga.ModelError) as caught:
            client.complete(system="SYSTEM", user="USER-UNIQUE-FOR-THIS-TEST")
        digest = str(caught.exception).split()[3].rstrip(":")
        written = ga.CACHE / "requests" / f"{digest}.json"
        self.addCleanup(written.unlink, missing_ok=True)
        self.assertTrue(written.exists())
        self.assertEqual(json.loads(written.read_text(encoding="utf-8"))["user"],
                         "USER-UNIQUE-FOR-THIS-TEST")

    def test_a_written_reply_is_returned_with_the_prefill(self):
        client = ga.ModelClient(provider="transcript", model="test-model")
        with self.assertRaises(ga.ModelError) as caught:
            client.complete(system="S", user="U-REPLY-TEST", prefill="1\t")
        digest = str(caught.exception).split()[3].rstrip(":")
        answer = ga.CACHE / "responses" / f"{digest}.txt"
        answer.parent.mkdir(parents=True, exist_ok=True)
        answer.write_text("Eins.", encoding="utf-8")
        self.addCleanup(answer.unlink, missing_ok=True)
        self.addCleanup((ga.CACHE / "requests" / f"{digest}.json").unlink, missing_ok=True)
        self.assertEqual(client.complete(system="S", user="U-REPLY-TEST", prefill="1\t"),
                         "1\tEins.")

    def test_astra_points_at_the_local_proxy_and_needs_no_credential(self):
        # The duolane proxy authenticates with its own Codex login, so the key is the
        # placeholder the OpenAI library requires rather than a secret. Asking the user for
        # one, or refusing to start without one, would both be wrong.
        client = ga.ModelClient(provider="astra", model="gpt-6-astra")
        self.assertEqual(client.base_url, ga.DUOLANE_PROXY)
        self.assertEqual(client.api_key, "local")

    def test_astra_speaks_the_anthropic_message_shape(self):
        self.assertEqual(ga.ModelClient(provider="astra", model="gpt-6-astra").wire,
                         "anthropic")

    def test_the_proxy_path_is_not_doubled(self):
        # The proxy's base URL already ends in /v1 where api.anthropic.com's does not, and
        # /v1/v1/messages is a 404 that looks like the proxy being down.
        captured = {}

        class Probe(ga.ModelClient):
            def _request(self, path, payload):
                captured["url"] = self.base_url.rstrip("/") + (
                    path[3:] if self.base_url.rstrip("/").endswith("/v1")
                    and path.startswith("/v1/") else path)
                return {"content": [{"type": "text", "text": "ok"}], "usage": {}}

        Probe(provider="astra", model="gpt-6-astra").complete(system="s", user="u")
        self.assertEqual(captured["url"], ga.DUOLANE_PROXY + "/messages")

    def test_a_server_that_goes_silent_times_out_instead_of_hanging(self):
        # Twice in production every worker of a run parked on an established but silent
        # connection -- once for two hours, once for seven -- because urlopen's timeout does
        # not bound a read that has already started. The read now runs under a deadline.
        import socket
        import threading
        import time

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        self.addCleanup(listener.close)

        def accept_and_say_nothing():
            try:
                connection, _ = listener.accept()
                time.sleep(30)
                connection.close()
            except OSError:
                pass

        threading.Thread(target=accept_and_say_nothing, daemon=True).start()
        client = ga.ModelClient(provider="openai", model="m", attempts=1, timeout=2,
                                base_url=f"http://127.0.0.1:{listener.getsockname()[1]}",
                                api_key_env="PATH")
        started = time.monotonic()
        with self.assertRaises(ga.ModelError):
            client.complete(system="s", user="u")
        self.assertLess(time.monotonic() - started, 15)

    def test_an_api_key_is_only_ever_read_from_the_environment(self):
        source = (ROOT / "scripts" / "grounded_alignment.py").read_text(encoding="utf-8")
        self.assertIn("os.environ.get(self.api_key_env)", source)
        self.assertNotIn("sk-", source)


class FineWikiIndex(unittest.TestCase):
    def test_a_file_with_no_cached_index_returns_unknown_rather_than_empty(self):
        # Returning an empty set would make the caller skip a file it must actually read.
        self.assertIsNone(ga.file_qids("glk", "data/glkwiki/999_99999.parquet"))

    def test_a_qid_parses_to_its_number(self):
        self.assertEqual(ga.qid_number("Q42"), 42)
        self.assertIsNone(ga.qid_number(""))
        self.assertIsNone(ga.qid_number(None))

    def test_the_subset_name_follows_finewiki_not_the_language_code(self):
        self.assertEqual(ga.wiki_name("glk"), "glkwiki")
        self.assertEqual(ga.wiki_name("bat-smg"), "bat_smgwiki")


class ScoreCard(unittest.TestCase):
    REPORT = {
        "strategy": "grounded",
        "languages": [
            {"source_language": "glk", "documents": 2078, "sentences": 20000,
             "mean_length_ratio": 1.09, "off_script_sentences": 200,
             "source_script_leaks": 3, "identical_to_source": 1000,
             "empty_translations": 0, "protected_spans_kept": "198/228",
             "targets": {"en": 1039, "fa": 1039}, "evidence_languages": {"en": 2078}},
        ],
        "total": {"documents": 2078, "sentences": 20000, "off_script_sentences": 200,
                  "source_script_leaks": 3, "identical_to_source": 1000,
                  "empty_translations": 0},
    }

    def test_counts_are_shown_with_the_rate_they_represent(self):
        # A bare count is unreadable: 1,000 identical sentences means one thing in 20,000
        # and another in 2,000.
        table, _ = ga.score_tables(self.REPORT)
        self.assertIn("1,000 (5.0%)", table)
        self.assertIn("20,000", table)

    def test_a_non_zero_count_is_never_shown_as_zero_percent(self):
        # 76 off-script sentences in 587,856 rounds to 0.0%, which reads as "none".
        table, _ = ga.score_tables({"languages": [
            dict(self.REPORT["languages"][0], sentences=587856,
                 off_script_sentences=76)]})
        self.assertIn("76 (<0.1%)", table)

    def test_each_language_gets_its_own_viewer_configuration(self):
        _, configs = ga.score_tables(self.REPORT)
        self.assertIn("config_name: glk", configs)
        self.assertIn("path: data/glk/*.parquet", configs)

    def test_a_single_run_report_still_renders(self):
        # The per-strategy shape predates the per-language one and must keep working, so a
        # fresh single-language run can publish a card before the dataset-wide scores exist.
        table, configs = ga.score_tables({"strategies": [
            {"strategy": "grounded", "documents": 10, "attempted": 12,
             "off_script_sentences": 1, "source_script_leaks": 0,
             "identical_to_source": 2, "protected_spans_kept": "5/6"}]})
        self.assertIn("`grounded`", table)
        self.assertIn("| 2 |", table)      # failed = attempted - documents
        self.assertEqual(configs, "")

    def test_a_zero_denominator_does_not_divide_by_zero(self):
        table, _ = ga.score_tables({"languages": [
            {"source_language": "xx", "documents": 0, "sentences": 0,
             "mean_length_ratio": None, "off_script_sentences": 0,
             "source_script_leaks": 0, "identical_to_source": 0,
             "empty_translations": 0, "protected_spans_kept": "n/a",
             "targets": {}, "evidence_languages": {}}]})
        self.assertIn("`xx`", table)


if __name__ == "__main__":
    unittest.main()
