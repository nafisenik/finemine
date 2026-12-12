import csv
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from nllb_translation import encode_examples
from prepare_translation_data import parse_parme, poem_families, poem_pairs, prepare, split_families
from translation_common import check_direction_balance, directional_examples


def poem(index, src=None, trg=None, sources=None):
    return {"id": f"poem_{index}", "sl": "glk", "tl": "fa",
            "srcs": src or [f"unique source text for record number {index}"],
            "trgs": trg or [f"different target wording for item {index}"],
            "telegram_message_ids": sources if sources is not None else [index]}


class LexicalKeyTests(unittest.TestCase):
    """`lexical_key` decides family membership, so its output is pinned.

    It used to live in the poem pipeline's `audit_dataset`, which moved out to
    ../gilaki_telegram; the copy in `translation_common` has to behave identically, because
    every train/test split already built depends on which poems this function calls the same.
    Changing it silently would move poems across the split boundary without any test failing.
    """

    def test_normalisation_is_unchanged(self):
        from translation_common import lexical_key

        # Arabic yeh/kaf fold to Persian, combining marks and punctuation drop out,
        # and nothing else is rewritten.
        self.assertEqual(lexical_key("كتاب يك"), "کتابیک")
        self.assertEqual(lexical_key("گیلکی، شعر!"), "گیلکیشعر")
        self.assertEqual(lexical_key("  a B 1 \n"), "aB1")
        self.assertEqual(lexical_key(""), "")

    def test_read_jsonl_names_the_offending_line(self):
        import tempfile
        from translation_common import read_jsonl

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rows.jsonl"
            path.write_text('{"a": 1}\n\n{"b": \n', encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                list(read_jsonl(path))
            self.assertIn(":3:", str(caught.exception))


class TranslationDataTests(unittest.TestCase):
    def test_parse_named_columns_and_empty_trailing_fields(self):
        text = "en_sentence\tfa_sentence\ttranslation\torthography\nhello\tسلام\tسٚلام\tVrg\t\n"
        pairs = parse_parme(text, expected_rows=1)
        self.assertEqual(pairs[0]["fa"], "سلام")
        self.assertEqual(pairs[0]["glk"], "سٚلام")
        self.assertEqual(pairs[0]["metadata"]["orthography"], "Vrg")
        self.assertNotIn("hello", [pairs[0]["fa"], pairs[0]["glk"]])
        with self.assertRaises(ValueError):
            parse_parme(text.replace("Vrg\t", "Vrg\tunexpected"))
        with self.assertRaises(ValueError):
            parse_parme(text, expected_rows=1000)
        with self.assertRaises(ValueError):
            parse_parme("wrong\tcolumns\nabc\tdef\n")
        with self.assertRaises(ValueError):
            parse_parme(text.replace("سلام\t", "\t"))

    def test_quoted_tsv_fields_are_not_split_naively(self):
        stream = io.StringIO()
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["fa_sentence", "translation"])
        writer.writerow(["one\ttwo", "سه\nچهار"])
        self.assertEqual(parse_parme(stream.getvalue())[0]["fa"], "one\ttwo")

    def test_source_ids_and_complete_body_variants_link_transitively(self):
        rows = [poem(1, sources=[10]), poem(2, sources=[10, 20]), poem(3, sources=[20]),
                poem(4, src=poem(1)["srcs"]), poem(5)]
        groups = list(poem_families(rows).values())
        self.assertEqual(sorted(map(len, groups)), [1, 4])

    def test_specific_shared_span_links_versions_but_generic_words_do_not(self):
        shared_source = "this is a rather long and distinctive source quotation"
        shared_target = "another distinctive translation that spans many characters"
        rows = [poem(1, [shared_source], [shared_target]),
                poem(2, [shared_source, "extra"], [shared_target, "more"]),
                poem(3, ["نه", "third"], ["نه", "third target"]),
                poem(4, ["نه", "fourth"], ["نه", "fourth target"])]
        self.assertEqual(sorted(map(len, poem_families(rows).values())), [1, 1, 2])

    def test_benchmark_overlap_excludes_the_entire_family(self):
        rows = [poem(1, ["گِلکی الف"], ["held out"], sources=[1000]),
                poem(2, sources=[1000])] + [poem(n) for n in range(3, 30)]
        families = poem_families(rows)
        assigned, excluded = split_families(families, [{"fa": "held out!", "glk": "unseen"}])
        self.assertEqual(len(excluded), 1)
        self.assertEqual(set(excluded[0]["poem_ids"]), {"poem_1", "poem_2"})
        self.assertFalse(set(excluded[0]["family_id"] for _ in [0]) & set(sum(assigned.values(), [])))

    def test_new_context_window_cannot_introduce_benchmark_overlap(self):
        rows = [poem(1, ["first", "second"], ["hello", "world"])] + [poem(n) for n in range(2, 30)]
        _, excluded = split_families(poem_families(rows), [{"fa": "hello world", "glk": "absent"}])
        self.assertEqual(excluded[0]["poem_ids"], ["poem_1"])
        self.assertTrue(any(hit["kind"] == "context" for hit in excluded[0]["hits"]))

    def test_preparation_is_deterministic_balanced_and_family_isolated(self):
        rows = [poem(n) for n in range(100)]
        first = prepare(rows, [], seed=42)
        self.assertEqual(first, prepare(rows, [], seed=42))
        examples, assigned, _, _ = first
        for split, values in examples.items():
            check_direction_balance(values)
            self.assertTrue(all(example["family_id"] in assigned[split] for example in values))
        self.assertFalse(set(assigned["train"]) & set(assigned["test"]))
        self.assertFalse(set(assigned["train"]) & set(assigned["dev"]))

    def test_contexts_remain_within_poem_and_do_not_truncate_long_spans(self):
        row = poem(1, ["الف", "ب", "س" * 50, "د", "هـ"], ["one", "two", "z" * 50, "four", "five"])
        values = list(poem_pairs(row, "family", include_context=True, context_bytes=20))
        spans = [value for value in values if value["kind"] == "span"]
        contexts = [value for value in values if value["kind"] == "context"]
        self.assertEqual(len(spans), 5)
        self.assertEqual(spans[2]["glk"], "س" * 50)
        self.assertEqual([value["span_indices"] for value in contexts], [[1, 2], [4, 5]])
        self.assertTrue(all(value["poem_id"] == row["id"] for value in values))

    def test_direction_assignment_and_missing_reverse_are_checked(self):
        pair = {"id": "one", "fa": "فارسی", "glk": "گیلکی"}
        a, b = list(directional_examples(pair))
        self.assertEqual((a["source"], a["target_lang"]), ("فارسی", "glk_Arab"))
        self.assertEqual((b["source"], b["target_lang"]), ("گیلکی", "pes_Arab"))
        with self.assertRaises(ValueError):
            check_direction_balance([a])
        with self.assertRaises(ValueError):
            check_direction_balance([{**a, "source_lang": "eng_Latn"}, b])

    def test_invalid_poem_arrays_are_not_zipped_and_truncated(self):
        with self.assertRaises(ValueError):
            poem_families([poem(1, ["a", "b"], ["a"])])


class FakeTokenizer:
    unk_token_id = 99
    src_lang = "pes_Arab"
    tgt_lang = "glk_Arab"

    def convert_tokens_to_ids(self, code):
        return {"pes_Arab": 1, "glk_Arab": 2}[code]

    def __call__(self, texts, text_target, truncation, padding):
        assert not truncation
        ids = [[self.convert_tokens_to_ids(self.src_lang)] + [10] * len(t) + [3] for t in texts]
        labels = [[self.convert_tokens_to_ids(self.tgt_lang)] + [10] * len(t) + [3] for t in text_target]
        return {"input_ids": ids, "attention_mask": [[1] * len(v) for v in ids], "labels": labels}


class TranslationEncodingTests(unittest.TestCase):
    def test_actual_direction_tags_and_pairwise_length_filtering(self):
        examples = [ex for pair in [{"id": "short", "fa": "a", "glk": "b"},
                                   {"id": "long", "fa": "x" * 30, "glk": "y"}]
                    for ex in directional_examples(pair)]
        encoded, diagnostics = encode_examples(examples, FakeTokenizer(), max_length=10)
        self.assertEqual(len(encoded), 2)
        self.assertEqual(diagnostics["overlength_pair_ids"], ["long"])
        self.assertEqual(diagnostics["silently_truncated"], 0)
        with self.assertRaises(ValueError):
            encode_examples(examples, FakeTokenizer(), max_length=10, filter_overlength=False)


if __name__ == "__main__":
    unittest.main()
