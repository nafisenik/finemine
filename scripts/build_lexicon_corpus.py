"""Gather lexicons, glossaries and glossed material for the audit's shortlist languages.

The evaluation corpus answers "can this model translate?". This one answers the question that
comes first for a language with almost no parallel text: what word-level evidence exists at
all. Bilingual dictionaries, parallel wordlists, dictionary example sentences and token-level
glosses are what a translation system for these languages can actually be seeded from, and
for several of them it is the only human-curated material in existence.

Records keep the same shape as the evaluation corpus -- ``sl``, ``tl``, ``src``, ``trg`` plus
provenance -- so the two can be read with one reader. ``entry_type`` says what a row really
is, because a dictionary headword, a multiword gloss and a full example sentence are not
interchangeable evidence:

* ``word``             a single-word headword and its translation
* ``phrase``           a multiword headword or gloss
* ``example_sentence`` a sentence illustrating a headword, from a dictionary
* ``token_gloss``      one token of a sentence glossed into another language

Pairing follows the same pivot rule as everywhere else in this project: English, plus the
high-resource or related neighbours that the audit found contribute materially to a language.
That is why Gilaki is paired with Persian here and Ladin with Italian and German.

Licence tiers are inherited from ``build_eval_corpus``: tier 1 is republishable, tier 2 is
republishable under a restriction (non-commercial), tier 3 is counted with the text withheld.
GPL-3.0 sources are tier 2 rather than tier 1 -- Apertium's dictionaries are the largest
hand-written resource for several of these languages, but a copyleft licence is a real
condition on reuse and should not be hidden inside a mixed release.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import time
import xml.etree.ElementTree as ElementTree
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import shortlist_pivots as pivots  # noqa: E402
from build_eval_corpus import (  # noqa: E402
    TIER_REDISTRIBUTABLE,
    TIER_REFERENCE,
    TIER_RESTRICTED,
    _clean,
    fetch,
    norm_key,
)
from corpus_subsets import subset_name, write_subsets  # noqa: E402

DIST = ROOT / "dist" / "lexicon_corpus"

CHIKHAPO_REVISION = "main"
APERTIUM_REVISION = "master"
DIVITAL_REVISION = "master"
GILAKI_TOP1000_REVISION = "master"

SOURCE_META = {
    "chikhapo": {
        "url": "https://huggingface.co/datasets/ec5ug/chikhapo",
        "revision": CHIKHAPO_REVISION, "licence": "MIT",
        "note": "Word-level bilingual lexicons assembled from PanLex, GATITOS and the "
                "Intercontinental Dictionary Series. Covers 21 of the 22 languages -- Gilaki "
                "is the exception, which is why it needs its own sources here.",
        "tier": TIER_REDISTRIBUTABLE,
    },
    "gatitos": {
        "url": "https://huggingface.co/datasets/google/smol",
        "revision": "main", "licence": "CC-BY-4.0",
        "note": "Google's GATITOS bilingual lexicons: short, high-frequency, professionally "
                "translated token pairs.",
        "tier": TIER_REDISTRIBUTABLE,
    },
    "nusax_lexicon": {
        "url": "https://github.com/IndoNLP/nusax",
        "revision": "main", "licence": "CC-BY-SA-4.0",
        "note": "Indonesian-Buginese wordlist from NusaX, translated by native speakers.",
        "tier": TIER_REDISTRIBUTABLE,
    },
    "gilaki_top1000": {
        "url": "https://github.com/LordArma/Top-1000-Words-in-Gilaki",
        "revision": GILAKI_TOP1000_REVISION, "licence": "GPL-3.0",
        "note": "The thousand most frequent Gilaki words, each with a Persian and English "
                "equivalent and an example sentence in all three languages. One of only two "
                "machine-readable Gilaki lexicons found anywhere.",
        "tier": TIER_RESTRICTED,
        "restriction": "GPL-3.0: derived distributions inherit copyleft terms.",
    },
    "apertium": {
        "url": "https://github.com/apertium",
        "revision": APERTIUM_REVISION, "licence": "GPL-3.0",
        "note": "Hand-written bilingual dictionaries from rule-based MT pairs. The largest "
                "curated bilingual lexicon for Scots and for Interlingua.",
        "tier": TIER_RESTRICTED,
        "restriction": "GPL-3.0: derived distributions inherit copyleft terms.",
    },
    "ladin_dizionar": {
        "url": "https://huggingface.co/sfrontull",
        "revision": "main", "licence": "CC-BY-NC-SA-4.0",
        "note": "Example sentences from the Istitut Ladin Micurà de Rü dictionaries, for Val "
                "Badia and Gherdeina Ladin against Italian. Dictionary examples rather than "
                "running text, which is why they are here and not in the evaluation corpus.",
        "tier": TIER_RESTRICTED,
        "restriction": "Non-commercial use only.",
    },
    "imtvault": {
        "url": "https://github.com/cldf-datasets/imtvault",
        "revision": "v1.3", "licence": "CC-BY-4.0",
        "note": "Interlinear glossed examples harvested from linguistics publications. Small, "
                "but the only morpheme-level glossing available for several of these "
                "languages, Gilaki included. Dialects are filed under their own Glottocode, "
                "so each language is matched on every descendant code it appears under.",
        "tier": TIER_REDISTRIBUTABLE,
    },
    "divital": {
        "url": "https://github.com/UniversalDependencies/UD_Alemannic-DIVITAL",
        "revision": DIVITAL_REVISION, "licence": "CC-BY-SA-4.0",
        "note": "Token-level French glosses and German lemmas on the Alsatian Low Alemannic "
                "treebank. Genuine interlinear glossing, paired with French rather than "
                "German.",
        "tier": TIER_REDISTRIBUTABLE,
    },
}

for _meta in SOURCE_META.values():
    _meta.setdefault("tier", TIER_REDISTRIBUTABLE)
    _meta.setdefault("restriction", None)

# ChiKhaPo and the audit disagree on a few codes; ChiKhaPo files are named by ISO 639-3.
ISO_FOR_CONFIG = {
    "als": "gsw", "bat_smg": "sgs", "vo": "vol", "ie": "ile", "ia": "ina",
    "nv": "nav", "eml": "egl",
}


def iso_of(config: str, rows: dict) -> str:
    return ISO_FOR_CONFIG.get(config) or (rows.get(config) or {}).get("iso639_3") or config


def make_entry(*, pivot_config, target_config, src, trg, source, entry_type,
               extra=None) -> dict:
    meta = SOURCE_META[source]
    record = {
        "sl": pivot_config,
        "tl": target_config,
        "id": None,
        "src": _clean(src),
        "trg": _clean(trg),
        "entry_type": entry_type,
        "split": "lexicon",
        "source": source,
        "source_url": meta["url"],
        "source_revision": meta["revision"],
        "licence": meta["licence"],
        "licence_tier": meta["tier"],
        "redistributable": meta["tier"] != TIER_REFERENCE,
        "licence_restriction": meta["restriction"],
    }
    if extra:
        record.update(extra)
    if meta["tier"] == TIER_REFERENCE:
        record["src"], record["trg"] = "", ""
        record["text_withheld"] = True
    return record


def _entry_type(text: str) -> str:
    """A headword, a multiword gloss and a sentence are different kinds of evidence."""
    stripped = (text or "").strip()
    if not stripped:
        return "word"
    if re.search(r"[.!?؟。]\s*$", stripped) or len(stripped.split()) > 6:
        return "example_sentence"
    return "word" if len(stripped.split()) == 1 else "phrase"


# ------------------------------------------------------------------------------ collectors


def collect_chikhapo(targets, rows):
    """ChiKhaPo's per-language lexicons, in both directions, against English."""
    from huggingface_hub import hf_hub_download
    from hf_publishing_auth import publishing_token

    out, skipped = [], []
    token = publishing_token()
    for config in targets:
        iso = iso_of(config, rows)
        ok, _why = pivots.acceptable_pivot(config, "en", rows)
        if not ok:
            continue
        for name, forward in ((f"data/{iso}_eng.jsonl", True), (f"data/eng_{iso}.jsonl", False)):
            try:
                path = hf_hub_download("ec5ug/chikhapo", name, repo_type="dataset",
                                       token=token)
            except Exception as error:  # noqa: BLE001 - language absent from the release
                skipped.append({"target": config, "pair": name,
                                "reason": f"{type(error).__name__}", "source": "chikhapo"})
                continue
            with open(path, encoding="utf-8") as handle:
                for index, line in enumerate(handle):
                    entry = json.loads(line)
                    head = entry.get("source_word") or ""
                    for sense, translation in enumerate(entry.get("target_translations") or []):
                        if not head.strip() or not (translation or "").strip():
                            continue
                        # Always emit as pivot -> target, whichever way the file reads.
                        src, trg = (translation, head) if forward else (head, translation)
                        out.append(make_entry(
                            pivot_config="en", target_config=config, src=src, trg=trg,
                            source="chikhapo", entry_type=_entry_type(trg),
                            extra={"sense_index": sense, "upstream_id": index,
                                   "upstream_file": name},
                        ))
    return out, skipped


def collect_gatitos(targets, rows):
    """GATITOS bilingual lexicons for the languages that have one."""
    out, skipped = [], []
    for config in targets:
        iso = iso_of(config, rows)
        ok, _why = pivots.acceptable_pivot(config, "en", rows)
        if not ok:
            continue
        for code in dict.fromkeys([iso, config]):
            name = f"gatitos/en_{code}.jsonl"
            payload = fetch(
                f"https://huggingface.co/datasets/google/smol/resolve/main/{name}", auth=True
            )
            if not payload:
                continue
            for index, line in enumerate(payload.decode("utf-8", "replace").splitlines()):
                if not line.strip():
                    continue
                entry = json.loads(line)
                head = entry.get("src") or ""
                for sense, translation in enumerate(entry.get("trgs") or []):
                    if not head.strip() or not (translation or "").strip():
                        continue
                    out.append(make_entry(
                        pivot_config="en", target_config=config,
                        src=head, trg=translation, source="gatitos",
                        entry_type=_entry_type(translation),
                        extra={"sense_index": sense, "upstream_id": index,
                               "upstream_file": name},
                    ))
            break
        else:
            skipped.append({"target": config, "pair": f"gatitos/en_{iso}.jsonl",
                            "reason": "no GATITOS lexicon", "source": "gatitos"})
    return out, skipped


def collect_nusax_lexicon(targets, rows):
    """NusaX's Indonesian-Buginese wordlist."""
    out, skipped = [], []
    if "bug" not in targets:
        return out, skipped
    ok, _why = pivots.acceptable_pivot("bug", "id", rows)
    if not ok:
        return out, skipped
    payload = fetch("https://raw.githubusercontent.com/IndoNLP/nusax/main/"
                    "datasets/lexicon/buginese.csv")
    if not payload:
        return out, [{"target": "bug", "pair": "lexicon/buginese.csv",
                      "reason": "not fetchable", "source": "nusax_lexicon"}]
    reader = csv.reader(io.StringIO(payload.decode("utf-8", "replace")))
    for index, line in enumerate(reader):
        if index == 0 or len(line) < 2:
            continue
        indonesian, buginese = line[0].strip(), line[1].strip()
        if not indonesian or not buginese:
            continue
        out.append(make_entry(
            pivot_config="id", target_config="bug", src=indonesian, trg=buginese,
            source="nusax_lexicon", entry_type=_entry_type(buginese),
            extra={"upstream_id": index},
        ))
    return out, skipped


def collect_gilaki_top1000(targets, rows):
    """The Gilaki frequency list: words and example sentences against Persian and English."""
    out, skipped = [], []
    if "glk" not in targets:
        return out, skipped
    # The default branch is master, not main, and the filename contains spaces.
    name = "Top%201000%20Words%20in%20Gilaki.json"
    payload = fetch("https://raw.githubusercontent.com/LordArma/Top-1000-Words-in-Gilaki/"
                    f"{GILAKI_TOP1000_REVISION}/JSON/{name}")
    if not payload:
        return out, [{"target": "glk", "pair": name, "reason": "not fetchable",
                      "source": "gilaki_top1000"}]
    try:
        entries = json.loads(payload.decode("utf-8", "replace"))
    except json.JSONDecodeError as error:
        return out, [{"target": "glk", "pair": name, "reason": f"invalid JSON: {error}",
                      "source": "gilaki_top1000"}]

    def value(entry, key):
        got = entry.get(key)
        return got.strip() if isinstance(got, str) else ""

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        gilaki = value(entry, "glk_word")
        gilaki_example = value(entry, "glk_example")
        index = entry.get("id")
        for pivot_config, prefix in (("fa", "fa"), ("en", "en")):
            ok, _why = pivots.acceptable_pivot("glk", pivot_config, rows)
            if not ok:
                continue
            word = value(entry, f"{prefix}_word")
            if gilaki and word:
                out.append(make_entry(
                    pivot_config=pivot_config, target_config="glk",
                    src=word, trg=gilaki, source="gilaki_top1000",
                    entry_type="word",
                    extra={"upstream_id": index, "upstream_file": "JSON/" + name},
                ))
            # The example sentences are the more valuable half: real Gilaki syntax, and the
            # only Gilaki-Persian sentence pairs in this corpus.
            example = value(entry, f"{prefix}_example")
            if gilaki_example and example:
                out.append(make_entry(
                    pivot_config=pivot_config, target_config="glk",
                    src=example, trg=gilaki_example, source="gilaki_top1000",
                    entry_type="example_sentence",
                    extra={"upstream_id": index, "upstream_file": "JSON/" + name},
                ))
    return out, skipped


# Apertium bilingual dictionaries worth taking, as (repo, left code, right code). Only pairs
# where one side is a shortlist language and the other is an acceptable pivot.
APERTIUM_PAIRS = [
    ("apertium-eng-sco", "eng", "sco", "sco", "en"),
    ("apertium-eng-ina", "eng", "ina", "ia", "en"),
    ("apertium-spa-ina", "spa", "ina", "ia", "es"),
    ("apertium-fra-ina", "fra", "ina", "ia", "fr"),
    ("apertium-por-ina", "por", "ina", "ia", "pt"),
    ("apertium-deu-ina", "deu", "ina", "ia", "de"),
    ("apertium-cat-ina", "cat", "ina", "ia", "ca"),
    ("apertium-ron-ina", "ron", "ina", "ia", "ro"),
]


def _dix_pairs(payload: bytes, left: str, right: str) -> list[tuple[str, str]]:
    """Left/right pairs from an Apertium bilingual dictionary."""
    try:
        tree = ElementTree.fromstring(payload)
    except ElementTree.ParseError:
        return []
    pairs = []
    for entry in tree.iter("e"):
        pair = entry.find("p")
        if pair is None:
            # A shared-form entry: one <i> standing for both sides.
            shared = entry.find("i")
            if shared is not None:
                text = "".join(shared.itertext()).strip()
                if text:
                    pairs.append((text, text))
            continue
        left_node, right_node = pair.find("l"), pair.find("r")
        if left_node is None or right_node is None:
            continue
        left_text = "".join(left_node.itertext()).strip()
        right_text = "".join(right_node.itertext()).strip()
        if left_text and right_text:
            pairs.append((left_text, right_text))
    return pairs


def collect_apertium(targets, rows):
    """Hand-written Apertium bilingual dictionaries."""
    out, skipped = [], []
    for repo, left, right, config, pivot_config in APERTIUM_PAIRS:
        if config not in targets:
            continue
        ok, _why = pivots.acceptable_pivot(config, pivot_config, rows)
        if not ok:
            skipped.append({"target": config, "pair": repo,
                            "reason": "pivot not acceptable", "source": "apertium"})
            continue
        name = f"{repo}.{left}-{right}.dix"
        payload = fetch(f"https://raw.githubusercontent.com/apertium/{repo}/"
                        f"{APERTIUM_REVISION}/{name}")
        if not payload:
            skipped.append({"target": config, "pair": name, "reason": "not fetchable",
                            "source": "apertium"})
            continue
        found = _dix_pairs(payload, left, right)
        if not found:
            skipped.append({"target": config, "pair": name,
                            "reason": "no parsable entries", "source": "apertium"})
            continue
        for index, (pivot_word, target_word) in enumerate(found):
            out.append(make_entry(
                pivot_config=pivot_config, target_config=config,
                src=pivot_word, trg=target_word, source="apertium",
                entry_type=_entry_type(target_word),
                extra={"upstream_id": index, "upstream_file": name},
            ))
    return out, skipped


LADIN_DICTIONARIES = [
    ("sfrontull/lld_valbadia-ita", "it"),
    ("sfrontull/lld_gherd-ita", "it"),
    ("sfrontull/lld_valbadia-lld_gherd", "lld"),
]


def collect_ladin_dizionar(targets, rows):
    """Dictionary example sentences for the two main Ladin varieties."""
    out, skipped = [], []
    if "lld" not in targets:
        return out, skipped
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from hf_publishing_auth import publishing_token

    for repo, pivot_config in LADIN_DICTIONARIES:
        if pivot_config != "lld":
            ok, _why = pivots.acceptable_pivot("lld", pivot_config, rows)
            if not ok:
                skipped.append({"target": "lld", "pair": repo,
                                "reason": "pivot not acceptable",
                                "source": "ladin_dizionar"})
                continue
        try:
            local = snapshot_download(repo, repo_type="dataset",
                                      token=publishing_token(),
                                      allow_patterns=["*.parquet"])
        except Exception as error:  # noqa: BLE001
            skipped.append({"target": "lld", "pair": repo,
                            "reason": f"{type(error).__name__}",
                            "source": "ladin_dizionar"})
            continue
        found = 0
        for path in sorted(Path(local).rglob("*.parquet")):
            table = pq.read_table(path)
            if "translation" not in table.schema.names:
                continue
            for entry in table.column("translation").to_pylist():
                if not isinstance(entry, dict):
                    continue
                keys = sorted(entry)
                if pivot_config == "lld":
                    # The intra-Ladin set: Val Badia against Gherdeina.
                    pivot_key = next((k for k in keys if k.endswith("gherd")), None)
                    target_key = next((k for k in keys if k.endswith("valbadia")), None)
                else:
                    pivot_key = next((k for k in keys if k.startswith(("ita", "deu"))), None)
                    target_key = next((k for k in keys if k.startswith("lld")), None)
                if not pivot_key or not target_key:
                    continue
                src, trg = entry.get(pivot_key) or "", entry.get(target_key) or ""
                if not src.strip() or not trg.strip():
                    continue
                out.append(make_entry(
                    pivot_config=pivot_config, target_config="lld", src=src, trg=trg,
                    source="ladin_dizionar", entry_type=_entry_type(trg),
                    extra={"upstream_id": found, "source_variant": target_key,
                           "upstream_file": repo},
                ))
                found += 1
        if not found:
            skipped.append({"target": "lld", "pair": repo,
                            "reason": "no translation column", "source": "ladin_dizionar"})
    return out, skipped


# IMTVault files examples by Glottocode, and dialects sit under their own code rather than
# the language's, so a language needs every descendant code it might appear under.
IMTVAULT_GLOTTOCODES = {
    "als": ["swis1247", "alem1243"],
    "bar": ["bava1246", "uppe1398"],
    "nv": ["nava1243"],
    "wuu": ["wuch1236", "shan1293"],
    "dag": ["dagb1246"],
    "pms": ["piem1238"],
    "azb": ["sout2697"],
    "glk": ["gila1241"],
    "mzn": ["maza1291"],
    "xmf": ["ming1252"],
    "nap": ["neap1235"],
    "sco": ["scot1243"],
    "frr": ["nort2626"],
    "lld": ["ladi1250"],
    "eml": ["emil1241", "roma1328"],
    "skr": ["sera1259"],
    "bug": ["bugi1244"],
    "bat_smg": ["samo1395"],
    "vo": ["vola1234"],
    "ia": ["inte1239"],
    "ie": ["inte1240"],
    "avk": ["kota1248"],
}

# IMTVault's meta-language codes, for the translation side of each example.
IMTVAULT_META = {"eng": "en", "deu": "de", "fra": "fr", "spa": "es", "ita": "it",
                 "rus": "ru", "por": "pt", "nld": "nl", "pes": "fa", "fas": "fa",
                 "cmn": "zh", "kat": "ka", "ind": "id", "urd": "ur", "tur": "tr"}


def collect_imtvault(targets, rows):
    """Interlinear glossed examples from IMTVault.

    Small -- a little over a hundred examples across all 22 -- but it is the only interlinear
    glossed text available for Gilaki, and the gloss line is exactly the morpheme-level
    evidence that nothing else here carries. Each example yields the free translation as a
    sentence pair and the aligned word/gloss sequence as token glosses.
    """
    out, skipped = [], []
    payload = fetch("https://raw.githubusercontent.com/cldf-datasets/imtvault/main/"
                    "cldf/examples.csv")
    if not payload:
        return out, [{"target": None, "pair": "cldf/examples.csv",
                      "reason": "not fetchable", "source": "imtvault"}]
    wanted = {
        code: config for config, codes in IMTVAULT_GLOTTOCODES.items()
        if config in targets for code in codes
    }
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8", "replace")))
    for row in reader:
        config = wanted.get(row.get("Language_ID"))
        if not config:
            continue
        meta = IMTVAULT_META.get(row.get("Meta_Language_ID") or "eng", "en")
        ok, _why = pivots.acceptable_pivot(config, meta, rows)
        if not ok:
            skipped.append({"target": config, "pair": row.get("ID"),
                            "reason": f"meta language {meta} not an acceptable pivot",
                            "source": "imtvault"})
            continue
        primary = (row.get("Primary_Text") or "").strip()
        translation = (row.get("Translated_Text") or "").strip()
        if primary and translation:
            out.append(make_entry(
                pivot_config=meta, target_config=config,
                src=translation, trg=primary, source="imtvault",
                entry_type="example_sentence",
                extra={"upstream_file": row.get("ID"),
                       "source_variant": row.get("Language_Name")},
            ))
        # CLDF stores the aligned word and gloss sequences as tab-separated lists of equal
        # length; a mismatch means the alignment cannot be trusted, so it is skipped.
        words = (row.get("Analyzed_Word") or "").split("\t")
        glosses = (row.get("Gloss") or "").split("\t")
        if len(words) != len(glosses) or not any(w.strip() for w in words):
            continue
        for position, (word, gloss) in enumerate(zip(words, glosses)):
            if not word.strip() or not gloss.strip():
                continue
            out.append(make_entry(
                pivot_config=meta, target_config=config, src=gloss, trg=word,
                source="imtvault", entry_type="token_gloss",
                extra={"sense_index": position, "upstream_file": row.get("ID"),
                       "source_variant": row.get("Language_Name")},
            ))
    return out, skipped


def collect_divital(targets, rows):
    """Token-level French glosses from the Alsatian Low Alemannic treebank."""
    out, skipped = [], []
    if "als" not in targets:
        return out, skipped
    ok, _why = pivots.acceptable_pivot("als", "fr", rows)
    if not ok:
        skipped.append({"target": "als", "pair": "DIVITAL", "reason": "pivot not acceptable",
                        "source": "divital"})
        return out, skipped
    payload = fetch("https://raw.githubusercontent.com/UniversalDependencies/"
                    f"UD_Alemannic-DIVITAL/{DIVITAL_REVISION}/gsw_divital-ud-test.conllu")
    if not payload:
        return out, [{"target": "als", "pair": "gsw_divital-ud-test.conllu",
                      "reason": "not fetchable", "source": "divital"}]
    for index, line in enumerate(payload.decode("utf-8", "replace").splitlines()):
        if not line.strip() or line.startswith("#"):
            continue
        fields = line.split("\t")
        if len(fields) < 10:
            continue
        form, misc = fields[1], fields[9]
        gloss = None
        for item in misc.split("|"):
            if item.startswith("Gloss[fr]="):
                gloss = item[len("Gloss[fr]="):]
                break
        if not form.strip() or not gloss or not gloss.strip():
            continue
        out.append(make_entry(
            pivot_config="fr", target_config="als", src=gloss, trg=form,
            source="divital", entry_type="token_gloss",
            extra={"upstream_id": index},
        ))
    return out, skipped


# ------------------------------------------------------------------- de-duplication & output


def deduplicate(entries):
    """Collapse identical pairs, keeping the most freely licensed copy.

    The same PanLex-derived pair reaches us through ChiKhaPo and GATITOS, and the Apertium
    dictionaries overlap both. Keeping the tier-1 copy matters: preferring a GPL or
    non-commercial duplicate would impose its condition on data we could otherwise publish
    freely.
    """
    best: dict[tuple, dict] = {}
    dropped = []
    for entry in entries:
        key = (entry["tl"], entry["sl"], norm_key(entry["src"]), norm_key(entry["trg"]))
        incumbent = best.get(key)
        if incumbent is None:
            best[key] = entry
            continue
        if entry["licence_tier"] < incumbent["licence_tier"]:
            dropped.append({"kept": entry["source"], "dropped": incumbent["source"],
                            "language": entry["tl"]})
            best[key] = entry
        else:
            dropped.append({"kept": incumbent["source"], "dropped": entry["source"],
                            "language": entry["tl"]})
    return list(best.values()), dropped


COLUMNS = ["sl", "tl", "id", "src", "trg", "entry_type", "split", "source", "source_url",
           "source_revision", "licence", "licence_tier", "redistributable",
           "licence_restriction", "sense_index", "upstream_id", "upstream_file",
           "source_variant", "text_withheld"]


def arrow_schema():
    import pyarrow as pa

    return pa.schema([
        ("sl", pa.string()), ("tl", pa.string()), ("id", pa.int64()),
        ("src", pa.string()), ("trg", pa.string()), ("entry_type", pa.string()),
        ("split", pa.string()), ("source", pa.string()), ("source_url", pa.string()),
        ("source_revision", pa.string()), ("licence", pa.string()),
        ("licence_tier", pa.int64()), ("redistributable", pa.bool_()),
        ("licence_restriction", pa.string()), ("sense_index", pa.int64()),
        ("upstream_id", pa.int64()), ("upstream_file", pa.string()),
        ("source_variant", pa.string()), ("text_withheld", pa.bool_()),
    ])


def write_release(entries, skipped, dropped, selection, rows, release_id=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    release_id = release_id or time.strftime("lexicon_%Y%m%dT%H%M%SZ", time.gmtime())
    output = DIST / release_id
    (output / "languages").mkdir(parents=True, exist_ok=True)

    by_language: dict[str, list[dict]] = {}
    for entry in entries:
        by_language.setdefault(entry["tl"], []).append(entry)

    flat = []
    languages = {}
    for config in selection["languages"]:
        items = by_language.get(config, [])
        items.sort(key=lambda e: (e["source"], e["sl"], e.get("upstream_id") or 0,
                                  e.get("sense_index") or 0))
        for index, entry in enumerate(items):
            entry["id"] = index
        path = output / "languages" / f"{config}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for entry in items:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        by_source: dict[str, int] = {}
        by_type: dict[str, int] = {}
        for entry in items:
            by_source[entry["source"]] = by_source.get(entry["source"], 0) + 1
            by_type[entry["entry_type"]] = by_type.get(entry["entry_type"], 0) + 1
        languages[config] = {
            "language_name": selection["languages"][config]["language_name"],
            "iso639_3": selection["languages"][config]["iso639_3"],
            "entries": len(items),
            "redistributable_entries": sum(1 for e in items if e["redistributable"]
                                           and e["licence_tier"] == TIER_REDISTRIBUTABLE),
            "pivots": sorted({e["sl"] for e in items}),
            "sources": sorted(by_source),
            "by_source": by_source,
            "by_entry_type": by_type,
        }
        flat += items

    table = pa.Table.from_pylist(
        [{column: entry.get(column) for column in COLUMNS} for entry in flat],
        schema=arrow_schema(),
    )
    pq.write_table(table, output / "lexicon.parquet", compression="zstd")

    def as_table(items):
        return pa.Table.from_pylist(
            [{column: entry.get(column) for column in COLUMNS} for entry in items],
            schema=arrow_schema(),
        )

    # Same subset scheme as the other two corpora: everything, plus one per source and
    # language, so a reader can take exactly the lexicon they trust.
    subsets = {"all": list(flat)}
    for source, language in sorted({(e["source"], e["tl"]) for e in flat}):
        subsets[subset_name(source, language)] = [
            e for e in flat if e["source"] == source and e["tl"] == language
        ]
    subset_report = write_subsets(output, subsets, as_table, split="lexicon")

    tiers: dict[str, int] = {}
    for entry in flat:
        tiers[str(entry["licence_tier"])] = tiers.get(str(entry["licence_tier"]), 0) + 1

    manifest = {
        "release_id": release_id,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "audit_release": selection["release"],
        "shortlist_count": len(selection["languages"]),
        "total_entries": len(flat),
        "languages_with_entries": sum(1 for v in languages.values() if v["entries"]),
        "languages_without_entries": sorted(
            c for c, v in languages.items() if not v["entries"]
        ),
        "entries_by_licence_tier": tiers,
        "licence": "CC-BY-SA-4.0",
        "licence_note": (
            "Share-alike, forced by the CC-BY-SA sources. Per-record 'licence', "
            "'licence_tier' and 'licence_restriction' say what each row actually permits: "
            "tier 1 is freely republishable, tier 2 carries a restriction (non-commercial or "
            "GPL copyleft), tier 3 is counted with the text withheld. Filter on "
            "licence_tier = 1 for a release with no further conditions."
        ),
        "entry_types": {
            "word": "a single-word headword and its translation",
            "phrase": "a multiword headword or gloss",
            "example_sentence": "a sentence illustrating a headword, from a dictionary",
            "token_gloss": "one token of a sentence glossed into another language",
        },
        "sources": {
            name: {k: v for k, v in meta.items()} for name, meta in SOURCE_META.items()
        },
        "languages": languages,
        "subsets": subset_report,
        "subset_note": (
            "'all' is every entry. The rest are <source>-<language>: where the entries came "
            "from, and which language they are for."
        ),
        "duplicates_collapsed": len(dropped),
        "skipped": skipped,
        "columns": COLUMNS,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return output, manifest


def build(release_id=None):
    selection = pivots.selection()
    rows = pivots.load_rows(pivots.DIST / selection["release"])
    targets = list(selection["languages"])

    entries, skipped = [], []
    for label, collector in (
        ("chikhapo", lambda: collect_chikhapo(targets, rows)),
        ("gatitos", lambda: collect_gatitos(targets, rows)),
        ("nusax_lexicon", lambda: collect_nusax_lexicon(targets, rows)),
        ("gilaki_top1000", lambda: collect_gilaki_top1000(targets, rows)),
        ("apertium", lambda: collect_apertium(targets, rows)),
        ("ladin_dizionar", lambda: collect_ladin_dizionar(targets, rows)),
        ("imtvault", lambda: collect_imtvault(targets, rows)),
        ("divital", lambda: collect_divital(targets, rows)),
    ):
        got, missed = collector()
        print(f"  {label:<18} {len(got):>8,} entries, {len(missed)} skipped", flush=True)
        entries += got
        skipped += [{"source": label, **entry} for entry in missed]

    entries, dropped = deduplicate(entries)
    print(f"  deduplicated: {len(dropped):,} collapsed -> {len(entries):,} entries")
    output, manifest = write_release(entries, skipped, dropped, selection, rows, release_id)
    print(f"\nrelease: {output}")
    print(f"languages with entries: {manifest['languages_with_entries']}/"
          f"{manifest['shortlist_count']}")
    print(f"entries: {manifest['total_entries']:,} "
          f"by licence tier: {manifest['entries_by_licence_tier']}")
    if manifest["languages_without_entries"]:
        print(f"no lexicon: {manifest['languages_without_entries']}")
    return output, manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-id", default=None)
    args = parser.parse_args(argv)
    build(args.release_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
