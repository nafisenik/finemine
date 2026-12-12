"""Gather the parallel training data that already exists for the shortlist languages.

This is the baseline a newly mined corpus has to beat. It covers the same languages and the
same pivot directions as the evaluation corpus, so the two are comparable.

Every record carries a ``corpus_type``, because the raw sentence totals are misleading on
their own. Bavarian looks well supplied at roughly 900,000 "sentences", but 86% of that is
XLEnt -- automatically extracted *named entity* pairs, not sentences -- and the remaining
14% is WikiMatrix and the wikimedia corpus, both automatically mined from the very
Wikipedia a new corpus would mine. Interlingua's 1.1M is 94% GNOME interface strings.
Classifying each corpus lets the baseline be split into data that genuinely competes with
human translation and data that does not:

    human_prose       professionally or community translated running text
    crowd_sentences   Tatoeba and similar volunteer sentence pairs
    religious         bible and similar translations
    subtitles         film and talk subtitles
    ui_strings        software interface messages
    auto_mined        sentence pairs aligned automatically from comparable text
    entity_list       automatically extracted named-entity or title pairs
    llm_translated    monolingual text run through an LLM with no grounding or evidence

``llm_translated`` is the newest and now the largest category, and it is the one a grounded
mining pipeline actually competes with. FineTranslations translated FineWeb2 into English
with Gemma3 27B across 500+ languages, and Lin et al. translated the Bavarian Wikipedia into
English with GPT-4. Both are blind: the model is given a passage and asked for a translation,
with no dictionary, no entity table and no retrieved evidence. Keeping them in their own
bucket rather than folding them into ``auto_mined`` matters, because they fail differently --
mining produces misaligned pairs of real sentences, while blind translation produces fluent
English for text that may not be in the language it is labelled as.

Sources: OPUS, which publishes direct download links per corpus and language pair under open
terms; the Tatoeba Challenge training splits where they exist; and FineTranslations. Corpora
whose terms do not permit redistribution are recorded in the manifest with their counts and
provenance but without text -- see REFERENCE_ONLY.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import shortlist_pivots as pivots  # noqa: E402
from build_eval_corpus import TATOEBA_REVISION, fetch, norm_key, _clean  # noqa: E402
from corpus_subsets import subset_name, write_subsets  # noqa: E402

CACHE = ROOT / "cache" / "baseline_corpus"
DIST = ROOT / "dist" / "baseline_corpus"
OPUS_API = "https://opus.nlpl.eu/opusapi/"

# How each OPUS corpus was produced. Unlisted corpora are reported as "unclassified" rather
# than guessed into a bucket, so an unexpected source cannot quietly count as human text.
CORPUS_TYPES = {
    "XLEnt": "entity_list",
    "LinguaTools-WikiTitles": "entity_list",
    "WikiMatrix": "auto_mined",
    "wikimedia": "auto_mined",
    "Wikipedia": "auto_mined",
    "CCMatrix": "auto_mined",
    "CCAligned": "auto_mined",
    "MultiCCAligned": "auto_mined",
    "ParaCrawl": "auto_mined",
    "NLLB": "auto_mined",
    "XLEnt-v1.2": "entity_list",
    "translatewiki": "ui_strings",
    "GNOME": "ui_strings",
    "KDE4": "ui_strings",
    "KDEdoc": "ui_strings",
    "Ubuntu": "ui_strings",
    "PHP": "ui_strings",
    "OpenOffice": "ui_strings",
    "LibreOffice": "ui_strings",
    "Mozilla-I10n": "ui_strings",
    "QED": "subtitles",
    "OpenSubtitles": "subtitles",
    "TED2020": "subtitles",
    "TED2013": "subtitles",
    "Tatoeba": "crowd_sentences",
    "tatoeba_challenge": "crowd_sentences",
    "bible-uedin": "religious",
    "JW300": "religious",
    "MultiParaCrawl": "auto_mined",
    "GlobalVoices": "human_prose",
    "News-Commentary": "human_prose",
    "infopankki": "human_prose",
    "ELRC": "human_prose",
    "WMT-News": "human_prose",
    "EUbookshop": "human_prose",
    "FineTranslations": "llm_translated",
    "bavarian_to_english": "llm_translated",
}

# Buckets that represent translation a human actually produced as running text. Used for the
# "does this language already have competing data" question the audit's saturation gate asks.
# llm_translated is deliberately absent: it is machine output, however fluent.
HUMAN_TYPES = ("human_prose", "crowd_sentences", "religious", "subtitles")

FINETRANSLATIONS = "HuggingFaceFW/finetranslations"
# GlotLID v4: the language identifier used to check that FineTranslations' own labels are
# right. Its labels are "<iso639-3>_<Script>", the same shape as a FineTranslations config
# name, so the expected label for a config is the config name itself.
GLOTLID_REPO = "cis-lmu/glotlid"
GLOTLID_FILE = "model_v4.bin"
FINETRANSLATIONS_PARQUET = (
    "https://huggingface.co/datasets/HuggingFaceFW/finetranslations/resolve/"
    "refs%2Fconvert%2Fparquet/{config}/train/0000.parquet"
)

# Which FineTranslations config holds each shortlist language. It is not the identity map and
# must not be assumed to be: FineTranslations follows ISO 639-3, where ``als`` is Tosk
# ALBANIAN, while ``als.wikipedia`` -- the Wikipedia this project mines -- is Alemannic. Its
# als_Latn config holds 8.6M Albanian documents (verified: Kosovo news sites, /sq/ URLs), and
# the Alemannic text is under gsw_Latn. Mapping als -> als_Latn would have trained an
# Alemannic model on Albanian and the scores would have looked merely bad, not wrong.
#
# A language absent here is absent from FineTranslations and is recorded as such; it is never
# substituted with a related config.
FINETRANSLATIONS_CONFIGS = {
    "als": "gsw_Latn",     # Alemannic. NOT als_Latn, which is Tosk Albanian.
    "bar": "bar_Latn",
    "glk": "glk_Arab",
    "azb": "azb_Arab",
    "nap": "nap_Latn",
    "lld": "lld_Latn",
    "skr": "skr_Arab",
    "bug": "bug_Latn",
    "ia": "ina_Latn",
}

# Corpora we can name and count but may not redistribute. Each becomes a manifest entry with
# its provenance and row count, and contributes no text, so the baseline stays honest about
# what exists without publishing anything we lack permission to publish.
LIN_REPO = "cis-lmu/bavarian_to_english"
REFERENCE_ONLY = {
    "bar": [{
        "corpus": "bavarian_to_english",
        "corpus_type": "llm_translated",
        "repo": LIN_REPO,
        "source_url": f"https://huggingface.co/datasets/{LIN_REPO}",
        "documents": 25_700,
        "pivot": "en",
        "method": "GPT-4 translation of the Bavarian Wikipedia into English, ungrounded",
        "citation": "Lin et al., SIGTYP 2025 (2025.sigtyp-1.13)",
        "why_reference_only": "the repository declares no licence, so redistribution is not "
                              "permitted; it is still trainable by anyone who downloads it "
                              "directly, and this project does exactly that in the "
                              "lin_blind arm of the data-value experiment",
    }],
}


def corpus_type(name: str) -> str:
    if name in CORPUS_TYPES:
        return CORPUS_TYPES[name]
    base = name.split("-")[0].split("_")[0]
    return CORPUS_TYPES.get(base, "unclassified")


def opus_packages(source: str, target: str) -> list[dict]:
    """Downloadable OPUS moses packages for one language pair."""
    query = urllib.parse.urlencode({
        "source": source, "target": target, "preprocessing": "moses", "version": "latest",
    })
    payload = fetch(f"{OPUS_API}?{query}")
    if not payload:
        return []
    data = json.loads(payload)
    items = data.get("corpora", data) if isinstance(data, dict) else data
    return [item for item in items if item.get("url")]


def read_moses_zip(payload: bytes, source: str, target: str) -> list[tuple[str, str]]:
    """Sentence pairs from an OPUS moses zip: two line-aligned plain-text members."""
    try:
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except zipfile.BadZipFile:
        return []
    members = [n for n in archive.namelist() if n.endswith((f".{source}", f".{target}"))]
    left = next((n for n in members if n.endswith(f".{source}")), None)
    right = next((n for n in members if n.endswith(f".{target}")), None)
    if not left or not right or left == right:
        # One member matching both suffixes means the codes are ambiguous for this archive,
        # and pairing a file with itself would manufacture identical "translations".
        return []
    src_lines = archive.read(left).decode("utf-8", "replace").splitlines()
    trg_lines = archive.read(right).decode("utf-8", "replace").splitlines()
    if len(src_lines) != len(trg_lines):
        # A length mismatch means the alignment cannot be trusted at all.
        return []
    return list(zip(src_lines, trg_lines))


def collect_opus(targets, rows, pivot_sets, workers: int = 6):
    """Every OPUS moses package for each target/pivot pair."""
    jobs = []
    for config in targets:
        iso = rows[config]["iso639_3"]
        for pivot in pivot_sets[config]:
            jobs.append((config, iso, pivot, rows[pivot]["iso639_3"]))

    records, notes = [], []

    def one(job):
        config, iso, pivot, pivot_iso = job
        local_notes = []
        # OPUS keys wiki-derived corpora by the Wikipedia prefix and others by ISO code, so
        # both spellings are tried for each side -- and every spelling is tried, then the
        # richest one kept. Stopping at the first spelling that returned anything at all is
        # what hid Alemannic: OPUS has nine als-en pairs (als being Tosk Albanian in ISO
        # 639-3) and 12,271 under gsw, so the nine were enough to end the search and the
        # real corpus was never seen. The union is not taken, because the same corpus found
        # under two spellings would then be counted twice.
        attempts: list[tuple[int, str, str, list]] = []
        tried = set()
        for left in dict.fromkeys([config, iso]):
            for right in dict.fromkeys([pivot, pivot_iso]):
                if not left or not right or (left, right) in tried:
                    continue
                tried.add((left, right))
                got = []
                for package in opus_packages(left, right):
                    payload = fetch(package["url"])
                    if not payload:
                        local_notes.append({"target": config, "pivot": pivot,
                                            "corpus": package.get("corpus"),
                                            "reason": "package not fetchable"})
                        continue
                    # Pivot first: every record is (src = pivot text, trg = target text),
                    # matching ``sl``/``tl`` below and the orientation of the eval corpus.
                    # Passing the target first silently swapped the two columns against
                    # their own labels, which also defeated the contamination check.
                    pairs = read_moses_zip(payload, right, left)
                    if not pairs:
                        local_notes.append({"target": config, "pivot": pivot,
                                            "corpus": package.get("corpus"),
                                            "reason": "no usable aligned member in archive"})
                        continue
                    name = package.get("corpus") or "unknown"
                    for src, trg in pairs:
                        if not src.strip() or not trg.strip():
                            continue
                        got.append({
                            "sl": pivot, "tl": config, "id": None,
                            "src": _clean(src), "trg": _clean(trg),
                            "split": "train",
                            "source": f"opus/{name}",
                            "source_url": f"https://opus.nlpl.eu/{name}",
                            "source_revision": str(package.get("version") or "latest"),
                            "licence": package.get("license") or "see OPUS corpus page",
                            "corpus": name,
                            "corpus_type": corpus_type(name),
                        })
                attempts.append((len(got), left, right, got))

        if not attempts:
            return [], local_notes
        best = max(attempts, key=lambda a: a[0])
        for count, left, right, _ in attempts:
            if (left, right) != (best[1], best[2]) and count:
                local_notes.append({
                    "target": config, "pivot": pivot,
                    "reason": f"OPUS {left}-{right} returned {count:,} pairs; kept "
                              f"{best[1]}-{best[2]} with {best[0]:,}",
                })
        return best[3], local_notes

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (got, local_notes) in enumerate(pool.map(one, jobs), 1):
            records += got
            notes += local_notes
            if index % 20 == 0 or index == len(jobs):
                print(f"    opus {index}/{len(jobs)} pairs, {len(records):,} records",
                      flush=True)
    return records, notes


def collect_tatoeba_train(targets, rows, iso2cfg, pairs, pivot_sets):
    """Tatoeba Challenge training splits, where the release ships one."""
    records, notes = [], []
    for config in targets:
        iso = rows[config]["iso639_3"]
        if not iso:
            continue
        for pair in pairs:
            left, _, right = pair.partition("-")
            if iso not in (left, right):
                continue
            other = right if left == iso else left
            if other == iso:
                continue
            pivot = iso2cfg.get(other) or other
            if pivot not in pivot_sets[config]:
                continue
            # The repository ships only test.txt per pair; training data is distributed as
            # per-pair tar archives on CSC object storage
            # (https://object.pouta.csc.fi/Tatoeba-Challenge/<pair>.tar), and only for pairs
            # large enough to have a training release. This path therefore finds nothing.
            # It is kept, and now records why, because the earlier version failed silently
            # and the resulting zero contribution looked deliberate. Tatoeba training text
            # still reaches the baseline through OPUS's Tatoeba corpus.
            url = ("https://raw.githubusercontent.com/Helsinki-NLP/Tatoeba-Challenge/"
                   f"{TATOEBA_REVISION}/data/test/{pair}/train.txt")
            payload = fetch(url)
            if not payload:
                notes.append({"target": config, "pivot": pivot, "corpus": "Tatoeba-Challenge",
                              "reason": "no train.txt in the repository for this pair",
                              "pair": pair})
                continue
            for line in payload.decode("utf-8", "replace").splitlines():
                parts = line.split("\t")
                if len(parts) < 4:
                    continue
                if parts[1].split("_")[0] == iso:
                    src, trg = parts[2], parts[3]
                elif parts[0].split("_")[0] == iso:
                    src, trg = parts[3], parts[2]
                else:
                    continue
                if not src.strip() or not trg.strip():
                    continue
                records.append({
                    "sl": pivot, "tl": config, "id": None,
                    "src": _clean(src), "trg": _clean(trg), "split": "train",
                    "source": "tatoeba_challenge",
                    "source_url": "https://github.com/Helsinki-NLP/Tatoeba-Challenge",
                    "source_revision": TATOEBA_REVISION,
                    "licence": "CC-BY-2.0-FR",
                    "corpus": "Tatoeba-Challenge",
                    "corpus_type": "crowd_sentences",
                })
    return records, notes


def finetranslations_parquet(config: str) -> Path | None:
    """The parquet export for one FineTranslations config, cached on disk.

    The parquet conversion branch is used rather than the main branch: it is one file per
    config for the sizes here, and the row groups carry the column statistics that make the
    chunk columns readable without loading the whole table.
    """
    target = CACHE / "finetranslations" / f"{config}.parquet"
    if target.exists() and target.stat().st_size > 0:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    url = FINETRANSLATIONS_PARQUET.format(config=config)
    # Streamed to disk rather than through ``fetch``: these files run to hundreds of
    # megabytes, and fetch holds the whole payload in memory and then keeps a second copy
    # under its own cache key. Written to a partial name first so an interrupted download
    # cannot be mistaken for a complete one on the next run.
    partial = target.with_suffix(".parquet.partial")
    request = urllib.request.Request(url, headers={"User-Agent": "gilaki-baseline/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=300) as response, \
             partial.open("wb") as handle:
            while True:
                block = response.read(1 << 20)
                if not block:
                    break
                handle.write(block)
    except urllib.error.HTTPError as error:
        partial.unlink(missing_ok=True)
        if error.code in (401, 403, 404):
            return None
        raise
    partial.replace(target)
    return target


def glotlid_model():
    """GlotLID v4, downloaded once and cached.

    Returns ``(model, labels)``. Returning the label set as well is not a convenience: a
    language GlotLID cannot predict must be handled differently from one it predicts and
    rejects, and conflating the two would silently delete an entire language.
    """
    from huggingface_hub import hf_hub_download
    import fasttext

    path = hf_hub_download(GLOTLID_REPO, GLOTLID_FILE, cache_dir=str(CACHE / "glotlid"))
    model = fasttext.load_model(path)
    return model, {label.removeprefix("__label__") for label in model.get_labels()}


def collect_finetranslations(targets, pivot_sets):
    """Chunk-aligned pairs from FineTranslations, English pivot only.

    Each row is one web document with ``og_chunks`` and ``translated_chunks`` -- parallel
    lists of the same length, which is worth checking rather than trusting and is checked
    below. Emitting one record per chunk pair instead of one per document keeps the pairs
    short enough to train on while preserving which document each came from, so the same
    data can be regrouped into paragraphs or documents later.

    Every chunk is re-identified with GlotLID v4 and dropped unless GlotLID's top label is
    the language the config claims. This is not defensive tidying. FineTranslations' own
    confidence score endorses its glk_Arab config at a median of 0.651, but GlotLID labels
    83% of that config's chunks fas_Arab -- Persian -- and only 11% Gilaki, with the rest
    Arabic, Balochi, Mazanderani and Turkish. bar_Latn is better and still 32% German. A
    baseline that passed those through would not be a Gilaki corpus at all, and the
    experiment built on it would be measuring Persian.

    The surviving records keep ``glotlid_label`` and ``glotlid_prob`` so the threshold stays
    tunable downstream, along with ``language_score`` (FineTranslations' own figure, kept for
    comparison) and ``document_id``, which lets the pairs be regrouped into paragraphs or
    documents later.
    """
    import pyarrow.parquet as pq

    model, known = glotlid_model()
    records, notes = [], []
    for config in targets:
        source_config = FINETRANSLATIONS_CONFIGS.get(config)
        if not source_config:
            notes.append({"target": config, "pivot": "en", "corpus": "FineTranslations",
                          "reason": "language not present in FineTranslations"})
            continue
        if "en" not in pivot_sets.get(config, ()):
            notes.append({"target": config, "pivot": "en", "corpus": "FineTranslations",
                          "reason": "English is not a pivot for this language"})
            continue
        path = finetranslations_parquet(source_config)
        if not path:
            notes.append({"target": config, "pivot": "en", "corpus": "FineTranslations",
                          "reason": f"parquet export not fetchable for {source_config}"})
            continue
        table = pq.read_table(path, columns=["id", "og_chunks", "translated_chunks",
                                             "og_language", "og_language_score", "url"])
        # The config name is the label FineTranslations assigned; og_language repeats it per
        # row. If they ever disagree the mapping above is wrong, which is the one mistake in
        # this function that would be invisible in the output.
        labels = set(table.column("og_language").to_pylist())
        if labels - {source_config}:
            raise SystemExit(f"{source_config}: unexpected og_language values "
                             f"{sorted(labels - {source_config})}")
        ids = table.column("id").to_pylist()
        originals = table.column("og_chunks").to_pylist()
        englishes = table.column("translated_chunks").to_pylist()
        scores = table.column("og_language_score").to_pylist()
        urls = table.column("url").to_pylist()
        # Candidate chunk pairs first, then one batched GlotLID pass over all of them.
        # fasttext's predict is far faster on a list than called per chunk, and the pass is
        # over tens of thousands of chunks per language.
        ragged = 0
        candidates = []
        for document, original, english, score, url in zip(ids, originals, englishes,
                                                           scores, urls):
            original, english = original or [], english or []
            if len(original) != len(english):
                ragged += 1
                continue
            for index, (target_text, pivot_text) in enumerate(zip(original, english)):
                if not target_text.strip() or not pivot_text.strip():
                    continue
                candidates.append((document, index, target_text, pivot_text, score, url))

        if source_config not in known:
            # GlotLID cannot predict this language, so it cannot verify it either. Keeping
            # the chunks unverified is the honest outcome; dropping them would delete a
            # language because our checker has a gap, not because the data is wrong.
            verdicts = [(None, None)] * len(candidates)
            notes.append({"target": config, "pivot": "en", "corpus": "FineTranslations",
                          "reason": f"GlotLID v4 has no {source_config} label; chunks kept "
                                    f"unverified"})
        else:
            labels, probabilities = model.predict(
                [text.replace("\n", " ").strip() for _, _, text, _, _, _ in candidates],
                k=1,
            )
            verdicts = [(label[0].removeprefix("__label__"), float(probability[0]))
                        for label, probability in zip(labels, probabilities)]

        rejected = collections.Counter()
        kept_before = len(records)
        for (document, index, target_text, pivot_text, score, url), (label, probability) \
                in zip(candidates, verdicts):
            if label is not None and label != source_config:
                rejected[label] += 1
                continue
            records.append({
                # src = pivot (English), trg = target language, matching collect_opus.
                "sl": "en", "tl": config, "id": None,
                "src": _clean(pivot_text), "trg": _clean(target_text),
                "split": "train",
                "source": "finetranslations",
                "source_url": f"https://huggingface.co/datasets/{FINETRANSLATIONS}",
                "source_revision": source_config,
                "licence": "ODC-BY-1.0",
                "corpus": "FineTranslations",
                "corpus_type": "llm_translated",
                "document_id": document,
                "chunk_index": index,
                "language_score": round(float(score), 4),
                "document_url": url or "",
                "glotlid_label": label,
                "glotlid_prob": round(probability, 4) if probability is not None else None,
            })

        kept = len(records) - kept_before
        if ragged:
            notes.append({"target": config, "pivot": "en", "corpus": "FineTranslations",
                          "reason": f"{ragged} documents had unequal chunk counts "
                                    f"and were skipped"})
        if rejected:
            notes.append({
                "target": config, "pivot": "en", "corpus": "FineTranslations",
                "reason": "GlotLID v4 disagreed with the FineTranslations label",
                "chunks_offered": len(candidates),
                "chunks_kept": kept,
                "chunks_rejected": sum(rejected.values()),
                "rejected_as": dict(rejected.most_common(10)),
            })
        share = f"{kept / len(candidates):.0%}" if candidates else "n/a"
        top = ", ".join(f"{label} {count:,}" for label, count in rejected.most_common(3))
        print(f"    finetranslations {config} <- {source_config}: {len(ids):,} documents, "
              f"{kept:,}/{len(candidates):,} chunks pass GlotLID ({share})"
              + (f"; rejected as {top}" if top else ""), flush=True)
    return records, notes


# ------------------------------------------------------------------- contamination & output


def eval_keys(eval_release: Path) -> dict:
    """Target-side keys of every evaluation record, for the contamination check.

    Keyed on the target sentence alone, not on the (source, target) pair. A pair key is far
    too weak: the same reference sentence is routinely paired with a different source -- a
    paraphrase, or the same sentence in another pivot language -- and a model that has
    memorised the reference scores just as highly either way. Keying on pairs let 24,110 of
    37,386 evaluation sentences through on the first build.
    """
    keys: dict[str, set] = {}
    for path in sorted((eval_release / "languages").glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if not record.get("trg"):
                    continue
                keys.setdefault(record["tl"], set()).add(norm_key(record["trg"]))
    return keys


def drop_contamination(records, keys):
    """Remove training records whose target side appears in the evaluation set.

    Tatoeba is the expected offender: its Challenge test and training splits are drawn from
    the same pool, and OPUS ships the whole Tatoeba corpus including the held-out sentences.
    Leaving them in would let a baseline train on its own test set.

    This compares ``record["trg"]`` against evaluation target text, so it only works if the
    two corpora agree on orientation. They now do -- see the note in ``collect_opus``.
    """
    kept, removed = [], []
    for record in records:
        if norm_key(record["trg"]) in keys.get(record["tl"], ()):
            removed.append(record)
            continue
        kept.append(record)
    return kept, removed


def deduplicate(records):
    seen, out = set(), []
    for record in records:
        key = (record["tl"], record["sl"], norm_key(record["src"]), norm_key(record["trg"]))
        if key in seen:
            continue
        seen.add(key)
        out.append(record)
    return out


def write_release(records, notes, removed, selection, rows, eval_release, release_id=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    release_id = release_id or time.strftime("baseline_%Y%m%dT%H%M%SZ", time.gmtime())
    output = DIST / release_id
    (output / "languages").mkdir(parents=True, exist_ok=True)

    by_language: dict[str, list[dict]] = {}
    for record in records:
        by_language.setdefault(record["tl"], []).append(record)

    # document_id/chunk_index/language_score exist only for chunk-aligned sources; OPUS ships
    # loose sentence pairs with no document of origin, so they stay null there rather than
    # being invented.
    columns = ["sl", "tl", "id", "src", "trg", "split", "source", "source_url",
               "source_revision", "licence", "corpus", "corpus_type",
               "document_id", "chunk_index", "language_score", "document_url",
               "glotlid_label", "glotlid_prob"]
    types = {"id": pa.int64(), "chunk_index": pa.int64(), "language_score": pa.float64(),
             "glotlid_prob": pa.float64()}
    schema = pa.schema([(name, types.get(name, pa.string())) for name in columns])

    summary, flat = {}, []
    for config in sorted(by_language):
        items = by_language[config]
        items.sort(key=lambda r: (r["corpus_type"], r["corpus"], r["sl"], r["src"]))
        for index, record in enumerate(items):
            record["id"] = index
        with (output / "languages" / f"{config}.jsonl").open("w", encoding="utf-8") as handle:
            for record in items:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        flat += items
        by_type: dict[str, int] = {}
        for record in items:
            by_type[record["corpus_type"]] = by_type.get(record["corpus_type"], 0) + 1
        human = sum(count for kind, count in by_type.items() if kind in HUMAN_TYPES)
        summary[config] = {
            "language_name": rows[config]["language_name"],
            "opportunity_rank": rows[config]["opportunity_rank"],
            "records": len(items),
            "human_records": human,
            "human_share": round(human / len(items), 4) if items else 0.0,
            "pivots": sorted({r["sl"] for r in items}),
            "corpora": sorted({r["corpus"] for r in items}),
            "by_corpus_type": dict(sorted(by_type.items(), key=lambda kv: -kv[1])),
        }

    def as_table(items):
        return pa.Table.from_pylist(
            [{column: record.get(column) for column in columns} for record in items],
            schema=schema,
        )

    pq.write_table(as_table(flat), output / "baseline.parquet", compression="zstd")

    # One subset per corpus and language: "<corpus>-<language>" says where the training
    # data came from and which language it is for -- wikimatrix-bar, xlent-bar, tatoeba-bar.
    # The evaluation corpus names its subsets the same way, so a name present in both
    # identifies one body of data with its training split here and its test split there.
    #
    # Alongside those: "all", and subsets by how the data was produced, because that is the
    # distinction the totals hide. "human" is the only part that genuinely competes with a
    # newly translated corpus.
    # Only "all" and the per-corpus subsets. ``corpus_type`` stays as a column, so the
    # human/automatic split is still one filter away without multiplying the subset list.
    subsets = {"all": list(flat)}
    for corpus, language in sorted({(r["corpus"], r["tl"]) for r in flat}):
        subsets[subset_name(corpus, language)] = [
            r for r in flat if r["corpus"] == corpus and r["tl"] == language
        ]

    subset_meta = write_subsets(output, subsets, as_table, split="train",
                               human_types=HUMAN_TYPES)

    total = sum(s["records"] for s in summary.values())
    total_human = sum(s["human_records"] for s in summary.values())
    manifest = {
        "release_id": release_id,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "audit_release": selection["release"],
        "eval_release": eval_release.name,
        "shortlist_count": selection["count"],
        "languages_with_records": len(summary),
        "total_records": total,
        "human_records": total_human,
        "human_share": round(total_human / total, 4) if total else 0.0,
        "contaminated_records_removed": len(removed),
        "corpus_types": {
            "human_prose": "professionally or community translated running text",
            "crowd_sentences": "volunteer sentence pairs, chiefly Tatoeba",
            "religious": "bible and similar translations",
            "subtitles": "film and talk subtitles",
            "ui_strings": "software interface messages",
            "auto_mined": "sentence pairs aligned automatically from comparable text",
            "entity_list": "automatically extracted named-entity or title pairs",
            "llm_translated": ("monolingual text translated by an LLM with no grounding, "
                               "dictionary or retrieved evidence"),
            "unclassified": "corpus not in the classification table; not counted as human",
        },
        "reference_only": REFERENCE_ONLY,
        "reference_only_note": (
            "Corpora that exist and are trainable but whose terms do not permit "
            "redistribution here. They are listed with their provenance and size so the "
            "baseline is honest about what a practitioner could obtain, and they carry no "
            "text in this release."
        ),
        "human_types": list(HUMAN_TYPES),
        "subsets": subset_meta,
        "subset_note": (
            "'all' is every record. The rest are one per corpus and language, named "
            "'<corpus>-<language>', matching the evaluation corpus's naming. The "
            "human/automatic distinction is a 'corpus_type' column rather than a subset, so "
            "it can be filtered without multiplying the subset list."
        ),
        "licence": "CC-BY-SA-4.0",
        "licence_note": (
            "Mixed upstream licences; every record carries its own licence field and the "
            "OPUS corpus it came from. Consult the named OPUS corpus page before "
            "redistributing any single subset."
        ),
        "languages": summary,
        "notes": notes[:500],
        "note_count": len(notes),
        "columns": columns,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return output, manifest


def build(release_id=None, eval_release: Path | None = None, workers: int = 6):
    selection = pivots.selection()
    rows = pivots.load_rows(pivots.DIST / selection["release"])
    targets = list(selection["languages"])
    iso2cfg = pivots.iso_to_config(rows)

    eval_root = ROOT / "dist" / "eval_corpus"
    eval_release = eval_release or sorted(
        p for p in eval_root.glob("eval_*") if (p / "manifest.json").exists()
    )[-1]
    print(f"evaluation corpus: {eval_release.name}")

    # Same directions as the evaluation set: the structural pivots plus whatever the test
    # sets actually attested, so train and test cover the same pairs.
    with (eval_release / "manifest.json").open(encoding="utf-8") as handle:
        eval_manifest = json.load(handle)
    pivot_sets = {}
    for config in targets:
        structural = set(pivots.structural_pivots(config, rows))
        attested = set(eval_manifest["languages"].get(config, {}).get("pivots") or [])
        pivot_sets[config] = sorted(
            p for p in structural | attested
            if p in rows and pivots.acceptable_pivot(config, p, rows)[0]
        )
    print(f"pairs to query: {sum(len(v) for v in pivot_sets.values())}")

    with (ROOT / "cache" / "lang_audit" / "sources" / "tatoeba_challenge.json").open(
        encoding="utf-8"
    ) as handle:
        tatoeba_pairs = json.load(handle)["data"]["test_pairs"]["pairs"]

    records, notes = collect_opus(targets, rows, pivot_sets, workers=workers)
    print(f"  opus                 {len(records):>9,} records, {len(notes)} notes")
    extra, more = collect_tatoeba_train(targets, rows, iso2cfg, tatoeba_pairs, pivot_sets)
    print(f"  tatoeba train splits {len(extra):>9,} records")
    records += extra
    notes += more

    extra, more = collect_finetranslations(targets, pivot_sets)
    print(f"  finetranslations     {len(extra):>9,} records")
    records += extra
    notes += more

    before = len(records)
    records = deduplicate(records)
    print(f"  deduplicated:        {before - len(records):>9,} collapsed")

    keys = eval_keys(eval_release)
    records, removed = drop_contamination(records, keys)
    print(f"  contamination:       {len(removed):>9,} training records matched an eval pair")

    output, manifest = write_release(
        records, notes, removed, selection, rows, eval_release, release_id
    )
    print(f"\nrelease: {output}")
    return output, manifest


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-id", default=None)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    _output, manifest = build(args.release_id, workers=args.workers)
    print(f"languages: {manifest['languages_with_records']}/{manifest['shortlist_count']}")
    print(f"records: {manifest['total_records']:,}  "
          f"human: {manifest['human_records']:,} ({manifest['human_share']:.1%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
