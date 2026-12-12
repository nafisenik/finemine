"""Build parallel data by grounding a low-resource Wikipedia page against its counterparts.

The two existing ways to manufacture parallel text each give up something. Mining
(WikiMatrix) is faithful to real human sentences but purely extractive: it can only keep pairs
that already align, and cannot repair a near match. Blind back-translation (FineTranslations)
is generative and unlimited but never sees the genuine other-language page, so it drifts with
nothing to check against. This pipeline does the third thing: it translates the low-resource
page and *grounds* that translation on the genuine parallel pages reached through Wikidata
interlanguage links.

Four rules shape every prompt here, and the scoring stage checks all four:

1. **The low-resource page is the source.** Only it is translated. The parallel pages are
   evidence about wording -- how a name is conventionally spelled in the target language, which
   term of art is used -- and never a source of content.
2. **No fact enters from the evidence.** A German and a Gilaki article on the same town
   routinely disagree and cover different years. If the evidence cannot support a claim, the
   translation says what the source says, or abstains. Importing the richer page's knowledge
   would look like a better translation and be a worse dataset.
3. **Only the low-resource language is translated into high-resource languages.** Mazanderani
   contributes evidence for Gilaki because it shares 1%+ of articles, but it is not a
   high-resource language, so nothing is generated into it.
4. **Intentional foreign script is left alone.** A Han string that appears in both the Gilaki
   and the English page is there on purpose -- a name in its own script, a term being glossed.
   Those spans are detected before the prompt is built, declared in it, and verified after.

Output follows Google SMOL's ``smoldoc`` shape -- ``srcs``/``trgs`` as aligned sentence lists
with ``sep`` holding what separated each sentence -- so a record is usable sentence by sentence
and still reassembles into a consistent document.

Stages, run in order and each resumable:

    index     build the Wikidata-id row-group index for the wikis a run will read
    pages     choose FineWiki pages and gather their parallel articles
    generate  translate those pages, pushing each batch to the Hub
    score     report the measurable properties of a run
    publish   upload this script and its configs as a second dataset

The one strategy -- the grounded prompt -- lives in
``configs/grounded_alignment/prompts/grounded.json`` and per-language knowledge in
``configs/grounded_alignment/languages/*.json``; neither is hard-coded here. The runner still
supports several strategies and several stages each, so a variant can be added as a file
without touching this module.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

CONFIG = ROOT / "configs" / "grounded_alignment"
CACHE = ROOT / "cache" / "grounded_alignment"
DIST = ROOT / "dist" / "grounded_alignment"

FINEWIKI = "HuggingFaceFW/finewiki"

# The local duolane proxy, which serves the Codex models (gpt-6-astra, gpt-6-sol and their
# siblings) in the Anthropic Messages shape under its own Codex login.
DUOLANE_PROXY = "http://127.0.0.1:18765/v1"
DATA_DATASET = "sigiranic/grounded-alignment-wiki"
PIPELINE_DATASET = "sigiranic/grounded-alignment-pipeline"

SECRET_PATTERN = re.compile(rb"hf_[A-Za-z0-9]{20,}")

# A target language needs real parallel text of its own for a translation into it to be
# worth producing. Ten million OPUS pairs against English is the line: it keeps Persian,
# Georgian, Punjabi and Swahili, and drops Central Kurdish (66k), Kurmanji (610k) and
# Lombard (8.8M), all three of which the audit still calls high-resource anchors.
MIN_PARALLEL_PAIRS = 10_000_000

# Wikipedias whose articles are overwhelmingly bot-generated from gazetteers and species
# databases. They reach the evidence lists through raw article overlap -- a Navajo or Ladin
# page about a village has a Cebuano "counterpart" because Lsjbot made one from GeoNames --
# but that counterpart is a sentence of template text, so it can say nothing about wording.
# Excluded from evidence rather than filtered later, because Cebuano is seven parquet files
# and indexing it is the second largest cost in the whole pipeline after English.
BOT_GENERATED_WIKIS = {"ceb"}


# ----------------------------------------------------------------------------- configuration


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def language_config(code: str) -> dict:
    path = CONFIG / "languages" / f"{code}.json"
    if not path.exists():
        raise SystemExit(f"no language config for {code}: expected {path}")
    return load_json(path)


def strategy_config(name: str) -> dict:
    path = CONFIG / "prompts" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"no strategy config named {name}: expected {path}")
    return load_json(path)


def available_strategies() -> list[str]:
    return sorted(p.stem for p in (CONFIG / "prompts").glob("*.json"))


# --------------------------------------------------------------------------- text and scripts


# The same full-stop inventory FineTranslations uses, so a sentence boundary is recognised in
# any of these scripts rather than only in Latin text.
FULL_STOP_MARKS = "".join([
    ".", "։", "۔", "܁", "܂", "።", "᙮", "᠃",
    "᠉", "⳹", "⳾", "⸼", "。", "꓿", "꘎", "꛳",
    "︒", "﹒", "．", "｡",
])
EXTRA_DELIMITERS = "!?…。！？؟؛"
SENTENCE_END = re.compile(rf"[{re.escape(FULL_STOP_MARKS + EXTRA_DELIMITERS)}]+[\"'»”’\)\]]*\s*")

# Abbreviations that end in a full stop and must not end a sentence. The Bavarian runs showed
# punctuation-based splitters breaking "Hl. Hippolyt" and "Gen. William" into fragments, which
# then get translated as if they were sentences.
ABBREVIATIONS = {
    "hl", "gen", "st", "nr", "bzw", "usw", "etc", "ca", "vgl", "dr", "prof", "mr", "mrs",
    "ms", "jr", "sr", "vs", "approx", "no", "fig", "ed", "eds", "vol", "pp", "al", "u",
    "z", "d", "n", "bd", "jh", "abb", "ing", "dipl",
}


def script_of(char: str) -> str | None:
    """The script a character belongs to, or None if it carries no script."""
    if not char.isalpha():
        return None
    try:
        name = unicodedata.name(char)
    except ValueError:
        return None
    # Unicode names Han characters "CJK UNIFIED IDEOGRAPH-xxxx"; other scripts lead with their
    # own name, so the first word identifies the script in both cases.
    return name.split()[0]


def scripts_in(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for char in text or "":
        found = script_of(char)
        if found:
            counts[found] = counts.get(found, 0) + 1
    return counts


def is_prose_line(line: str) -> bool:
    """Whether a FineWiki line is running prose worth translating.

    FineWiki keeps the article's structure, so a page carries headings, coordinate strings,
    list items, image captions and reference lists alongside its prose. Translating those
    produces pairs that teach a model to render table furniture.
    """
    stripped = line.strip()
    if len(stripped) < 2:
        return False
    if stripped.startswith(("#", "*", "-", "|", "!", ":", ";", "{", "[")):
        return False
    if stripped.startswith(("http://", "https://")):
        return False
    letters = sum(1 for c in stripped if c.isalpha())
    if letters < max(3, len(stripped) // 4):
        # Mostly digits and punctuation: coordinates, measurements, bare dates.
        return False
    if re.fullmatch(r"[\d\s.,;:°'\"\-–—/()]+", stripped):
        return False
    return True


def segment(text: str) -> tuple[list[str], list[str]]:
    """Split prose into sentences, returning the sentences and what separated each.

    The separators are kept so the document can be rebuilt exactly, which is what makes a
    SMOLDOC record both a list of sentence pairs and one coherent document.
    """
    sentences: list[str] = []
    separators: list[str] = []
    for line in (text or "").splitlines():
        if not is_prose_line(line):
            continue
        # ``start`` is where the current sentence begins and ``position`` is where to look for
        # the next terminator. They are separate because an abbreviation moves the scan on
        # without ending the sentence; advancing both would silently discard everything
        # before it, turning "Da Hl. Hippolyt is da Patron." into "Hippolyt is da Patron."
        start = position = 0
        while position < len(line):
            match = SENTENCE_END.search(line, position)
            if match is None:
                break
            end = match.end()
            word = re.search(r"(\w+)\.\s*$", line[start:end])
            if word and word.group(1).lower().strip(".") in ABBREVIATIONS:
                position = end
                continue
            body = line[start:end].strip()
            if body:
                sentences.append(body)
                separators.append(" ")
            start = position = end
        tail = line[start:].strip()
        if tail:
            sentences.append(tail)
            separators.append(" ")
        if separators:
            separators[-1] = "\n"
    if separators:
        separators[-1] = ""
    return sentences, separators


def strip_title_heading(text: str) -> str:
    """FineWiki prefixes each page with a markdown ``# Title`` line."""
    lines = (text or "").splitlines()
    if lines and lines[0].startswith("# "):
        return "\n".join(lines[1:]).strip()
    return (text or "").strip()


FOREIGN_SPAN = re.compile(r"[^\W\d_]{1,60}", re.UNICODE)


def protected_spans(source: str, evidence: list[str], native: set[str],
                    target: set[str]) -> list[str]:
    """Spans in a script foreign to both the source and target language, present in evidence.

    A Han string inside a Gilaki article is not an accident of encoding; it is a name or a
    term written in its own script deliberately, and the English article almost always carries
    the identical string. Translating or transliterating it destroys information that both
    pages agreed on, so these spans are pulled out, declared in the prompt, and checked
    afterwards.
    """
    allowed = native | target | {"LATIN", "COMMON"}
    found: dict[str, None] = {}
    for match in FOREIGN_SPAN.finditer(source or ""):
        span = match.group(0)
        counts = scripts_in(span)
        if not counts:
            continue
        if any(script in allowed for script in counts):
            continue
        if not any(span in (document or "") for document in evidence):
            # Only honour it when a parallel page agrees; a lone oddity may be an artefact.
            continue
        found[span] = None
    return sorted(found)


# --------------------------------------------------------------------------- FineWiki access


def wiki_name(config: str) -> str:
    """FineWiki names its subsets after the wiki, not the language code."""
    return f"{config.replace('-', '_')}wiki"


_FINEWIKI_FILES: list[str] = []


def finewiki_paths(config: str) -> list[str]:
    from huggingface_hub import HfApi

    if not _FINEWIKI_FILES:
        # One listing for the whole repository, reused for every language: FineWiki has
        # roughly three hundred subsets and the index stage asks about dozens of them.
        _FINEWIKI_FILES.extend(
            HfApi(token=finewiki_token()).list_repo_files(FINEWIKI, repo_type="dataset"))
    api_files = _FINEWIKI_FILES
    prefix = f"data/{wiki_name(config)}/"
    return sorted(f for f in api_files
                  if f.startswith(prefix) and f.endswith(".parquet"))


BLOCK_SIZE = 64 * 1024 * 1024
QID_INDEX = CACHE / "qid_index"
# Where a locally downloaded copy of the needed FineWiki subsets lives, laid out exactly as
# the repository (``data/<wiki>/<file>.parquet``). Reads prefer it over the network. It sits
# beside the other caches rather than under the grounded-alignment one because it is shared,
# large, and downloaded with a plain ``snapshot_download`` into ``cache/finewiki_local``.
LOCAL_FINEWIKI = ROOT / "cache" / "finewiki_local"


def finewiki_token() -> str | None:
    """The token to read FineWiki with, which is deliberately none when there isn't one.

    FineWiki is public, so reading it needs no credential. That matters because the heavy
    parquet scanning is meant to run on a shared GPU server, and a job that needs no secret
    is a job whose secret cannot be left behind in a shell history, a log or a home
    directory. The publishing token is still used when it is available locally, since an
    authenticated read gets a higher rate limit.
    """
    try:
        from hf_publishing_auth import publishing_token

        return publishing_token()
    except Exception:  # noqa: BLE001 - no Keychain, no token, anonymous is correct
        return None


def _finewiki_handle(path: str, token: str | None):
    """Open one FineWiki parquet file, from local disk if it has been downloaded there.

    Streaming the files over the network is fine for a few pages, but reading the English
    counterparts of hundreds of pages means thousands of range requests, and over a home
    connection that is the slowest thing in the pipeline by far. Once the subset is on disk
    under ``LOCAL_FINEWIKI`` -- which ``snapshot_download`` puts it there -- every read is a
    local file and the network is out of the loop entirely.
    """
    local = LOCAL_FINEWIKI / path
    if local.exists():
        return open(local, "rb")

    from huggingface_hub import HfFileSystem

    # The default fsspec block size issues a separate small range request per row group.
    # Asking for 64 MiB blocks instead cut a full pass over English Wikipedia's
    # ``wikidata_id`` column from 185 to 82 seconds.
    filesystem = HfFileSystem(token=token)
    return filesystem.open(f"datasets/{FINEWIKI}/{path}", "rb", block_size=BLOCK_SIZE)


def qid_index(config: str, path: str, token: str | None = None) -> dict[str, int]:
    """Map every Wikidata id in one parquet file to the row group holding it.

    The audit's cached per-file Q-number arrays say *which file* a page is in but not where
    inside it, and a file is four hundred-odd row groups. Without this, finding ten pages
    meant reading the ``wikidata_id`` column of every group -- a minute and a half per file,
    repeated on every run. Built once per file and cached, so the second run is instant.
    """
    import numpy as np
    import pyarrow.parquet as pq

    QID_INDEX.mkdir(parents=True, exist_ok=True)
    cache = QID_INDEX / f"{config}__{Path(path).stem}.npz"
    if cache.exists():
        stored = np.load(cache)
        return dict(zip(stored["qids"].tolist(), stored["groups"].tolist()))

    qids: list[int] = []
    groups: list[int] = []
    with _finewiki_handle(path, token) as handle:
        parquet = pq.ParquetFile(handle, pre_buffer=True)
        for group in range(parquet.num_row_groups):
            column = parquet.read_row_group(group, columns=["wikidata_id"]).column(0)
            for value in column.to_pylist():
                number = qid_number(value)
                if number is not None:
                    qids.append(number)
                    groups.append(group)
    np.savez(cache, qids=np.array(qids, dtype=np.int64), groups=np.array(groups, dtype=np.int32))
    return dict(zip(qids, groups))


def read_finewiki(config: str, columns: list[str], *, wikidata_ids: set[str] | None = None,
                  limit: int | None = None) -> list[dict]:
    """Rows of one FineWiki subset, read over the network a row group at a time.

    English Wikipedia is fifteen parquet files holding millions of rows, and the first version
    of this function called ``hf_hub_download`` on each one. That downloads the whole file --
    tens of gigabytes for English alone, on a machine whose Hugging Face cache was already
    241 GB and had 6 GB of disk left. Reading through ``HfFileSystem`` instead fetches only
    the byte ranges for the requested columns of the row groups actually scanned, so looking
    up ten Wikidata ids in English Wikipedia transfers megabytes and caches nothing.
    """
    import pyarrow.parquet as pq

    token = finewiki_token()
    wanted = set(wikidata_ids or ())
    numbers = {qid_number(q) for q in wanted} - {None}
    out: list[dict] = []
    paths = finewiki_paths(config)
    if wanted:
        # The audit also cached a Q-number array per *file*, so the file holding a given page
        # is known before anything is opened. English Wikipedia is fifteen files totalling
        # some 37 GB, and almost all of them cannot contain a hit.
        narrowed = [p for p in paths
                    if (part := file_qids(config, p)) is None or numbers & part]
        if narrowed:
            paths = narrowed
    for path in paths:
        if wanted:
            index = qid_index(config, path, token)
            groups = sorted({index[n] for n in numbers if n in index})
            if not groups:
                continue
        with _finewiki_handle(path, token) as handle:
            parquet = pq.ParquetFile(handle, pre_buffer=True)
            if not wanted:
                groups = list(range(parquet.num_row_groups))
            # Read every needed row group of this file in ONE call. ``read_row_groups`` with
            # pre-buffering coalesces their byte ranges into a handful of large reads instead
            # of the hundreds of tiny ones that reading each group separately would make --
            # the difference between forty minutes and a couple of minutes for Gilaki's
            # English counterparts over a slow link.
            for start in range(0, len(groups), 64):
                chunk = groups[start:start + 64]
                rows = parquet.read_row_groups(chunk, columns=columns).to_pylist()
                if wanted:
                    rows = [r for r in rows if r.get("wikidata_id") in wanted]
                out += rows
                if limit is not None and not wanted and len(out) >= limit:
                    return out[:limit]
            if wanted and {r["wikidata_id"] for r in out} >= wanted:
                return out
    return out


def file_qids(config: str, path: str) -> set[int] | None:
    """Q-numbers held by one FineWiki parquet file, from the audit's per-file index.

    Returns None when the index has no entry for that file, in which case the caller must
    not skip the file -- an absent index means unknown, not empty.
    """
    import numpy as np

    stem = Path(path).stem                       # "000_00003" -> part 3 of this wiki
    part = stem.rsplit("_", 1)[-1]
    try:
        number = int(part)
    except ValueError:
        return None
    candidate = ROOT / "cache" / "lang_audit" / "qid_parts" / f"{config}__{number:04d}.npy"
    if not candidate.exists():
        return None
    return set(np.load(candidate).tolist())


def cached_qids(config: str) -> set[int] | None:
    """Wikidata item numbers for one wiki, from the audit's own cached index.

    ``lang_audit_overlap.py`` already walked every FineWiki subset and saved a sorted array of
    integer Q-numbers per language to compute the shared-article matrix. Reusing it answers
    "does this page exist in that language?" without opening a parquet file at all, which is
    what makes it affordable to select only pages that actually have parallel articles.
    """
    import numpy as np

    path = ROOT / "cache" / "lang_audit" / "qids" / f"{config}.npy"
    if not path.exists():
        return None
    return set(np.load(path).tolist())


def qid_number(wikidata_id: str) -> int | None:
    match = re.fullmatch(r"Q(\d+)", wikidata_id or "")
    return int(match.group(1)) if match else None


def _file_wikidata_ids(config: str, path: str, token: str | None) -> list[str]:
    """Every Wikidata id in one source file, as "Q..." strings, from the cached index.

    ``qid_index`` already maps each id to its row group and caches the result, so this reuses
    that single pass rather than reading the id column a second time.
    """
    return [f"Q{number}" for number in qid_index(config, path, token)]


def choose_pages(config: str, count: int, *, min_chars: int, max_chars: int,
                 min_sentences: int, require: list[str] = ()) -> list[dict]:
    """Pages long enough to be worth translating and short enough to stay in one prompt.

    ``require`` names languages that must also have an article on the same Wikidata item.
    Without it most selected pages have no counterpart and there is nothing to ground the
    translation on, so grounding would silently reduce to a blind translation. Membership is
    checked against the audit's cached Q-number index, so it costs nothing.

    Ordering is by Q-number so a rerun picks the same pages: comparing strategies only means
    something if they ran on identical input.
    """
    needed = [qids for qids in (cached_qids(c) for c in require) if qids]

    # Finding the pages worth reading must not mean reading every page. The source wiki's
    # article bodies are almost the whole file, and streaming all of them to keep ten pages
    # took thirteen minutes for a single small wiki. Instead, find the Wikidata ids that have
    # a counterpart in every required language -- which needs only the id, read from the
    # per-file index -- and read the full text of just those, in id order, via the row-group
    # index, stopping once enough pass the length and sentence thresholds.
    token = finewiki_token()
    eligible: list[int] = []
    for path in finewiki_paths(config):
        for number in qid_index(config, path, token):
            if all(number in qids for qids in needed):
                eligible.append(number)
    eligible.sort()

    candidates: list[dict] = []
    # Read in generous chunks: most eligible pages still fail the length window, so asking for
    # exactly ``count`` ids would mean many rounds. A chunk of roughly six times the target
    # finds ten good pages in one or two reads for every wiki here.
    chunk = max(count * 6, 60)
    for start in range(0, len(eligible), chunk):
        ids = {f"Q{n}" for n in eligible[start:start + chunk]}
        rows = read_finewiki(config, ["wikidata_id", "title", "text", "url", "page_id"],
                             wikidata_ids=ids)
        for row in sorted(rows, key=lambda r: qid_number(r["wikidata_id"]) or 0):
            body = strip_title_heading(row["text"])
            if not (min_chars <= len(body) <= max_chars):
                continue
            sentences, _separators = segment(body)
            if len(sentences) < min_sentences:
                continue
            candidates.append({**row, "body": body, "sentence_count": len(sentences),
                               "qid_number": qid_number(row["wikidata_id"])})
        if len(candidates) >= count:
            break
    candidates.sort(key=lambda r: r["qid_number"])
    # Some wikis carry more than one page for a single Wikidata item (a redirect kept as its
    # own row, say). They would become duplicate documents with identical ids, so keep the
    # first page for each item.
    unique, seen = [], set()
    for candidate in candidates:
        if candidate["wikidata_id"] in seen:
            continue
        seen.add(candidate["wikidata_id"])
        unique.append(candidate)
    return unique[:count]


# --------------------------------------------------------------------- language pair planning


def plan_languages(config: str, *, max_targets: int, max_related_evidence: int = 2) -> dict:
    """Which languages supply evidence for this one, and which ones we translate into.

    Evidence is deliberately *narrow*. More parallel articles do not keep helping: past a
    couple of closely related pages they add tokens, cost and the chance of the model drifting
    into a reference article's content, with no new information about wording. So evidence is
    English plus at most ``max_related_evidence`` related languages, and only ones that bring
    real completion -- the audit's "material partners", better than 1% of this language's own
    article cover -- ranked by relatedness then coverage. For Gilaki that is English, Persian
    and Mazanderani, not the six-language pile that English, Persian, Tajik, Kurdish, Sorani
    and Mazanderani would make.

    Targets are narrow too, and must not be chosen by article overlap. Overlap is dominated by
    bot-generated wikis: ranking Ladin's partners by shared articles puts Cebuano first and
    Italian nowhere, and does the same to Piedmontese and Navajo. Worse, it ranked Serbian
    above Georgian for Megrelian, when Georgian is the one language the whole Megrelian
    exercise is about. So targets come from the audit's *structural* pivots, which apply the
    Glottolog family filter built precisely to strip those artefacts: always English, then the
    single highest-resource closely related language.

    A target must also be high-resource: a translation into a language with no resources of
    its own is not useful training data. Mazanderani is the clear case -- it earns its place
    as evidence for Gilaki through shared articles and genealogy, and is never a target.
    """
    import shortlist_pivots as pivots

    rows = pivots.load_rows()
    row = rows[config]
    material = [c for c in (row.get("coverage_material_partners") or []) if c in rows]
    structural = [c for c in pivots.structural_pivots(config, rows) if c in rows]
    relative = row.get("closest_related_high_resource_language")

    def parallel_data(code: str) -> int:
        return rows[code].get("opus_sentence_pairs_with_en") or 0

    # The audit's ``is_high_resource_anchor`` is about a language's own size and is true of
    # Cebuano and Lombard, so on its own it is not a test of whether translating *into* a
    # language yields useful training data. Existing parallel text against English is, and it
    # separates the cases that matter here: Central Kurdish has 66 thousand such pairs while
    # Persian has 125 million, which is why Glottolog's "closest relative" answer of Kurdish
    # for Gilaki must not decide the target on its own.
    eligible = [c for c in structural
                if c != config and rows[c].get("is_high_resource_anchor")
                and (c == "en" or parallel_data(c) >= MIN_PARALLEL_PAIRS)]

    # English first because every benchmark provides it, then the most closely related
    # eligible language, then by how much parallel text it has. Relatedness before volume
    # matters when the closest relative is itself too small to be a target: Piedmontese's
    # nearest is Lombard, which fails the floor, and ranking the rest by volume alone picks
    # Spanish over Italian. Shared Glottolog nodes put Italian back.
    def target_rank(code: str) -> tuple:
        return (0 if code == "en" else 1,
                -(0 if code == "en" else
                  pivots.shared_classification_nodes(config, code, rows)),
                -parallel_data(code))

    targets = sorted(eligible, key=target_rank)[:max_targets]

    # Related evidence, capped. Two sources feed it, in priority order: the non-English
    # targets first -- translating into Persian, the Persian article is the authority on
    # Persian wording, so a target is always its own best evidence -- then other languages
    # that are both structurally related and bring completion (material partners), ranked by
    # relatedness then coverage. English is added separately and always. The cap is on these
    # related languages, so the whole evidence set is English plus up to that many.
    extra = [c for c in structural
             if c != config and c != "en" and c not in targets and c in material
             and c not in BOT_GENERATED_WIKIS]
    extra.sort(key=lambda c: (-pivots.shared_classification_nodes(config, c, rows),
                              -(rows[c].get("finewiki_articles") or 0)))
    related, seen = [], set()
    for code in [t for t in targets if t != "en"] + extra:
        if code not in seen:
            seen.add(code)
            related.append(code)
    evidence = ["en"] + related[:max_related_evidence]

    return {
        "language": config,
        "evidence_languages": evidence,
        "target_languages": targets,
        "material_partners": material,
        "closest_high_resource_relative": relative,
    }


# ------------------------------------------------------------------------------- model client


class ModelError(RuntimeError):
    pass


class ModelClient:
    """A minimal client for the two request shapes this pipeline needs.

    No SDK: the publishing virtualenv deliberately carries nothing but ``huggingface-hub`` and
    ``pyarrow``, and a translation loop needs exactly one endpoint. ``anthropic`` speaks the
    Messages API; ``openai`` speaks the chat-completions shape that vLLM, SGLang and most
    gateways expose, which is what a self-hosted or proxied model will be behind.
    """

    def __init__(self, *, provider: str, model: str, base_url: str | None = None,
                 api_key_env: str | None = None, thinking: bool = True,
                 temperature: float = 0.1, effort: str = "high", attempts: int = 4,
                 timeout: int = 240):
        self.provider = provider
        self.model = model
        self.thinking = thinking
        self.temperature = temperature
        self.effort = effort
        self.attempts = attempts
        self.timeout = timeout
        import threading

        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0}
        # The generate stage shares one client across worker threads, so the usage counter is
        # updated under a lock. Nothing else in the client is mutable after construction.
        self._usage_lock = threading.Lock()
        # "astra" is Codex's gpt-6-astra and its siblings (gpt-6-sol, gpt-6.1-sol), reached
        # through the local duolane proxy. The proxy speaks the Anthropic Messages shape and
        # authenticates with its own Codex login, so the key is the placeholder the OpenAI
        # library requires rather than a credential -- there is nothing here to keep secret
        # and nothing to read from the environment.
        defaults = {"anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
                    "openai": (None, "OPENAI_API_KEY"),
                    "astra": (DUOLANE_PROXY, None),
                    "transcript": ("transcript://local", None)}
        default_url, default_env = defaults.get(provider, (None, None))
        self.wire = "openai" if provider == "openai" else "anthropic"
        self.base_url = (base_url or os.environ.get("GROUNDED_BASE_URL") or default_url)
        self.api_key_env = api_key_env or default_env or "GROUNDED_API_KEY"
        if provider not in defaults:
            raise SystemExit(f"unknown provider {provider!r}; expected one of "
                             + ", ".join(sorted(defaults)))
        if not self.base_url:
            raise SystemExit(
                f"provider {provider!r} needs a base URL: pass --base-url, or set "
                f"{'ASTRA_BASE_URL' if provider == 'astra' else 'GROUNDED_BASE_URL'} in the "
                "environment")

    @property
    def api_key(self) -> str:
        if self.provider == "astra":
            return "local"
        key = os.environ.get(self.api_key_env)
        if not key:
            raise SystemExit(
                f"no API key: set {self.api_key_env} in the environment. The key is read "
                "from the environment only and is never written to a config, a manifest or "
                "the released dataset.")
        return key

    def _request(self, path: str, payload: dict) -> dict:
        body = json.dumps(payload).encode()
        headers = {"content-type": "application/json",
                   "user-agent": "gilaki-grounded-alignment/1.0"}
        if self.wire == "anthropic":
            headers["x-api-key"] = self.api_key
            headers["anthropic-version"] = "2023-06-01"
        else:
            headers["authorization"] = "Bearer " + self.api_key
        base = self.base_url.rstrip("/")
        # The proxy's base URL already ends in /v1, where api.anthropic.com's does not.
        if base.endswith("/v1") and path.startswith("/v1/"):
            path = path[3:]
        request = urllib.request.Request(base + path,
                                         data=body, headers=headers)
        delay = 3.0
        for attempt in range(self.attempts):
            try:
                payload = self._read_with_deadline(request)
                return json.loads(payload)
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", "replace")[:400]
                # 429 and 5xx are worth retrying; a 400 means the request itself is wrong.
                if error.code in (429, 500, 502, 503, 504, 529) and attempt + 1 < self.attempts:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise ModelError(f"HTTP {error.code}: {detail}") from error
            except Exception as error:  # noqa: BLE001 - transient network failure
                if attempt + 1 < self.attempts:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise ModelError(f"{type(error).__name__}: {error}") from error
        raise ModelError("exhausted retries")

    def _read_with_deadline(self, request) -> bytes:
        """Perform one request, abandoning it if the server goes quiet mid-response.

        ``urlopen(timeout=...)`` bounds each individual socket operation, not the exchange,
        and it does not help at all once the response body is being read: a server that keeps
        the connection open and simply stops sending leaves ``response.read()`` blocked
        forever. That happened twice here -- all ten workers of a run parked on established
        but silent connections to the proxy, once for two hours and once for seven, while the
        proxy itself was healthy and answering new requests.

        So the read runs on a daemon thread and the caller waits with a deadline. If the
        deadline passes, the socket is shut down to unblock the thread, and the attempt is
        raised as a timeout so the surrounding retry loop can try again on a new connection.
        A daemon thread also means a truly wedged read cannot keep the process alive.
        """
        import threading

        done = threading.Event()
        box: dict[str, object] = {}

        def read():
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    box["response"] = response
                    box["payload"] = response.read()
            except BaseException as error:  # noqa: BLE001 - reported to the caller below
                box["error"] = error
            finally:
                done.set()

        worker = threading.Thread(target=read, daemon=True)
        worker.start()
        if not done.wait(self.timeout):
            response = box.get("response")
            if response is not None:
                # Closing the underlying socket is what actually interrupts a blocked read.
                try:
                    response.close()
                except Exception:  # noqa: BLE001 - already failing; nothing to add
                    pass
            raise TimeoutError(f"no response within {self.timeout}s")
        if "error" in box:
            raise box["error"]
        return box["payload"]

    def _transcript(self, *, system: str, user: str, prefill: str) -> str:
        """Answer a request from a reply written to disk, or record it as unanswered.

        This is the offline backend. Every request is written out as a prompt file; if a file
        with the same digest exists under ``responses/``, its contents are the completion.
        It exists so the strategies can be compared, and the whole run audited, by any model
        that is reachable to whoever is driving the pipeline -- including one in a chat
        window -- rather than only by an HTTP endpoint this machine happens to have a key for.
        """
        import hashlib

        digest = hashlib.sha256(
            json.dumps([self.model, system, user, prefill]).encode()).hexdigest()[:16]
        requests = CACHE / "requests"
        replies = CACHE / "responses"
        requests.mkdir(parents=True, exist_ok=True)
        replies.mkdir(parents=True, exist_ok=True)
        answer = replies / f"{digest}.txt"
        if answer.exists():
            self._add_usage(0, 0)
            return answer.read_text(encoding="utf-8")
        (requests / f"{digest}.json").write_text(json.dumps(
            {"digest": digest, "model": self.model, "system": system, "user": user,
             "prefill": prefill}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        raise ModelError(f"unanswered transcript request {digest}: write the completion to "
                         f"{answer.relative_to(ROOT)}")

    def complete(self, *, system: str, user: str, prefill: str = "",
                 max_tokens: int = 8192) -> str:
        """One completion. ``prefill`` seeds the assistant turn.

        The prefill is how document-level consistency survives chunking: the model continues
        its own earlier output instead of starting fresh on each chunk and renaming the
        subject halfway through the article.
        """
        if self.provider == "transcript":
            return prefill + self._transcript(system=system, user=user, prefill=prefill)
        if self.wire == "anthropic":
            messages = [{"role": "user", "content": user}]
            if prefill:
                messages.append({"role": "assistant", "content": prefill})
            payload = {"model": self.model, "max_tokens": max_tokens, "system": system,
                       "messages": messages}
            if self.thinking:
                # Adaptive thinking rather than a token budget: Opus 5 rejects budget_tokens.
                payload["thinking"] = {"type": "adaptive"}
                if self.effort:
                    # Codex reasoning effort. The brief asked for high at a minimum, and
                    # grounding is exactly the kind of work that needs it: the model has to
                    # hold several articles side by side and decide which wording each one
                    # supports without letting their content in.
                    payload["output_config"] = {"effort": self.effort}
            else:
                payload["temperature"] = self.temperature
            data = self._request("/v1/messages", payload)
            usage = data.get("usage") or {}
            self._add_usage(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
            parts = [block.get("text", "") for block in data.get("content", [])
                     if block.get("type") == "text"]
            return prefill + "".join(parts)

        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        payload = {"model": self.model, "max_tokens": max_tokens,
                   "temperature": self.temperature, "messages": messages}
        if prefill:
            messages.append({"role": "assistant", "content": prefill})
            # vLLM and SGLang continue the final assistant turn rather than answering it.
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        data = self._request("/v1/chat/completions", payload)
        usage = data.get("usage") or {}
        self._add_usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))
        text = (data["choices"][0]["message"].get("content") or "")
        return prefill + text

    def _add_usage(self, input_tokens: int, output_tokens: int) -> None:
        with self._usage_lock:
            self.usage["requests"] += 1
            self.usage["input_tokens"] += input_tokens
            self.usage["output_tokens"] += output_tokens


# ------------------------------------------------------------------------------ prompt bodies


def render(template: str, values: dict) -> str:
    """Fill ``{placeholders}`` without choking on the braces inside example JSON."""
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", str(value))
    return out


def language_brief(config: str, languages: dict) -> str:
    """The per-language section of the prompt: what this language is and how it is written."""
    info = languages[config]
    lines = [f"- Language: {info['name']} ({config})"]
    if info.get("autonym"):
        lines.append(f"- Autonym: {info['autonym']}")
    if info.get("script"):
        direction = info.get("direction") or ""
        lines.append(f"- Script: {info['script']}{', ' + direction if direction else ''}")
    if info.get("family"):
        lines.append(f"- Family: {info['family']}")
    for field, label in (("orthography", "Orthography"), ("varieties", "Varieties"),
                         ("style", "Register and style"), ("pitfalls", "Known pitfalls")):
        value = info.get(field)
        if not value:
            continue
        if isinstance(value, list):
            for item in value:
                lines.append(f"- {label}: {item}")
        else:
            lines.append(f"- {label}: {value}")
    return "\n".join(lines)


def evidence_block(documents: list[dict]) -> str:
    """Every available parallel page, each labelled with its language and title."""
    if not documents:
        return "(no parallel article available for this page)"
    parts = []
    for document in documents:
        parts.append(
            f"<EVIDENCE lang=\"{document['language']}\" title=\"{document['title']}\">\n"
            f"{document['body']}\n</EVIDENCE>")
    return "\n\n".join(parts)


def numbered(sentences: list[str]) -> str:
    return "\n".join(f"{index + 1}\t{sentence}" for index, sentence in enumerate(sentences))


def parse_numbered(text: str, expected: int) -> list[str] | None:
    """Read back a numbered list, requiring exactly the lines that were asked for.

    A translation that silently merges two sentences destroys the alignment that makes this
    dataset useful, so a wrong count is a failure rather than something to patch up.
    """
    body = text
    for tag in ("<TRANSLATION>", "</TRANSLATION>"):
        body = body.replace(tag, "\n")
    if "ERROR: formatting rule violated" in body:
        return None
    found: dict[int, str] = {}
    for line in body.splitlines():
        match = re.match(r"\s*(\d+)[\t.)]\s*(.*)$", line)
        if not match:
            continue
        index = int(match.group(1))
        if not 1 <= index <= expected:
            # A line numbered past the end means a source sentence was split in two. Keeping
            # the first ``expected`` lines would look like a clean parse and silently drop
            # half of that sentence, so the whole document fails instead.
            return None
        found[index] = match.group(2).strip()
    if len(found) != expected or any(not found[i] for i in range(1, expected + 1)):
        return None
    return [found[i] for i in range(1, expected + 1)]


# --------------------------------------------------------------------------------- strategies


def run_strategy(client: ModelClient, strategy: dict, *, page: dict, target: str,
                 languages: dict, protected: list[str]) -> dict:
    """Run one strategy's stages over one page, into one target language.

    Each stage names the prompt it uses and what it consumes, so a strategy is a data file
    rather than a branch in this function. The grounded strategy is a single stage; the
    machinery for several (a ``draft`` carried from one stage to the next, an optional stage
    that only runs when the target-language article exists) is kept so a multi-stage variant
    can be added as a config without editing this module.
    """
    sentences = page["sentences"]
    values = {
        "source_language_brief": language_brief(page["language"], languages),
        "target_language_brief": language_brief(target, languages),
        "source_language": languages[page["language"]]["name"],
        "source_code": page["language"],
        "target_language": languages[target]["name"],
        "target_code": target,
        "title": page["title"],
        "sentence_count": len(sentences),
        "numbered_source": numbered(sentences),
        "evidence": evidence_block([d for d in page["evidence"] if d["language"] != target]),
        "target_evidence": evidence_block(
            [d for d in page["evidence"] if d["language"] == target]),
        "protected_spans": ("\n".join(f"- {span}" for span in protected)
                            if protected else "(none)"),
    }
    stages: list[dict] = []
    draft: list[str] | None = None
    notes = ""
    for stage in strategy["stages"]:
        if stage.get("requires_target_evidence") and not any(
                d["language"] == target for d in page["evidence"]):
            # A refine stage with nothing to refine against would just re-emit the draft and
            # be recorded as if grounding had happened.
            stages.append({"stage": stage["name"], "skipped": "no evidence in target language"})
            continue
        stage_values = dict(values)
        stage_values["draft"] = numbered(draft) if draft else "(none)"
        stage_values["notes"] = notes or "(none)"
        system = render(stage["system"], stage_values)
        user = render(stage["user"], stage_values)
        budget = int(stage.get("max_tokens_per_sentence", 120)) * max(len(sentences), 1) + 1024
        started = time.time()
        try:
            raw = client.complete(system=system, user=user,
                                  prefill=stage.get("prefill", ""), max_tokens=budget)
        except ModelError as error:
            stages.append({"stage": stage["name"], "error": str(error)})
            return {"ok": False, "stages": stages, "translations": None}
        record = {"stage": stage["name"], "seconds": round(time.time() - started, 1),
                  "chars": len(raw)}
        if stage.get("output") == "notes":
            notes = raw.strip()
            record["notes_chars"] = len(notes)
            stages.append(record)
            continue
        parsed = parse_numbered(raw, len(sentences))
        if parsed is None:
            record["error"] = f"expected {len(sentences)} numbered lines"
            record["raw_head"] = raw[:400]
            stages.append(record)
            return {"ok": False, "stages": stages, "translations": draft}
        draft = parsed
        stages.append(record)
    return {"ok": draft is not None, "stages": stages, "translations": draft}


# ----------------------------------------------------------------------------------- checking


def check_document(page: dict, translations: list[str], target: str, *,
                   protected: list[str], languages: dict) -> dict:
    """Measurable properties of one translated document.

    None of these need a reference translation, which is the point: they can be run over
    every strategy on the same pages and compared directly. They check the rules the prompts
    claim to follow rather than whether the prose reads well.
    """
    native = set(languages[page["language"]].get("script_names") or [])
    expected = set(languages[target].get("script_names") or ["LATIN"])
    sentences = page["sentences"]
    lengths = [len(t) / max(len(s), 1) for s, t in zip(sentences, translations)]
    off_script = 0
    for text in translations:
        counts = scripts_in(text)
        if counts and not any(script in expected for script in counts):
            off_script += 1
    document = " ".join(translations)
    kept = sum(1 for span in protected if span in document)
    untranslated = sum(1 for source, text in zip(sentences, translations)
                       if source.strip() == text.strip())
    native_leak = sum(1 for text in translations
                      if native and native - expected
                      and any(script in (native - expected) for script in scripts_in(text)))
    return {
        "sentences": len(sentences),
        "mean_length_ratio": round(sum(lengths) / max(len(lengths), 1), 3),
        "empty_translations": sum(1 for t in translations if not t.strip()),
        "off_script_sentences": off_script,
        "source_script_leaks": native_leak,
        "identical_to_source": untranslated,
        "protected_spans": len(protected),
        "protected_spans_kept": kept,
    }


# -------------------------------------------------------------------------------- output shape


def smoldoc_record(*, page: dict, target: str, translations: list[str], strategy: str,
                   model: str, checks: dict, protected: list[str]) -> dict:
    """One document in SMOLDOC shape, with the provenance this project keeps everywhere.

    ``srcs``/``trgs``/``sep`` are SMOL's own fields and carry the same meaning, so a reader
    written for ``google/smol`` works unchanged; everything after ``is_src_orig`` is ours.
    """
    return {
        "id": f"{page['language']}-{target}-{strategy}-{page['wikidata_id']}",
        "sl": page["language"],
        "tl": target,
        "srcs": page["sentences"],
        "trgs": translations,
        "sep": page["separators"],
        "factuality": "unrated",
        "is_src_orig": True,
        "strategy": strategy,
        "model": model,
        "wikidata_id": page["wikidata_id"],
        "source_title": page["title"],
        "source_url": page["url"],
        "evidence_languages": [d["language"] for d in page["evidence"]],
        "protected_spans": protected,
        "checks": json.dumps(checks, ensure_ascii=False, sort_keys=True),
    }


ARROW_FIELDS = [
    ("id", "string"), ("sl", "string"), ("tl", "string"),
    ("srcs", "list_string"), ("trgs", "list_string"), ("sep", "list_string"),
    ("factuality", "string"), ("is_src_orig", "bool"),
    ("strategy", "string"), ("model", "string"), ("wikidata_id", "string"),
    ("source_title", "string"), ("source_url", "string"),
    ("evidence_languages", "list_string"), ("protected_spans", "list_string"),
    ("checks", "string"),
]


def arrow_schema():
    import pyarrow as pa

    kinds = {"string": pa.string(), "bool": pa.bool_(), "list_string": pa.list_(pa.string())}
    return pa.schema([(name, kinds[kind]) for name, kind in ARROW_FIELDS])


def write_shard(records: list[dict], path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(
        [{name: record.get(name) for name, _ in ARROW_FIELDS} for record in records],
        schema=arrow_schema())
    pq.write_table(table, path, compression="zstd")
    return path


def push_shard(path: Path, dataset: str, remote: str, message: str) -> str:
    """Upload one batch. Each batch is its own commit so a long run leaves usable partials."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from hf_publishing_auth import publishing_token

    if SECRET_PATTERN.search(path.read_bytes()):
        raise SystemExit(f"refusing to upload {path}: looks like it contains a token")
    api = HfApi(token=publishing_token())
    api.create_repo(dataset, repo_type="dataset", exist_ok=True, private=False)
    commit = api.create_commit(
        repo_id=dataset, repo_type="dataset", commit_message=message,
        operations=[CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(path))])
    return getattr(commit, "oid", "") or ""


# ------------------------------------------------------------------------------------- stages


def stage_index(args) -> int:
    """Pre-build the Wikidata-id row-group index for every wiki the run will read.

    Nothing here is required for correctness -- ``read_finewiki`` builds an index on first
    use. It is here because the first use is otherwise interleaved with generation, and a
    two-minute pause per English parquet file in the middle of a run is hard to tell apart
    from a hang. Running it up front, several files at a time, also overlaps what is almost
    entirely network wait.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    token = finewiki_token()
    needed: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for config in args.languages:
        plan = plan_languages(config, max_targets=args.max_targets,
                              max_related_evidence=args.max_related_evidence)
        for other in plan["evidence_languages"]:
            try:
                paths = finewiki_paths(other)
            except Exception as error:  # noqa: BLE001 - a missing wiki is not fatal here
                print(f"[warn] {other}: no FineWiki subset ({type(error).__name__})")
                continue
            for path in paths:
                key = (other, path)
                if key in seen:
                    continue
                seen.add(key)
                if not (QID_INDEX / f"{other}__{Path(path).stem}.npz").exists():
                    needed.append(key)
    print(f"{len(needed)} of {len(seen)} parquet files still need an index", flush=True)
    if not needed:
        return 0
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(qid_index, config, path, token): (config, path)
                   for config, path in needed}
        for future in as_completed(futures):
            config, path = futures[future]
            done += 1
            try:
                size = len(future.result())
            except Exception as error:  # noqa: BLE001
                print(f"[fail] {done}/{len(needed)} {config} {path}: "
                      f"{type(error).__name__}: {error}", flush=True)
                continue
            print(f"[ok]   {done}/{len(needed)} {config} {path}: {size} ids", flush=True)
    return 0


def stage_pages(args) -> int:
    """Choose the pages and fetch every parallel article they have."""
    languages = {p.stem: load_json(p) for p in (CONFIG / "languages").glob("*.json")}
    out = CACHE / "pages"
    out.mkdir(parents=True, exist_ok=True)
    for config in args.languages:
        destination = out / f"{config}.json"
        if destination.exists() and not args.refresh:
            print(f"[skip] {config}: already selected", flush=True)
            continue
        plan = plan_languages(config, max_targets=args.max_targets,
                              max_related_evidence=args.max_related_evidence)
        # Require a counterpart in every target language: a page with no parallel article
        # cannot test grounding, and would quietly turn grounding back into a blind run.
        # ``--pages 0`` means every eligible page -- the whole language.
        count = args.pages if args.pages > 0 else 10 ** 9
        pages = choose_pages(config, count, min_chars=args.min_chars,
                             max_chars=args.max_chars, min_sentences=args.min_sentences,
                             require=plan["target_languages"])
        if not pages:
            print(f"[warn] {config}: no page met the length and sentence thresholds")
            continue
        ids = {page["wikidata_id"] for page in pages}
        evidence: dict[str, dict[str, dict]] = {}
        for other in plan["evidence_languages"]:
            try:
                rows = read_finewiki(other, ["wikidata_id", "title", "text", "url"],
                                     wikidata_ids=ids)
            except Exception as error:  # noqa: BLE001 - a missing wiki is not fatal
                print(f"  [warn] {config}: evidence {other} unavailable ({type(error).__name__})")
                continue
            for row in rows:
                body = strip_title_heading(row["text"])
                if len(body) < args.min_evidence_chars:
                    continue
                evidence.setdefault(row["wikidata_id"], {})[other] = {
                    "language": other, "title": row["title"], "url": row["url"],
                    "body": body[:args.max_evidence_chars],
                }
        prepared = []
        for page in pages:
            sentences, separators = segment(page["body"])
            documents = list(evidence.get(page["wikidata_id"], {}).values())
            prepared.append({
                "language": config,
                "wikidata_id": page["wikidata_id"],
                "page_id": page["page_id"],
                "title": page["title"],
                "url": page["url"],
                "body": page["body"],
                "sentences": sentences,
                "separators": separators,
                "evidence": documents,
            })
        with_evidence = sum(1 for p in prepared if p["evidence"])
        destination.write_text(json.dumps({
            "language": config,
            "plan": plan,
            "selected_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "pages": prepared,
        }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"[ok]   {config}: {len(prepared)} pages, {with_evidence} with evidence, "
              f"targets={plan['target_languages']}, evidence={plan['evidence_languages']}",
              flush=True)
    return 0


def _generate_one(client, strategies, languages, args, *, config, page, target):
    """Translate one page into one target language with every strategy. Thread-safe.

    Returns the per-strategy result entries and the records to publish. Nothing here mutates
    shared state except the client's usage counter, which the client guards with a lock, so
    this runs on a worker thread without a lock of its own.
    """
    native = set(languages[config].get("script_names") or [])
    expected = set(languages.get(target, {}).get("script_names") or ["LATIN"])
    protected = protected_spans(page["body"], [d["body"] for d in page["evidence"]],
                                native, expected)
    entries, records = [], []
    for name in args.strategies:
        outcome = run_strategy(client, strategies[name], page=page, target=target,
                               languages=languages, protected=protected)
        entry = {"language": config, "target": target, "strategy": name,
                 "wikidata_id": page["wikidata_id"], "title": page["title"],
                 "ok": outcome["ok"], "stages": outcome["stages"]}
        if outcome["ok"]:
            checks = check_document(page, outcome["translations"], target,
                                    protected=protected, languages=languages)
            entry["checks"] = checks
            records.append(smoldoc_record(
                page=page, target=target, translations=outcome["translations"],
                strategy=name, model=args.model, checks=checks, protected=protected))
        entries.append(entry)
    return entries, records


def stage_generate(args) -> int:
    """Translate every page on a thread pool, pushing each batch as it fills."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    languages = {p.stem: load_json(p) for p in (CONFIG / "languages").glob("*.json")}
    strategies = {name: strategy_config(name) for name in args.strategies}
    client = ModelClient(provider=args.provider, model=args.model, base_url=args.base_url,
                         api_key_env=args.api_key_env, thinking=not args.no_thinking,
                         temperature=args.temperature, effort=args.effort)
    run_id = args.run or time.strftime("run_%Y%m%dT%H%M%SZ", time.gmtime())
    output = DIST / run_id
    output.mkdir(parents=True, exist_ok=True)

    # Resumability. ``done.jsonl`` holds the key of every document already finished and
    # pushed, appended as each one lands, so a run killed by a network drop or a kill signal
    # loses nothing: re-running with the same --run skips what is done and retries the rest.
    # A task key is the document it produces, (language, wikidata id, target).
    done_log = output / "done.jsonl"
    failed_log = output / "failed.jsonl"
    already = set()
    if done_log.exists():
        for line in done_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                already.add(json.loads(line)["key"])

    # One unit of work per (page, target). The grounded calls are independent HTTP requests
    # to the model, so a thread pool overlaps the time each spends waiting on the network --
    # the whole run is network-bound, not CPU-bound.
    tasks, skipped = [], 0
    for config in args.languages:
        source = CACHE / "pages" / f"{config}.json"
        if not source.exists():
            print(f"[warn] {config}: run the pages stage first")
            continue
        payload = load_json(source)
        for page in payload["pages"]:
            for target in payload["plan"]["target_languages"]:
                key = f"{config}-{page['wikidata_id']}-{target}"
                if key in already:
                    skipped += 1
                    continue
                tasks.append((key, config, page, target))
    if already:
        print(f"resuming: {len(already)} documents already done, {skipped} skipped, "
              f"{len(tasks)} to do", flush=True)

    # Continue shard numbering after whatever is already on disk, so a resumed run never
    # overwrites a shard it pushed before.
    existing = sorted((output / "data").glob("shard_*.parquet")) if (output / "data").exists() \
        else []
    batch: list[dict] = []
    results: list[dict] = []
    shard = max((int(p.stem.split("_")[1]) for p in existing), default=0)
    pushed = []

    def flush(force=False):
        nonlocal batch, shard
        if batch and (force or len(batch) >= args.batch_size):
            shard += 1
            path = write_shard(batch, output / f"data/shard_{shard:04d}.parquet")
            if not args.no_push:
                # One folder per source language rather than per run. A run can cover several
                # languages and a language can be extended by several runs, so the language is
                # the thing a reader wants to select on -- and it lets the Viewer expose each
                # language as its own configuration.
                sources = {record["sl"] for record in batch}
                folder = sources.pop() if len(sources) == 1 else run_id
                remote = f"data/{folder}/{run_id}_shard_{shard:04d}.parquet"
                commit = push_shard(path, args.dataset, remote,
                                    f"{folder}: batch {shard} ({len(batch)} docs)")
                pushed.append({"shard": shard, "records": len(batch), "remote": remote,
                               "commit": commit})
                print(f"  [push] shard {shard}: {len(batch)} documents "
                      f"-> {args.dataset}:{remote} {commit[:8] if commit else ''}", flush=True)
            batch = []

    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool, \
            done_log.open("a", encoding="utf-8") as done_handle:
        futures = {pool.submit(_generate_one, client, strategies, languages, args,
                               config=c, page=p, target=t): (key, c, t, p["title"])
                   for key, c, p, t in tasks}
        done = 0
        for future in as_completed(futures):
            key, config, target, title = futures[future]
            done += 1
            try:
                entries, records = future.result()
            except Exception as error:  # noqa: BLE001 - one bad page must not sink the run
                failures.append({"key": key, "reason": f"{type(error).__name__}: {error}"})
                print(f"  [{done}/{len(tasks)}] {config}->{target} {title[:30]:30s} ERROR",
                      flush=True)
                continue
            results.extend(entries)
            ok = all(e["ok"] for e in entries)
            if ok:
                # Keep a shard to a single source language, so it can go in that language's
                # folder. Workers finish out of order, so when a record for a new language
                # arrives the batch in hand is flushed first rather than mixed into it.
                if batch and any(r["sl"] != records[0]["sl"] for r in batch):
                    flush(force=True)
                batch.extend(records)
                # Record completion only once the record is in the batch to be flushed. A
                # crash between here and the push re-does this one document, never skips it.
                done_handle.write(json.dumps({"key": key}) + "\n")
                done_handle.flush()
            else:
                reason = next((s.get("error") for e in entries for s in e["stages"]
                               if s.get("error")), "incomplete")
                failures.append({"key": key, "reason": reason})
            print(f"  [{done}/{len(tasks)}] {config}->{target} {title[:30]:30s} "
                  f"{'ok' if ok else 'FAILED'}", flush=True)
            # Pushing a shard is a single Hub commit, done here on the main thread so commits
            # never overlap; only the model calls run in parallel.
            flush()
    flush(force=True)
    # The incomplete set, rewritten each run so it always reflects what is still outstanding.
    failed_log.write_text("".join(json.dumps(f) + "\n" for f in failures), encoding="utf-8")
    if failures:
        print(f"\n{len(failures)} documents did not complete; keys in {failed_log.name}. "
              f"Re-run the same command to retry only those.", flush=True)
    manifest = {
        "run_id": run_id,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provider": args.provider,
        "model": args.model,
        "thinking": not args.no_thinking,
        "effort": args.effort,
        "workers": args.workers,
        "strategies": args.strategies,
        "languages": args.languages,
        "documents_this_run": sum(1 for r in results if r["ok"]),
        "documents_total": len(already) + sum(1 for r in results if r["ok"]),
        "resumed_from": len(already),
        "failures": len(failures),
        "usage": client.usage,
        "shards": pushed,
        "results": results,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\nrun: {output}")
    print(f"documents this run: {manifest['documents_this_run']}  "
          f"total done: {manifest['documents_total']}  failures: {manifest['failures']}  "
          f"usage: {client.usage}")
    return 0


def stage_score(args) -> int:
    """Report the measurable properties of the run, per strategy.

    Only the grounded strategy remains, so there is no longer a baseline to measure a
    rewrite rate against -- the scores are the self-contained checks: how often the output
    went off-script, leaked the source script, came back identical to its source, or dropped
    a protected span. None of these need a reference translation.
    """
    run = DIST / args.run if args.run else sorted(DIST.glob("run_*"))[-1]
    manifest = load_json(run / "manifest.json")
    by_strategy: dict[str, list[dict]] = {}
    for entry in manifest["results"]:
        if entry["ok"] and entry.get("checks"):
            by_strategy.setdefault(entry["strategy"], []).append(entry["checks"])
    rows = []
    for name, checks in sorted(by_strategy.items()):
        count = len(checks)
        def mean(key, source=checks):
            values = [c[key] for c in source if isinstance(c.get(key), (int, float))]
            return round(sum(values) / len(values), 3) if values else None
        protected_total = sum(c["protected_spans"] for c in checks)
        protected_kept = sum(c["protected_spans_kept"] for c in checks)
        rows.append({
            "strategy": name,
            "documents": count,
            "attempted": sum(1 for e in manifest["results"] if e["strategy"] == name),
            "mean_length_ratio": mean("mean_length_ratio"),
            "off_script_sentences": sum(c["off_script_sentences"] for c in checks),
            "source_script_leaks": sum(c["source_script_leaks"] for c in checks),
            "identical_to_source": sum(c["identical_to_source"] for c in checks),
            "protected_spans_kept": (f"{protected_kept}/{protected_total}"
                                     if protected_total else "n/a"),
        })
    report = {"run_id": manifest["run_id"], "model": manifest["model"], "strategies": rows}
    (run / "scores.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    header = (f"{'strategy':12s} {'docs':>5s} {'try':>4s} {'len':>6s} {'off':>4s} "
              f"{'leak':>5s} {'same':>5s} {'protected':>10s}")
    print(header)
    print("-" * len(header))
    for row in rows:
        print(f"{row['strategy']:12s} {row['documents']:5d} {row['attempted']:4d} "
              f"{str(row['mean_length_ratio']):>6s} {row['off_script_sentences']:4d} "
              f"{row['source_script_leaks']:5d} {row['identical_to_source']:5d} "
              f"{row['protected_spans_kept']:>10s}")
    print(f"\nwritten: {run / 'scores.json'}")
    return 0


# The experiment code the pipeline dataset also carries, beyond the generator itself. These
# were pushed by hand, one commit per change, until the practice lapsed on 2026-11-17 and the
# repository drifted ten days behind: the published hcc_arms.sh held blocks 1-12 against 1-30
# locally, data_value_experiment.py 24 arms against 37, and build_baseline_corpus.py was still
# the version that stopped searching OPUS at the first spelling that returned anything -- which
# finds nine als-en pairs (als is Tosk Albanian in ISO 639-3) and never sees the 12,271 under
# gsw, so anyone reproducing the baseline silently lost about 17,000 Alemannic records.
#
# Listing them here rather than globbing scripts/ is deliberate. A glob would publish
# hf_publishing_auth.py and every local helper the moment someone added one; this is the set
# the repository is meant to ship, and tests/test_eval_corpus.py asserts that what the live
# repository actually holds matches it, so a file added there by hand fails the suite instead
# of quietly becoming unmaintained.
PIPELINE_SCRIPTS = [
    "scripts/data_value_experiment.py",   # builds every arm and trains and scores each run
    "scripts/hcc_arms.sh",                # the arm/block dispatcher the experiments run from
    "scripts/hcc_run_experiment.sh",      # one-shot driver for a single run
    "scripts/hcc_watch.sh",               # progress view over the run tree
    "scripts/best_recipe.py",             # ranks recipes from the scored runs; hcc_arms calls it
    "scripts/gemma_speed_probe.py",       # measures what makes a Gemma LoRA step fast
    "scripts/build_baseline_corpus.py",   # downloads the OPUS and Tatoeba comparison baseline
    "scripts/export_results.py",          # writes results/ from the run tree
]


def stage_publish(args) -> int:
    """Publish this script, its configs and the experiment code as the pipeline dataset."""
    from huggingface_hub import CommitOperationAdd, HfApi
    from hf_publishing_auth import publishing_token

    files = {"grounded_alignment.py": Path(__file__)}
    for path in sorted(CONFIG.rglob("*.json")):
        files[str(path.relative_to(ROOT))] = path
    for name in PIPELINE_SCRIPTS:
        path = ROOT / name
        if not path.exists():
            raise SystemExit(f"{name} is listed in PIPELINE_SCRIPTS but is not on disk")
        files[name] = path
    # The measured results, if scripts/export_results.py has been run. Published alongside
    # the code rather than in a dataset of their own: these are the numbers the code produced,
    # and separating them is how a repository ends up with results nobody can tie to a
    # version of the script. Absent is not an error -- the code is publishable without them.
    results = ROOT / "dist" / "results_export"
    if results.is_dir():
        for path in sorted(results.rglob("*")):
            if path.is_file():
                files["results/" + str(path.relative_to(results))] = path
    else:
        print(f"note: {results} does not exist; publishing the code without results. "
              "Run scripts/export_results.py first to include them.")
    for path in files.values():
        if SECRET_PATTERN.search(path.read_bytes()):
            raise SystemExit(f"refusing to upload {path}: looks like it contains a token")
    card = PIPELINE_CARD.format(
        strategies="\n".join(
            f"- `{name}` — {strategy_config(name).get('description', '')}"
            for name in available_strategies()),
        languages=", ".join(sorted(p.stem for p in (CONFIG / "languages").glob("*.json"))),
    )
    api = HfApi(token=publishing_token())
    api.create_repo(args.pipeline_dataset, repo_type="dataset", exist_ok=True, private=False)
    operations = [CommitOperationAdd(path_in_repo=remote, path_or_fileobj=str(path))
                  for remote, path in files.items()]
    operations.append(CommitOperationAdd(path_in_repo="README.md",
                                         path_or_fileobj=card.encode()))
    commit = api.create_commit(repo_id=args.pipeline_dataset, repo_type="dataset",
                               commit_message=("Pipeline script, configuration and "
                                               "experiment code"),
                               operations=operations)
    print(f"published {len(files)} files to {args.pipeline_dataset} "
          f"{getattr(commit, 'oid', '')[:8]}")

    # The data dataset is written one shard at a time by the generate stage, which has no
    # good moment to write a card. Do it here, so the two repositories are published
    # together and the Viewer has a configuration to read the shards under.
    # Scores come from the whole dataset when that card exists, because the dataset spans
    # several languages built by several runs and one run's manifest only knows its own.
    table, configs = "(no scored run yet)", ""
    scores = DIST / "scores.json"
    if not scores.exists():
        scores = DIST / (args.run or "") / "scores.json" if args.run else None
    if scores is not None and scores.exists():
        report = load_json(scores)
        table, configs = score_tables(report)
    data_card = DATA_CARD.replace("{pipeline}", args.pipeline_dataset)
    data_card = data_card.replace("{scores}", table)
    data_card = data_card.replace("{configs}", configs)
    api.create_repo(args.dataset, repo_type="dataset", exist_ok=True, private=False)
    data_commit = api.create_commit(
        repo_id=args.dataset, repo_type="dataset", commit_message="Dataset card",
        operations=[CommitOperationAdd(path_in_repo="README.md",
                                       path_or_fileobj=data_card.encode())])
    print(f"published the card to {args.dataset} {getattr(data_commit, 'oid', '')[:8]}")
    return 0


def score_tables(report: dict) -> tuple[str, str]:
    """Render the card's measurement table, and a Viewer configuration per language.

    Takes either report shape: the per-language card built over the whole dataset, or a
    single run's per-strategy card. Rates are given alongside the raw counts because the
    counts alone are unreadable -- 36,237 identical sentences means one thing in 587,000 and
    another in 23,000.
    """
    rows = report.get("languages")
    if not rows:
        ranked = report.get("strategies", [])
        lines = ["| strategy | documents | failed | off-script | source-script leaks | "
                 "identical to source | protected kept |", "|---|---|---|---|---|---|---|"]
        for row in ranked:
            lines.append(f"| `{row['strategy']}` | {row['documents']} | "
                         f"{row['attempted'] - row['documents']} | "
                         f"{row['off_script_sentences']} | {row['source_script_leaks']} | "
                         f"{row['identical_to_source']} | {row['protected_spans_kept']} |")
        return "\n".join(lines), ""

    def share(part: int, whole: int) -> str:
        if not whole:
            return f"{part:,}"
        rate = part / whole
        # A rate that rounds to 0.0% reads as "none", which is wrong for a non-zero count.
        return f"{part:,} ({'<0.1%' if 0 < rate < 0.001 else format(rate, '.1%')})"

    def kept(value: str) -> str:
        # "1003/1013" gets separators; the "n/a" of a language with no protected spans has a
        # slash too and must pass through untouched.
        part, _, whole = value.partition("/")
        if not (part.isdigit() and whole.isdigit()):
            return value
        return f"{int(part):,}/{int(whole):,}"

    lines = ["| source | targets | documents | sentences | length ratio | off-script | "
             "source-script leaks | identical to source | protected spans kept |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in rows:
        sentences = row["sentences"]
        lines.append(
            f"| `{row['source_language']}` | {', '.join(f'`{t}`' for t in row['targets'])} | "
            f"{row['documents']:,} | {sentences:,} | {row['mean_length_ratio']} | "
            f"{share(row['off_script_sentences'], sentences)} | "
            f"{row['source_script_leaks']} | "
            f"{share(row['identical_to_source'], sentences)} | "
            f"{kept(row['protected_spans_kept'])} |")
    total = report.get("total", {})
    if total:
        sentences = total["sentences"]
        lines.append(f"| **all** | | **{total['documents']:,}** | **{sentences:,}** | | "
                     f"{share(total['off_script_sentences'], sentences)} | "
                     f"{total['source_script_leaks']} | "
                     f"{share(total['identical_to_source'], sentences)} | |")

    # One Viewer configuration per source language, so a reader can select a language without
    # downloading the rest. ``default`` stays first and keeps covering everything.
    configs = []
    for row in rows:
        code = row["source_language"]
        configs.append(f"- config_name: {code}\n  data_files:\n  - split: train\n"
                       f"    path: data/{code}/*.parquet")
    return "\n".join(lines), "\n".join(configs)


DATA_CARD = """---
license: cc-by-sa-4.0
language:
- en
tags:
- machine-translation
- low-resource
- parallel-corpus
- wikipedia
configs:
- config_name: default
  data_files:
  - split: train
    path: data/**/*.parquet
{configs}
---

# Grounded alignment: parallel documents from low-resource Wikipedias

Each row is one Wikipedia article in a low-resource language, translated sentence by sentence
into a high-resource language, with the translation *grounded* on the genuine parallel
articles reached through the page's Wikidata item.

Built by [`{pipeline}`](https://huggingface.co/datasets/{pipeline}) from
[`HuggingFaceFW/finewiki`](https://huggingface.co/datasets/HuggingFaceFW/finewiki), so every
language side is the same extraction of the same dump.

## What grounding means here

The low-resource page is the source and the only text translated. The parallel articles are
evidence about **wording** -- how a name is conventionally spelled in the target language,
which term of art it uses -- and never a source of content. Where the richer article knows
something the source does not, that knowledge stays out: importing it would read as a better
translation and make a worse dataset, because the target side would assert things its source
never said.

Spans written in a script foreign to both languages, and confirmed by a parallel article, are
reproduced character for character rather than translated or transliterated.

## Schema

Google SMOL's `smoldoc` fields, with the same meanings, so a reader written for
[`google/smol`](https://huggingface.co/datasets/google/smol) works unchanged:

| field | meaning |
|---|---|
| `id` | `<source>-<target>-<strategy>-<wikidata id>` |
| `sl`, `tl` | source and target language codes; `sl` is always the low-resource side |
| `srcs`, `trgs` | aligned sentence lists, one translation per source sentence |
| `sep` | what followed each sentence, so the document reassembles exactly |
| `factuality` | `unrated`; no human rating has been applied |
| `is_src_orig` | always true -- the source side is the original Wikipedia text |

and this pipeline's own provenance:

| field | meaning |
|---|---|
| `strategy` | which prompt strategy produced it |
| `model` | the model that produced it |
| `wikidata_id`, `source_title`, `source_url` | the page it came from |
| `evidence_languages` | which parallel articles were in the prompt |
| `protected_spans` | foreign-script spans required to be copied verbatim |
| `checks` | JSON of the measured properties of that document |

Because a record is a whole document rather than a loose sentence pair, it is usable both as
sentence pairs and as a document-level consistency set: a name rendered one way in sentence 2
and another way in sentence 9 is visible within the record.

## Measured properties

None of these checks needs a reference translation: how often the output went off-script,
leaked the source's script, came back identical to its source, or dropped a span it was
required to copy verbatim. Counts are over sentences, not documents, and every document
carries its own in `checks`.

{scores}

Two of these columns need reading with care rather than as error rates:

**Identical to source** counts sentences whose translation came back byte-identical to the
input. Much of it is correct. A sentence that is a bare year, a coordinate, a species
binomial or a person's name in Latin script has the same form in both languages, and the
Germanic wikis here are full of short factual sentences like that. The high `frr` figure is
also a genuine property of the pair: North Frisian and German share enough vocabulary that
short sentences coincide. It is still the column to look at first if you suspect copying,
because a long sentence returned unchanged is a real failure -- filter on sentence length
before drawing a conclusion from the rate.

**Protected spans kept** counts the foreign-script spans the prompt required to be copied
character for character that survived into the output. The misses are mostly spans that the
model rendered in the target language's script instead of reproducing, which is a fidelity
loss even where the result is readable. A consumer that cares about exact name forms should
treat a document with a dropped span as suspect; `protected_spans` and `checks` on each row
make that filterable.

## Limitations

Machine-translated data. The target side is model output, not human translation, and
`factuality` is unrated. Use it as training data, never as a test set -- and in particular not
alongside [`sigiranic/underserved-translation-eval`](https://huggingface.co/datasets/sigiranic/underserved-translation-eval),
whose pages come from the same wikis.
"""


PIPELINE_CARD = """---
license: cc-by-sa-4.0
tags:
- machine-translation
- low-resource
- parallel-corpus
- pipeline
---

# Grounded alignment pipeline

The code that produces [`{data}`](https://huggingface.co/datasets/{data}): the generator
script, its grounded prompt, its per-language knowledge files, and the experiment code that
builds the comparison arms and trains and scores them.

A low-resource Wikipedia page is translated into high-resource languages while being grounded
on the genuine parallel articles reached through Wikidata interlanguage links. The parallel
pages are evidence about wording, never a source of content: if the richer article knows
something the source does not, that knowledge stays out.

## Strategy

{strategies}

## Languages

{languages}

## Generating the corpus

```bash
python grounded_alignment.py pages    --languages glk bar --pages 10
python grounded_alignment.py generate --languages glk bar
python grounded_alignment.py score
```

The model endpoint and credentials come from the environment (`--provider`, `--base-url`,
`--api-key-env`); no key is stored in this repository.

## Experiment code

The generated corpus is only useful against something, so the same repository carries the
code that builds those comparisons and measures them.

| file | what it does |
|---|---|
| `scripts/data_value_experiment.py` | Builds every arm from the corpora and trains and scores each run. |
| `scripts/build_baseline_corpus.py` | Downloads the existing OPUS and Tatoeba data that the mined corpus is compared against. |
| `scripts/hcc_arms.sh` | The dispatcher: numbered blocks of arms, each run claimed with a lock so several streams share one list. |
| `scripts/hcc_run_experiment.sh` | Driver for a single run. |
| `scripts/hcc_watch.sh` | Progress view over the run tree. |
| `scripts/best_recipe.py` | Ranks training recipes from the scored runs. |
| `scripts/gemma_speed_probe.py` | Measures what makes a Gemma LoRA training step fast on one card. |
| `scripts/export_results.py` | Writes `results/` below from the run tree. |

## Results

`results/` holds every scored run, exported by `scripts/export_results.py` from the tree that
produced it. `results/runs.jsonl` is the canonical file — one object per run, joinable on
`run_id` — with `results/by_language/` and `results/by_experiment/` as views of it, and
`results/arms.json` recording what each training set is and what it was matched against.
`results/README.md` documents every file and field. Read it before comparing two arms.

Two things worth knowing before reading the numbers these produce. Arms named
`ours_matched_*` are cut to the comparison corpus's **pair count**, and a pair is not the same
amount of text in every corpus — FineTranslations records are machine-translated FineWeb2
documents averaging 179 English words against 13 for a mined sentence, so a pair-count match
hands it roughly thirteen times the text. Arms named `*_wordmatched_*` and
`finetrans_nonwiki_matched_wiki` are matched on pivot-side word count instead. Which control
applies is recorded per arm in `ARMS[name]`, under `match_size_of` or `match_words_of`.
""".replace("{data}", DATA_DATASET)


# --------------------------------------------------------------------------------------- CLI


def main(argv=None) -> int:
    import shortlist_pivots as pivots

    default_languages = pivots.selection()["languages"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=["index", "pages", "generate", "score", "publish"])
    parser.add_argument("--languages", nargs="*", default=default_languages)
    parser.add_argument("--pages", type=int, default=10,
                        help="pages per language; 0 means every eligible page (default 10)")
    parser.add_argument("--strategies", nargs="*", default=None)
    parser.add_argument("--provider", default="astra",
                        choices=["anthropic", "openai", "astra", "transcript"],
                        help="astra is the Codex models behind the local duolane proxy; "
                             "transcript runs offline against replies written under cache/")
    parser.add_argument("--model", default="gpt-6-astra")
    parser.add_argument("--effort", default="low",
                        choices=["low", "medium", "high", "xhigh", "max"],
                        help="Codex reasoning effort. Low is the default: on a real grounded "
                             "page it ran 30%% faster and used 25%% fewer output tokens than "
                             "high, with no measurable loss in the formatting or fidelity "
                             "checks. The cost is dominated by the evidence in the input, not "
                             "by reasoning, so spending more effort buys little here.")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--batch-size", type=int, default=100,
                        help="documents per parquet shard (default 100)")
    parser.add_argument("--max-related-evidence", type=int, default=2,
                        help="related languages in the evidence, besides English (default 2)")
    parser.add_argument("--dataset", default=DATA_DATASET)
    parser.add_argument("--pipeline-dataset", default=PIPELINE_DATASET)
    parser.add_argument("--no-push", action="store_true",
                        help="generate locally without uploading")
    parser.add_argument("--run", default=None)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--max-targets", type=int, default=2)
    parser.add_argument("--min-chars", type=int, default=600)
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--min-sentences", type=int, default=4)
    parser.add_argument("--min-evidence-chars", type=int, default=200)
    parser.add_argument("--max-evidence-chars", type=int, default=12000)
    parser.add_argument("--workers", type=int, default=6,
                        help="parallel workers: parquet readers for index, model requests "
                             "for generate")
    args = parser.parse_args(argv)
    if args.strategies is None:
        args.strategies = available_strategies()
    return {"index": stage_index, "pages": stage_pages, "generate": stage_generate,
            "score": stage_score, "publish": stage_publish}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
