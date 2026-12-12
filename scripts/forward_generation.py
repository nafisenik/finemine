#!/usr/bin/env python3
"""Generate the forward-direction control arm: the model writes the low-resource language.

Every generation arm in this project so far translates *out of* the low-resource language.
``ours`` reads human Gilaki and writes Persian; ``lin_blind`` reads human Bavarian and writes
English; FineTranslations reads FineWeb2 and writes English; back-translation reads monolingual
low-resource text and writes the pivot. In all of them the low-resource side is human text and
the model is only ever asked to produce a language it is already competent in.

That is a design choice we never tested. It means our results do not show that language models
generate good data *for* these languages; they show that you do not need a model that can write
them. The control that separates those two claims is this one: keep the model, the articles, the
evidence, the prompt structure and the corpus size fixed, and reverse the direction so the model
writes the low-resource side. That is the arrangement de Gibert et al. (2025) and TopXGen use,
and the project's own fine-tuned baselines predict it loses -- en->bar scores 29.02 against
bar->en 39.10, en->glk 9.90 against glk->en 15.60.

Nothing here re-implements the generation pipeline. The pages, the model client, the prompt
renderer, the protected-span logic, the document checks and the record shape all come from
``grounded_alignment``; this module inverts the page and drives it.

Stages:

  plan      report what would be generated and what it would cost. No model call, no spend.
  generate  translate pivot articles into the low-resource language, resumably.

Both stages are per-language and per-pivot, so the same command works for any language that has
a page cache. ``--max-source-words`` is the spend control: generation stops once that many words
of pivot-side source have been consumed, which is the axis the training arms are matched on.

Resumability works the way ``grounded_alignment`` does it. ``done.jsonl`` holds the key of every
document already written; re-running with the same ``--run`` skips those and retries the rest, so
a run killed by a network drop, a rate limit or an exhausted budget loses nothing. The word
budget counts what is already done, so resuming a half-finished run stops at the same place a
single run would have.

Example, matching ``ours_scale_1000`` for Gilaki into Persian (14,567 pivot words):

    python scripts/forward_generation.py plan     --languages glk --pivot fa
    python scripts/forward_generation.py generate --languages glk --pivot fa \\
        --run fwd_glk_fa_1000 --max-source-words 14567 --api-key-env ASTRA_API_KEY
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))

import grounded_alignment as ga

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "forward_generation"
DIST = ROOT / "dist" / "forward_generation"

# The strategy mirrors `grounded` with the two languages exchanged, so direction is the only
# variable between this arm and `ours`. Overridable, but any other prompt breaks that property.
STRATEGY = "forward"


def ours_model_from_data(language: str) -> dict:
    """The generator actually recorded on each ``ours`` document, from the shards themselves.

    The manifests cannot be trusted for this. ``dist/grounded_alignment/bar/manifest.json``
    says ``gpt-6-astra``, but the shards say 9,352 of its English documents were written by
    ``gpt-6-sol`` and only 2,936 by astra -- a manifest records the arguments of one
    invocation, and a run resumed later with a different model overwrites it. The per-document
    ``model`` field is written by ``smoldoc_record`` at the time each document is produced, so
    it is the record that cannot drift.

    Returns the majority model, the full counts, and whether the arm is mixed. An empty dict
    when the shards are unreadable here, which leaves the manifest as the only evidence and is
    reported as such rather than silently trusted.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return {}
    files = sorted((ROOT / "dist" / "grounded_alignment").glob("*/data/**/*.parquet"))
    if not files:
        return {}
    counts: dict[str, int] = {}
    for path in files:
        try:
            table = pq.read_table(path, columns=["model", "sl"])
        except Exception:        # noqa: BLE001 - an unreadable shard is not evidence
            continue
        for model, source in zip(table.column("model").to_pylist(),
                                 table.column("sl").to_pylist()):
            if source == language and model:
                counts[model] = counts.get(model, 0) + 1
    if not counts:
        return {}
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    total = sum(counts.values())
    return {"model": ranked[0][0], "documents": total, "counts": dict(ranked),
            "mixed": len(ranked) > 1,
            "majority_share": round(ranked[0][1] / total, 4)}


def ours_settings(language: str) -> dict:
    """The model and reasoning effort that produced the ``ours`` arm for one language.

    Read from the generation manifests rather than hardcoded, because they are the record of
    what actually ran. The forward arm has to match whatever its own language used: spending
    less reasoning on the forward direction would make it score worse for a reason that has
    nothing to do with direction, which is the one thing this control exists to isolate, and it
    would bias the result towards the conclusion we expect. That is worse than no control.

    A language can have several runs with different settings, so the one that matters is the
    one that actually produced the corpus. glk has three manifests, and the two at effort
    ``low`` are a twenty-record pilot and an exploratory four-strategy run that pushed nothing,
    while the 2,078-document production run used ``medium`` -- the same as mzn, bar, als and
    frr. Runs are therefore ranked by how many documents they finished, counted from
    ``done.jsonl`` where it exists and from ``documents_total`` otherwise. Smaller runs that
    disagree are reported, not silently dropped, so a mixed-provenance arm stays visible.
    """
    candidates = []
    for manifest in sorted((ROOT / "dist" / "grounded_alignment").glob("*/manifest.json")):
        try:
            payload = ga.load_json(manifest)
        except (OSError, json.JSONDecodeError):
            continue
        if language not in (payload.get("languages") or []):
            continue
        done = manifest.parent / "done.jsonl"
        if done.exists():
            documents = sum(1 for line in done.read_text(encoding="utf-8").splitlines()
                            if line.strip())
        else:
            documents = payload.get("documents_total") or 0
        candidates.append({"model": payload.get("model"), "effort": payload.get("effort"),
                           "thinking": payload.get("thinking"), "run": manifest.parent.name,
                           "documents": documents})
    if not candidates:
        return {}
    candidates.sort(key=lambda c: (-c["documents"], c["run"]))
    found = dict(candidates[0])
    minor = [c for c in candidates[1:]
             if c["documents"] and (c["effort"] != found["effort"]
                                    or c["model"] != found["model"])]
    if minor:
        found["other_runs_with_different_settings"] = minor
    # The shards outrank the manifest on the model, for the reason in ours_model_from_data.
    # Effort and thinking are not recorded per document, so those still come from the
    # manifest and carry its uncertainty; when the model disagrees, say so rather than
    # quietly replacing one answer with the other.
    from_data = ours_model_from_data(language)
    if from_data:
        found["model_from_data"] = from_data
        if from_data["model"] != found.get("model"):
            found["manifest_model_disagrees"] = found.get("model")
            found["model"] = from_data["model"]
    return found


def check_settings_match(args, language: str) -> tuple[list[str], list[str]]:
    """Settings that differ from what produced ``ours``, split into blocking and advisory.

    Blocking means this run would measure something other than direction: a different model,
    a different reasoning effort, thinking on against off. Advisory means the comparison is
    imperfect for a reason no choice of flags can fix, so there is nothing to refuse -- bar's
    ours arm is 76% gpt-6-sol and 24% gpt-6-astra, and matching the majority is the best
    available control rather than an exact one. Conflating the two was a real bug: the only
    way past an advisory note was ``--allow-settings-drift``, which marks the run as not a
    single-variable control and makes ``forward_pairs`` skip the data entirely.
    """
    reference = ours_settings(language)
    if not reference:
        return ([f"no ours manifest mentions {language}; cannot verify the settings match"],
                [])
    problems: list[str] = []
    notes: list[str] = []
    if reference.get("model") and args.model != reference["model"]:
        source = ("the shards" if reference.get("model_from_data") else "the manifest")
        problems.append(f"model {args.model!r} against ours {reference['model']!r} "
                        f"(from {source}; use --model {reference['model']})")
    data = reference.get("model_from_data") or {}
    if data.get("mixed"):
        notes.append(f"ours for {language} is mixed across models {data['counts']}; "
                     f"majority {data['model']} is {data['majority_share']:.0%} of it, so "
                     f"this control matches most of the arm rather than all of it")
    if reference.get("manifest_model_disagrees"):
        notes.append(f"dist/grounded_alignment/*/manifest.json records "
                     f"{reference['manifest_model_disagrees']!r} for {language}, the shards "
                     f"record {reference['model']!r}; the shards are authoritative")
    if reference.get("effort") and args.effort != reference["effort"]:
        problems.append(f"effort {args.effort!r} against ours {reference['effort']!r}"
                        f" (use --effort {reference['effort']})")
    if reference.get("thinking") is not None and (not args.no_thinking) != reference["thinking"]:
        problems.append(f"thinking {not args.no_thinking} against ours {reference['thinking']}")
    if reference.get("disagreement"):
        problems.append(f"ours manifests disagree on settings for {language}")
    return problems, notes


def page_cache(language: str) -> dict:
    """The page selection `grounded_alignment pages` already wrote for this language."""
    path = ga.CACHE / "pages" / f"{language}.json"
    if not path.exists():
        raise SystemExit(
            f"no page cache for {language}: expected {path}\n"
            f"run: python scripts/grounded_alignment.py pages --languages {language}")
    return ga.load_json(path)


def invert_page(page: dict, pivot: str) -> dict | None:
    """Swap the roles of the low-resource page and one of its parallel articles.

    The result is a page in ``grounded_alignment``'s own shape whose body is the pivot-language
    article and whose evidence includes the low-resource article, so ``run_strategy`` renders the
    forward prompt without knowing anything changed. Returns None when this page has no article
    in the requested pivot, which is the only reason a page is unusable here.

    The low-resource article is carried with its own language code, which puts it in the
    prompt's ``{target_evidence}`` slot -- the same slot the pivot article occupies when the
    pipeline runs in its usual direction. Every other parallel article stays in ``{evidence}``.
    The pivot article itself is removed from evidence: it is the source now, and leaving it in
    would hand the model its own answer.
    """
    source = next((d for d in page["evidence"] if d["language"] == pivot), None)
    if source is None:
        return None
    sentences, separators = ga.segment(source["body"])
    if not sentences:
        return None
    evidence = [{
        "language": page["language"],
        "title": page["title"],
        "url": page["url"],
        "body": page["body"],
    }]
    evidence += [d for d in page["evidence"] if d["language"] != pivot]
    return {
        "language": pivot,
        "wikidata_id": page["wikidata_id"],
        "page_id": page.get("page_id"),
        "title": source["title"],
        "url": source["url"],
        "body": source["body"],
        "sentences": sentences,
        "separators": separators,
        "evidence": evidence,
    }


def source_words(page: dict) -> int:
    """Words of pivot-side source in one inverted page, the axis the arms are matched on."""
    return sum(len(sentence.split()) for sentence in page["sentences"])


def plan_tasks(language: str, pivot: str) -> tuple[list[dict], dict]:
    """Every inverted page for one language and pivot, longest-first, with a coverage report.

    Longest-first rather than shuffled: a word budget met with few long documents costs fewer
    requests than the same budget met with many short ones, and document length is held against
    `ours` by matching on words. The order is deterministic, so a resumed run continues the same
    sequence.
    """
    payload = page_cache(language)
    pages = payload["pages"]
    tasks, missing = [], 0
    for page in pages:
        inverted = invert_page(page, pivot)
        if inverted is None:
            missing += 1
            continue
        tasks.append(inverted)
    tasks.sort(key=lambda p: (-source_words(p), p["wikidata_id"]))
    report = {
        "language": language,
        "pivot": pivot,
        "pages_in_cache": len(pages),
        "pages_without_pivot_article": missing,
        "pages_usable": len(tasks),
        "source_words_available": sum(source_words(p) for p in tasks),
        "target_languages_in_plan": payload["plan"]["target_languages"],
    }
    return tasks, report


def pair_rows(record: dict, *, language: str, pivot: str) -> list[dict]:
    """Training pairs from one generated document, in `data_value_experiment`'s row shape.

    ``srcs`` is the human pivot text and ``trgs`` is the model's low-resource output, which is
    the reverse of every other arm, so ``low`` and ``pivot`` are filled from the opposite
    columns. ``synthetic_side`` already exists in that schema -- back-translation sets it to
    ``pivot`` -- and this is the arm that sets it to ``low``.
    """
    rows = []
    separators = record.get("sep") or []
    paragraph = 0
    for position, (src, trg) in enumerate(zip(record["srcs"], record["trgs"])):
        separator = separators[position] if position < len(separators) else " "
        if src.strip() and trg.strip():
            rows.append({
                "low": trg,
                "pivot": src,
                "origin": "forward",
                "synthetic_side": "low",
                "document_id": record["id"],
                "paragraph_id": f"{record['id']}#{paragraph}",
                "sentence_index": position,
                "sep": separator,
                "language": language,
                "pivot_language": pivot,
            })
        if "\n" in (separator or ""):
            paragraph += 1
    return rows


def stage_plan(args) -> int:
    """Report what each language and pivot would generate, and what it would cost. No spend."""
    budget = args.max_source_words
    overall = []
    for language in args.languages:
        problems, notes = check_settings_match(args, language)
        for message in problems + notes:
            print(f"[warn] {language}: {message}")
        for pivot in args.pivots or page_cache(language)["plan"]["target_languages"]:
            tasks, report = plan_tasks(language, pivot)
            if not tasks:
                print(f"[warn] {language}-{pivot}: no page has an article in {pivot}")
                continue
            # What the budget actually buys, walking the same order generate will.
            used, docs = 0, 0
            for page in tasks:
                if budget and used + source_words(page) > budget:
                    break
                used += source_words(page)
                docs += 1
            if budget and docs == 0:
                # generate stops at the first document that does not fit, so a budget smaller
                # than the longest document buys nothing. Say so rather than rounding up to
                # one document and quoting a spend that would not happen.
                print(f"[warn] {language}-{pivot}: budget {budget:,} is below the longest "
                      f"document ({source_words(tasks[0]):,} words); nothing would generate")
            sentences = sum(len(p["sentences"]) for p in tasks[:docs])
            # A word is roughly 1.4 tokens of input and the output is about the same length as
            # the input; evidence and the system prompt dominate the input, so this is a floor.
            prompt_tokens = int(used * 1.4) + sum(
                len(" ".join(d["body"] for d in p["evidence"]).split()) * 1.4
                for p in tasks[:docs])
            report.update({"documents_to_generate": docs, "source_words_to_generate": used,
                           "sentences_to_generate": sentences,
                           "requests": docs,
                           "input_tokens_floor": int(prompt_tokens),
                           "output_tokens_estimate": int(used * 1.4)})
            overall.append(report)
            print(f"[plan] {language}-{pivot}: {report['pages_usable']} usable pages "
                  f"({report['source_words_available']:,} pivot words available)")
            print(f"       budget {budget or 'none':>9} -> {docs} documents, "
                  f"{used:,} source words, {sentences:,} sentences, {docs} requests")
            print(f"       tokens: >={report['input_tokens_floor']:,} in, "
                  f"~{report['output_tokens_estimate']:,} out")
            if report["pages_without_pivot_article"]:
                print(f"       {report['pages_without_pivot_article']} pages skipped: "
                      f"no {pivot} article")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(overall, ensure_ascii=False, indent=1) + "\n",
                               encoding="utf-8")
        print(f"[ok]   wrote {args.report}")
    return 0


def stage_generate(args) -> int:
    """Translate pivot articles into the low-resource language, resumably and within budget."""
    languages = {p.stem: ga.load_json(p) for p in (ga.CONFIG / "languages").glob("*.json")}
    strategies = {args.strategy: ga.strategy_config(args.strategy)}
    client = ga.ModelClient(provider=args.provider, model=args.model, base_url=args.base_url,
                            api_key_env=args.api_key_env, thinking=not args.no_thinking,
                            temperature=args.temperature, effort=args.effort)
    # Refuse before spending anything if this run would not be comparable to ours. Advisory
    # notes are printed and recorded but never block: they describe the arm, not this run's
    # settings, so there is nothing an operator could change in response.
    checks = {language: check_settings_match(args, language) for language in args.languages}
    drift = {language: problems for language, (problems, _) in checks.items() if problems}
    notes = {language: note for language, (_, note) in checks.items() if note}
    for language, messages in notes.items():
        for message in messages:
            print(f"[note] {language}: {message}")
    if drift:
        for language, problems in drift.items():
            for problem in problems:
                print(f"[{'warn' if args.allow_settings_drift else 'stop'}] "
                      f"{language}: {problem}")
        if not args.allow_settings_drift:
            print("nothing generated. Match the settings, or pass --allow-settings-drift to "
                  "record the mismatch and continue.")
            return 1

    run_id = args.run or time.strftime("fwd_%Y%m%dT%H%M%SZ", time.gmtime())
    output = DIST / run_id
    (output / "pairs").mkdir(parents=True, exist_ok=True)

    done_log = output / "done.jsonl"
    failed_log = output / "failed.jsonl"
    done: dict[str, int] = {}
    if done_log.exists():
        for line in done_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                entry = json.loads(line)
                done[entry["key"]] = entry.get("source_words", 0)

    # The budget counts work already done, so resuming stops where a single run would have.
    # Per (language, pivot), because each pair is matched against its own arm.
    spent: dict[str, int] = {}
    for key, words in done.items():
        spent[key.rsplit("|", 1)[0]] = spent.get(key.rsplit("|", 1)[0], 0) + words
    if done:
        print(f"resuming {run_id}: {len(done)} documents done, "
              f"{sum(done.values()):,} source words already spent", flush=True)

    # ``_generate_one`` reads these off args; it is the same code path the forward and the
    # usual direction share, so the two arms cannot drift apart in prompt handling.
    call_args = argparse.Namespace(strategies=[args.strategy], model=args.model)

    totals = {"documents": 0, "pairs": 0, "source_words": 0, "failed": 0}
    for language in args.languages:
        for pivot in args.pivots or page_cache(language)["plan"]["target_languages"]:
            tasks, report = plan_tasks(language, pivot)
            if not tasks:
                print(f"[warn] {language}-{pivot}: no page has an article in {pivot}")
                continue
            scope = f"{language}|{pivot}"
            used = spent.get(scope, 0)
            print(f"[run]  {language}-{pivot}: {len(tasks)} usable pages, "
                  f"{used:,} words already done", flush=True)
            for page in tasks:
                key = f"{scope}|{page['wikidata_id']}"
                if key in done:
                    continue
                words = source_words(page)
                if args.max_source_words and used + words > args.max_source_words:
                    # Stop at the first document that does not fit rather than scanning on for
                    # smaller ones. Pages are longest-first, so scanning on would keep issuing
                    # requests until the budget was filled exactly -- more spend than the plan
                    # stage quotes, which is the one number a run is authorised against. The
                    # cost is leaving a little of the budget unused; the manifest records the
                    # size actually reached.
                    print(f"  [stop] next document needs {words:,} words, "
                          f"{args.max_source_words - used:,} left in budget", flush=True)
                    break
                entries, records = ga._generate_one(
                    client, strategies, languages, call_args,
                    config=pivot, page=page, target=language)
                entry = entries[0]
                if not records:
                    failed_log.open("a", encoding="utf-8").write(
                        json.dumps({"key": key, **entry}, ensure_ascii=False) + "\n")
                    totals["failed"] += 1
                    print(f"  [fail] {page['title'][:48]}: "
                          f"{entry['stages'][-1].get('error', 'no output')}", flush=True)
                    continue
                record = records[0]
                rows = pair_rows(record, language=language, pivot=pivot)
                shard = output / "pairs" / f"{language}-{pivot}.jsonl"
                with shard.open("a", encoding="utf-8") as handle:
                    for row in rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                # The document is written before it is logged done, so a crash in between
                # re-does one document rather than losing it. Append-only on both sides.
                with done_log.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "key": key, "source_words": words, "pairs": len(rows),
                        "checks": entry.get("checks", {}),
                        "title": page["title"], "wikidata_id": page["wikidata_id"],
                    }, ensure_ascii=False) + "\n")
                done[key] = words
                used += words
                totals["documents"] += 1
                totals["pairs"] += len(rows)
                totals["source_words"] += words
                checks = entry.get("checks") or {}
                print(f"  [ok]   {page['title'][:40]:<40} {len(rows):>4} pairs  "
                      f"{words:>6,} words  copied={checks.get('identical_to_source', 0)}",
                      flush=True)
                if args.max_source_words and used >= args.max_source_words:
                    print(f"  [stop] budget reached for {language}-{pivot}: {used:,} words",
                          flush=True)
                    break

    manifest = {
        "run": run_id,
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strategy": args.strategy,
        "model": args.model,
        "provider": args.provider,
        "thinking": not args.no_thinking,
        "effort": args.effort,
        "temperature": args.temperature,
        "tools": [],
        "max_source_words": args.max_source_words,
        "languages": args.languages,
        "pivots": args.pivots,
        "ours_settings_by_language": {lang: ours_settings(lang) for lang in args.languages},
        "settings_drift": drift,
        "settings_notes": notes,
        "single_variable_control": not drift,
        "totals_this_invocation": totals,
        "documents_total": len(done),
        "source_words_total": sum(done.values()),
        "direction": "pivot_to_low_resource",
        "synthetic_side": "low",
        "mirrors": "ours (grounded), which generates in the opposite direction",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"[ok]   {run_id}: {totals['documents']} documents, {totals['pairs']} pairs, "
          f"{totals['source_words']:,} source words this run; "
          f"{len(done)} documents total", flush=True)
    if totals["failed"]:
        print(f"[warn] {totals['failed']} documents failed; see {failed_log}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["plan", "generate"])
    parser.add_argument("--languages", nargs="+", required=True,
                        help="low-resource wiki codes, e.g. glk mzn bar")
    parser.add_argument("--pivots", "--pivot", nargs="+", dest="pivots",
                        help="pivot languages to generate from. Defaults to the target "
                             "languages in each language's own page plan.")
    parser.add_argument("--max-source-words", type=int, default=0,
                        help="stop once this many words of pivot-side source have been "
                             "consumed, counting work a previous run already did. 0 means no "
                             "limit. Match this to the arm being compared against: "
                             "ours_scale_1000 is 14,567 words for glk-fa and 16,059 for "
                             "mzn-fa.")
    parser.add_argument("--run", help="run id. Reuse it to resume.")
    parser.add_argument("--strategy", default=STRATEGY,
                        choices=ga.available_strategies(),
                        help="prompt config. The default mirrors `grounded` with the "
                             "languages exchanged, which is what makes direction the only "
                             "variable against ours.")
    parser.add_argument("--report", type=Path, help="write the plan stage's report here")
    parser.add_argument("--provider", default="astra")
    parser.add_argument("--model", default="gpt-6-astra",
                        help="the generator. Keep this identical to the model that produced "
                             "ours, or the comparison measures two things at once.")
    parser.add_argument("--base-url")
    parser.add_argument("--api-key-env")
    parser.add_argument("--effort", default="medium",
                        help="reasoning effort. This must match what produced ours for the "
                             "same language, or the comparison measures effort as well as "
                             "direction. Every production run used medium, so that is the "
                             "default; the script reads the manifests and refuses to run on a "
                             "mismatch. No tools are ever sent, in either direction.")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--allow-settings-drift", action="store_true",
                        help="generate even when the model, effort or thinking setting "
                             "differs from the run that produced ours. The resulting arm is "
                             "not a single-variable control; the mismatch is recorded in the "
                             "manifest so it cannot be reported as one by accident.")
    args = parser.parse_args(argv)
    return {"plan": stage_plan, "generate": stage_generate}[args.stage](args)


if __name__ == "__main__":
    raise SystemExit(main())
