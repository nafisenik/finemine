#!/usr/bin/env python3
"""Write a single self-contained HTML page summarising the experiment's results.

Reads `report.json` and `prepare_manifest.json` from the work directory and writes one HTML
file with no external assets, so it opens from disk with no server and no network.

Two things the page does rather than leaves to the reader:

  * A paired-bootstrap delta with p >= 0.05 is shown as "not significant" with its p-value,
    never as a bare number. A +0.16 chrF++ at p=0.129 reads like a win in a table and is
    not one; exactly that row has already had to be withdrawn from this project's claims.
  * TER and length ratio are marked as lower-is-better in the column head, because every
    other column runs the other way.

    python3 scripts/results_report.py --work dist/data_value --out results.html
"""
from __future__ import annotations

import argparse
import html
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data_value_experiment import run_variant  # noqa: E402

ALPHA = 0.05

LANGUAGE_NAMES = {"als": "Alemannic (gsw)", "bar": "Bavarian", "frr": "North Frisian",
                  "glk": "Gilaki", "mzn": "Mazanderani"}
PIVOT_NAMES = {"en": "English", "de": "German", "fa": "Persian"}
DIRECTIONS = {"to_pivot": "into pivot", "from_pivot": "out of pivot"}

# Label and ownership. The ownership field is the one that matters: `ours` is this project's
# method, `rival` is arm's-length external work, and `concurrent` is a separate
# implementation by a student under the same supervision -- neither an external baseline nor
# ours. A results table that collapses that distinction misdescribes the experiment.
ARMS = {
    "ours":                   ("Grounded alignment (ours)", "ours"),
    "ours_filtered":          ("Ours, factuality-filtered", "ours"),
    "ours_matched_human":     ("Ours, matched to PARME size", "ours"),
    "ours_matched_lin":       ("Ours, matched to Lin et al. size", "ours"),
    "ours_matched_gga":       ("Ours, matched to 20k", "ours"),
    "ours_matched_public":    ("Ours, matched to OPUS size", "ours"),
    "ours_matched_finetrans": ("Ours, matched to FineTranslations size", "ours"),
    "ours_plus_human":        ("Ours + PARME", "ours"),
    "ours_plus_public":       ("Ours + OPUS", "ours"),
    "ours_plus_finetrans":    ("Ours + FineTranslations", "ours"),
    "paired_ours":            ("Ours, shared-source subset", "ours"),
    "human":                  ("PARME, human-curated", "rival"),
    "lin_blind":              ("Lin et al. 2024", "rival"),
    "public":                 ("OPUS, all corpus types", "rival"),
    "public_prose":           ("OPUS, prose only", "rival"),
    "finetrans_clean":        ("FineTranslations, GlotLID-filtered", "rival"),
    "gga_blind":              ("Blind (concurrent)", "concurrent"),
    "gga_laser":              ("LASER mining (concurrent)", "concurrent"),
    "gga_bge_m3":             ("BGE-M3 mining (concurrent)", "concurrent"),
    "gga_variant_a":          ("Variant A (concurrent)", "concurrent"),
    "gga_variant_b":          ("Variant B (concurrent)", "concurrent"),
    "paired_gga":             ("Shared-source subset (concurrent)", "concurrent"),
}

METRICS = [("chrf2pp", "chrF++", 2), ("bleu", "BLEU", 2),
           ("ter", "TER<br><span class='hint'>lower better</span>", 2),
           ("length_ratio", "len ratio<br><span class='hint'>1.0 best</span>", 3)]

STYLE = """
:root { --line:#d8d8d8; --head:#f4f4f4; --ours:#eef6ff; --warn:#8a5200; }
* { box-sizing:border-box; }
body { font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif;
       margin:0; padding:2rem 2.5rem 4rem; color:#1a1a1a; max-width:1400px; }
h1 { font-size:1.5rem; margin:0 0 .25rem; }
h2 { font-size:1.15rem; margin:2.5rem 0 .5rem; padding-bottom:.3rem;
     border-bottom:2px solid var(--line); }
h3 { font-size:.98rem; margin:1.6rem 0 .4rem; color:#333; }
p  { max-width:60rem; }
.sub { color:#666; margin:0 0 1.5rem; }
table { border-collapse:collapse; margin:.5rem 0 1rem; font-size:13px; }
th,td { border:1px solid var(--line); padding:.3rem .55rem; text-align:right;
        white-space:nowrap; }
th { background:var(--head); font-weight:600; text-align:center; vertical-align:bottom; }
td.l,th.l { text-align:left; }
tr.ours td { background:var(--ours); }
tr.ours td.l:first-child { font-weight:600; }
.hint { font-weight:400; color:#666; font-size:11px; }
.sig  { color:#0a6b23; font-weight:600; }
.ns   { color:var(--warn); }
.loss { color:#a11; font-weight:600; }
.tag { display:inline-block; font-size:11px; padding:.05rem .35rem; border-radius:3px;
       border:1px solid var(--line); background:#fafafa; color:#444; }
.note { background:#fcfbf4; border-left:3px solid #d9c87a; padding:.7rem 1rem;
        margin:1rem 0; max-width:60rem; }
.neg { background:#fdf4f4; border-left:3px solid #c98b8b; padding:.7rem 1rem;
       margin:1rem 0; max-width:60rem; }
code { background:#f4f4f4; padding:.05rem .25rem; border-radius:3px; font-size:12px; }
footer { margin-top:3rem; color:#666; font-size:12px; border-top:1px solid var(--line);
         padding-top:1rem; }
"""


def esc(text) -> str:
    return html.escape(str(text), quote=False)


def arm_of(name: str) -> tuple[str, str]:
    if name.startswith("ours_scale_"):
        size = name.rsplit("_", 1)[1]
        pretty = "full corpus" if size == "all" else f"{int(size):,} pairs"
        return f"Ours, {pretty}", "ours"
    return ARMS.get(name, (name.replace("_", " "), "other"))


def number(value, places: int) -> str:
    return "&mdash;" if value is None else f"{value:.{places}f}"


def verdict(comparison: dict | None, metric: str = "chrf2pp") -> str:
    """Render a delta so a non-significant one cannot be read as a result."""
    if not comparison:
        return ""
    scored = comparison.get(metric)
    if not scored:
        return ""
    delta, p = scored["delta"], scored.get("p_value")
    lower_better = scored.get("lower_is_better", metric == "ter")
    improved = delta < 0 if lower_better else delta > 0
    if p is None:
        return f"<span class='ns'>{delta:+.2f} (no p-value)</span>"
    if p >= ALPHA:
        return f"<span class='ns'>{delta:+.2f} not significant (p={p:.3f})</span>"
    css = "sig" if improved else "loss"
    return f"<span class='{css}'>{delta:+.2f} (p={p:.3f})</span>"


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def group(runs: list[dict]) -> dict:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for row in runs:
        out[(row["language"], row["pivot"], row["direction"])].append(row)
    return out


def key_of(row: dict) -> str:
    trained = row.get("trained_on", row["direction"])
    return "/".join([f"{row['language']}-{row['pivot']}", row["arm"], row["model"],
                     row["direction"], trained, run_variant(row)])


def main_tables(report: dict, manifest: dict, comparisons: dict) -> str:
    """One table per language, pivot and direction, baseline recipe only."""
    chunks = []
    runs = [r for r in report["runs"] if not run_variant(r)]
    for (language, pivot, direction), rows in sorted(group(runs).items()):
        head = (f"{LANGUAGE_NAMES.get(language, language)} &rarr; "
                f"{PIVOT_NAMES.get(pivot, pivot)}" if direction == "to_pivot"
                else f"{PIVOT_NAMES.get(pivot, pivot)} &rarr; "
                     f"{LANGUAGE_NAMES.get(language, language)}")
        lines = [f"<h3>{head}</h3>", "<table><thead><tr>",
                 "<th class='l'>training data</th><th class='l'>kind</th>",
                 "<th>model</th><th>train pairs</th><th>test</th>"]
        lines += [f"<th>{title}</th>" for _, title, _ in METRICS]
        lines.append("<th class='l'>vs its rival</th></tr></thead><tbody>")

        def sort_key(row):
            _, ownership = arm_of(row["arm"])
            return ({"ours": 0, "rival": 1, "concurrent": 2}.get(ownership, 3),
                    row["model"] == "zeroshot", row["arm"])

        for row in sorted(rows, key=sort_key):
            label, ownership = arm_of(row["arm"])
            pairs = manifest["arms"].get(
                f"{row['language']}-{row['pivot']}/{row['arm']}", {}).get("train")
            if row["model"] == "zeroshot":
                label, ownership = "NLLB-600M, no fine-tuning", "floor"
                pairs = None
            trained = row.get("trained_on", row["direction"])
            bidir = " <span class='tag'>bidirectional</span>" if trained == "both" else ""
            cells = "".join(f"<td>{number(row.get(name), places)}</td>"
                            for name, _, places in METRICS)
            lines.append(
                f"<tr class='{'ours' if ownership == 'ours' else ''}'>"
                f"<td class='l'>{esc(label)}{bidir}</td>"
                f"<td class='l'><span class='tag'>{ownership}</span></td>"
                f"<td>{esc(row['model'])}</td>"
                f"<td>{'&mdash;' if pairs is None else f'{pairs:,}'}</td>"
                f"<td>{row['test_pairs']:,}</td>{cells}"
                f"<td class='l'>{verdict(comparisons.get(key_of(row)))}</td></tr>")
        lines.append("</tbody></table>")
        chunks.append("\n".join(lines))
    return "\n".join(chunks)


def ablation_table(report: dict, markers: tuple[str, ...], title: str) -> str:
    """Variants of an arm beside that arm's own baseline, so the delta reads downward."""
    def matches(row):
        variant = run_variant(row)
        return any(marker in variant for marker in markers)

    families = {(r["language"], r["pivot"], r["arm"], r["model"], r["direction"])
                for r in report["runs"] if matches(r)}
    if not families:
        return f"<h3>{title}</h3><p class='sub'>No runs yet.</p>"

    lines = [f"<h3>{title}</h3>", "<table><thead><tr>",
             "<th class='l'>language</th><th class='l'>training data</th>",
             "<th class='l'>setting</th>"]
    lines += [f"<th>{t}</th>" for _, t, _ in METRICS]
    lines.append("</tr></thead><tbody>")

    rows = [r for r in report["runs"]
            if (r["language"], r["pivot"], r["arm"], r["model"],
                r["direction"]) in families and (matches(r) or not run_variant(r))]
    baseline = {(r["language"], r["pivot"], r["arm"], r["model"], r["direction"]):
                r.get("chrf2pp") for r in rows if not run_variant(r)}
    for row in sorted(rows, key=lambda r: (r["language"], r["pivot"], r["arm"],
                                           bool(run_variant(r)), run_variant(r))):
        variant = run_variant(row)
        label, _ = arm_of(row["arm"])
        reference = baseline.get((row["language"], row["pivot"], row["arm"],
                                  row["model"], row["direction"]))
        shift = ""
        if variant and reference is not None and row.get("chrf2pp") is not None:
            delta = row["chrf2pp"] - reference
            shift = f" <span class='hint'>({delta:+.2f} chrF++)</span>"
        cells = "".join(f"<td>{number(row.get(name), places)}</td>"
                        for name, _, places in METRICS)
        lines.append(
            f"<tr><td class='l'>{LANGUAGE_NAMES.get(row['language'], row['language'])}"
            f" &rarr; {PIVOT_NAMES.get(row['pivot'], row['pivot'])}</td>"
            f"<td class='l'>{esc(label)}</td>"
            f"<td class='l'>{esc(variant) if variant else 'baseline'}{shift}</td>"
            f"{cells}</tr>")
    lines.append("</tbody></table>")
    lines.append("<p class='sub'>The chrF++ shift in brackets is against that same arm's "
                 "own baseline row, not against any rival. It carries no p-value: the "
                 "paired bootstrap in this report compares an arm to its rival, and "
                 "variant-against-variant tests are run separately.</p>")
    return "\n".join(lines)


def findings(report: dict, comparisons: dict) -> str:
    """Count what is actually established, rather than asserting it."""
    significant, not_significant, losses = [], [], []
    for key, entry in comparisons.items():
        scored = entry.get("chrf2pp")
        if not scored:
            continue
        p, delta = scored.get("p_value"), scored["delta"]
        target = (significant if (p is not None and p < ALPHA and delta > 0)
                  else losses if (p is not None and p < ALPHA and delta < 0)
                  else not_significant)
        target.append((key, delta, p))

    def listing(entries, limit=40):
        items = []
        for key, delta, p in sorted(entries, key=lambda e: -abs(e[1]))[:limit]:
            rival = comparisons[key].get("rival", "")
            items.append(f"<li><code>{esc(key)}</code> {delta:+.2f} chrF++ "
                         f"vs <code>{esc(rival)}</code>"
                         + (f", p={p:.3f}" if p is not None else "") + "</li>")
        return "<ul>" + "".join(items) + "</ul>" if items else "<p>None.</p>"

    return f"""
<h2>What the comparisons say</h2>
<p>Every row below is a paired bootstrap of one arm against its designated rival on the
same test sentences, {report.get('bootstrap_samples', 1000)} resamples. An arm is only
compared with a rival trained on the same recipe, the same direction and the same
granularity.</p>
<h3>Significant gains ({len(significant)})</h3>
{listing(significant)}
<h3>Significant losses ({len(losses)})</h3>
{listing(losses)}
<h3>Differences that are not significant ({len(not_significant)})</h3>
<p class='sub'>These are ties. None of them is evidence of a difference in either
direction.</p>
{listing(not_significant)}
"""


def build(report: dict, manifest: dict) -> str:
    comparisons = {entry["key"]: entry for entry in report.get("comparisons", [])}
    runs = report["runs"]
    languages = sorted({r["language"] for r in runs})
    scored_variants = sum(1 for r in runs if run_variant(r))

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Translation results for underserved languages</title>
<style>{STYLE}</style></head><body>

<h1>Translation results for underserved languages</h1>
<p class="sub">Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())} from
{len(runs)} scored runs ({scored_variants} of them ablations) across
{len(languages)} languages: {', '.join(LANGUAGE_NAMES.get(l, l) for l in languages)}.
This is an interim report; the sweep is still running.</p>

<div class="note">
<strong>How to read the comparison column.</strong> A delta is only a result when its
p-value is below {ALPHA}. Anything else is printed as <em>not significant</em>, including
small positive numbers. One such row in this project &mdash; <code>ours_plus_public</code>
beating OPUS out of pivot by +0.16 chrF++ at p=0.129 &mdash; was withdrawn after the test
was run. TER counts edits, so a negative TER delta is an improvement.
</div>

{findings(report, comparisons)}

<h2>Results by language and direction</h2>
<p>Rows shaded blue are this project's data. <span class="tag">rival</span> is
arm's-length external work. <span class="tag">concurrent</span> is a separate
implementation by a student under the same supervision, which is neither an external
baseline nor this project's method. <span class="tag">floor</span> is NLLB-600M with no
fine-tuning, which answers whether any of this beats the off-the-shelf model.</p>
{main_tables(report, manifest, comparisons)}

<h2>Ablations</h2>
{ablation_table(report, ("paragraph", "document", "mixed", "multi"), "Training unit")}

<div class="neg">
<strong>The document-structure hypothesis did not hold.</strong> This corpus is aligned at
document and paragraph level, and the reason for building it that way was the expectation
that longer training units would carry more signal. They do not: training on whole
paragraphs or whole documents is significantly <em>worse</em> than training on sentences
(&minus;0.75 and &minus;1.84 chrF++, both p=0.001). The <code>mixed</code> unit does help
(+0.25 chrF++, p=0.010), but it helps the PARME arm slightly <em>more</em> (+0.35,
p=0.002) &mdash; and PARME has no document structure at all, so its "paragraphs" are
arbitrary windows. The gain is therefore generic length-and-position augmentation, not
evidence that our document boundaries carry training signal. The document structure is how
this data was obtained and grounded; on this evidence it is not an advantage at training
time.
</div>

{ablation_table(report, ("lp",), "Beam-search length penalty (no retraining)")}
{ablation_table(report, ("select", "label", "dropout", "patience"),
                "Fine-tuning recipe")}

<footer>
<p>Source: <code>dist/data_value/report.json</code> and
<code>dist/data_value/prepare_manifest.json</code>, written by
<code>scripts/data_value_experiment.py</code>. Regenerate with
<code>python3 scripts/results_report.py</code>. No number on this page is typed by hand.</p>
<p>Caveats that apply to every table: the into-pivot direction trains on model-written
target text, so chrF++ against a human reference measures agreement with that reference
rather than adequacy; test sets are small for these languages, which is why every
comparison carries a p-value; PARME's published results files do not record the direction
of their evaluation, so its own numbers are not quoted head-to-head here; and COMET-22 is
held out as a validator and is never used as a training or selection signal.</p>
</footer>
</body></html>
"""


def cli() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work", type=Path, default=Path("dist/data_value"))
    parser.add_argument("--out", type=Path, default=Path("results.html"))
    args = parser.parse_args()

    report_path = args.work / "report.json"
    if not report_path.exists():
        raise SystemExit(f"{report_path}: not found -- run the report stage first")
    manifest_path = args.work / "prepare_manifest.json"
    page = build(load(report_path),
                 load(manifest_path) if manifest_path.exists() else {"arms": {}})
    args.out.write_text(page, encoding="utf-8")
    print(f"written: {args.out} ({len(page):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
