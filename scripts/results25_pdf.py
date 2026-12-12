"""Build results_by_pair.pdf: every arm kept separate, every model side by side.

Reads the block-25 dump produced by scripts/d25.py (only runs under an "ms3000" directory,
i.e. the uniform 3,000-update paper protocol -- mixing in the older 12-epoch runs would put
two different budgets in one column). One page per language pair: rows are arms, columns are
models, and the into-the-low-resource direction gets its own table because it comes from the
bidirectional models rather than from dedicated runs.

    .venv-publish/bin/python scripts/results25_pdf.py [--dump /tmp/d25.json]

Nothing is averaged and nothing is pooled. An arm with no run for a model prints "--" rather
than a number carried over from a different budget or a different model.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

MODELS = ["nllb600m", "marian", "nllb1b3", "llm_lora"]
MODEL_LABEL = {"nllb600m": "NLLB-600M", "marian": "Marian", "nllb1b3": "NLLB-1.3B",
               "llm_lora": "Qwen LoRA"}
# Display codes. Only Alemannic differs from its directory name; see ISO_CODES in
# scripts/data_value_experiment.py for why.
ISO = {"als": "gsw", "bar": "bar", "frr": "frr", "glk": "glk", "mzn": "mzn"}
NAMES = {"als": "Alemannic", "bar": "Bavarian", "frr": "North Frisian",
         "glk": "Gilaki", "mzn": "Mazanderani"}

RATE = {"nllb600m": "5e-4", "marian": "3e-4", "nllb1b3": "3e-4", "llm_lora": "5e-4 (LoRA)"}

# Reading order: ours first, then the designated rival and its size-matched counterpart,
# then each gathered corpus on its own with its matched counterpart directly beneath it.
# baseline_all (every gathered corpus concatenated) is deliberately left out: it hides which
# corpus the score came from, which is the one thing these tables are for.
ARM_ORDER = [
    "ours", "ours_multipivot",
    "human", "ours_matched_human",
    "lin_blind", "ours_matched_lin",
    "public_prose", "ours_matched_public",
    "baseline_finetranslations", "ours_matched_baseline_finetranslations",
    "baseline_wikimatrix", "ours_matched_baseline_wikimatrix",
    "baseline_xlent", "ours_matched_baseline_xlent",
    "baseline_translatewiki", "ours_matched_baseline_translatewiki",
    "baseline_wikimedia", "ours_matched_baseline_wikimedia",
    "baseline_tatoeba", "ours_matched_baseline_tatoeba",
]
ARM_LABEL = {
    "ours": "ours (full)",
    "ours_multipivot": "ours, pivots pooled",
    "human": "human reference set",
    "lin_blind": "lin blind",
    "public_prose": "public prose",
    "baseline_finetranslations": "FineTranslations",
    "baseline_wikimatrix": "WikiMatrix",
    "baseline_xlent": "XLEnt",
    "baseline_translatewiki": "translatewiki",
    "baseline_wikimedia": "wikimedia",
    "baseline_tatoeba": "Tatoeba",
}
OURS = {a for a in ARM_ORDER if a == "ours" or a.startswith("ours_")}


def label_for(arm: str) -> str:
    if arm in ARM_LABEL:
        return ARM_LABEL[arm]
    if arm.startswith("ours_matched_baseline_"):
        return "ours at " + ARM_LABEL.get(arm[len("ours_matched_"):], arm) + " size"
    if arm.startswith("ours_matched_"):
        return "ours at " + arm[len("ours_matched_"):].replace("_", " ") + " size"
    return arm.replace("_", " ")


def tex_escape(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}")):
        text = text.replace(a, b)
    return text


def load(dump: Path) -> list[dict]:
    return json.loads(dump.read_text())["runs"]


def index(runs: list[dict]) -> dict:
    """(pair, arm, model, way, setting) -> best chrF++, plus (pair, arm) -> train pairs.

    "way" is the direction actually scored; "setting" is how the model was trained. These
    are not the same field and must not be read from the same place: scores.json stores the
    *scored* direction in its "direction" key, so a bidirectional run writes
    direction="to_pivot" for its forward pass. How it was trained survives only in the run
    path -- .../<arm>/<model>/<both|to_pivot>/... -- so that is where the setting comes from.
    Reading the setting off the json instead, as the first version of this script did, filed
    every bidirectional score as a one-direction score and let max() merge the two; the
    pivot-to-language tables then came out empty because nothing was ever labelled "both".
    """
    scores: dict = {}
    sizes: dict = {}
    for r in runs:
        if r["chrf2pp"] is None:
            continue
        pair = f"{r['language']}-{r['pivot']}"
        way = r.get("eval_direction") or r.get("direction")
        segments = r["path"].split("/")
        setting = "both" if len(segments) > 3 and segments[3] == "both" else "single"
        key = (pair, r["arm"], r["model"], way, setting)
        if r["chrf2pp"] > scores.get(key, -1):
            scores[key] = r["chrf2pp"]
        if r.get("train_pairs"):
            sizes[(pair, r["arm"])] = max(sizes.get((pair, r["arm"]), 0), r["train_pairs"])
    return {"scores": scores, "sizes": sizes, "manifest": {}}


def cell(value: float | None, best: float | None) -> str:
    if value is None:
        return "--"
    text = f"{value:.2f}"
    return rf"\textbf{{{text}}}" if best is not None and abs(value - best) < 1e-9 else text


def table(data: dict, pair: str, way: str, setting: str) -> str:
    scores, sizes = data["scores"], data["sizes"]
    arms = [a for a in ARM_ORDER
            if any((pair, a, m, way, setting) in scores for m in MODELS)]
    if not arms:
        return ""
    # The bold mark is per column: the best arm for that model, so a reader can see at a
    # glance whether ours or a baseline won on each model without comparing across models.
    best = {}
    for m in MODELS:
        got = [scores[(pair, a, m, way, setting)] for a in arms
               if (pair, a, m, way, setting) in scores]
        best[m] = max(got) if got else None

    lines = [r"\begin{tabular}{@{}lr" + "r" * len(MODELS) + r"@{}}", r"\toprule",
             "arm & pairs & " + " & ".join(MODEL_LABEL[m] for m in MODELS) + r" \\",
             r"\midrule"]
    for arm in arms:
        size = sizes.get((pair, arm))
        row = [tex_escape(label_for(arm)), f"{size:,}" if size else "--"]
        row += [cell(scores.get((pair, arm, m, way, setting)), best[m]) for m in MODELS]
        if arm in OURS:
            row[0] = r"\itshape " + row[0]
        lines.append(" & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


PAPER_MIN_PAIRS = 900    # the floor in scripts/hcc_arms.sh; kept in step by hand


def coverage_note(data: dict, pair: str) -> str:
    """Say why a baseline has no row, so a missing corpus is not read as a missing run.

    A corpus can be missing from a page for two quite different reasons -- it holds no data
    for this language at all, or it holds a handful of pairs and was skipped by the floor --
    and a table of blanks cannot tell them apart. Both are reported with their counts.
    """
    present = data["manifest"].get(pair, {})
    corpora = [a for a in ARM_ORDER if a.startswith("baseline_") or a in ("human", "lin_blind",
                                                                          "public_prose")]
    absent, small = [], []
    for arm in corpora:
        if arm not in present:
            absent.append(ARM_LABEL.get(arm, arm))
        elif present[arm] < PAPER_MIN_PAIRS:
            small.append(f"{ARM_LABEL.get(arm, arm)} ({present[arm]:,})")
    bits = []
    if small:
        bits.append("present but below the " f"{PAPER_MIN_PAIRS:,}" r"-pair floor, so not run: "
                    + ", ".join(small))
    if absent:
        bits.append("no data for this language: " + ", ".join(absent))
    if not bits:
        return ""
    return r"\small\emph{Baselines absent from the tables below} --- " + tex_escape(
        "; ".join(bits)) + r".\normalsize"


def document(data: dict, runs: list[dict]) -> str:
    pairs = sorted({f"{r['language']}-{r['pivot']}" for r in runs})
    parts = [
        r"\documentclass[10pt,a4paper]{article}",
        r"\usepackage[margin=2cm]{geometry}\usepackage{booktabs}\usepackage{longtable}",
        r"\setlength{\parindent}{0pt}\pagestyle{plain}",
        r"\begin{document}",
        r"\section*{Translation results by language pair}",
        "Every arm is listed separately; nothing is pooled or averaged. All runs use the "
        "same budget of 3{,}000 updates with each model's own dev-chosen learning rate "
        "(" + ", ".join(f"{MODEL_LABEL[m]} {RATE[m]}" for m in MODELS) + "). "
        r"Scores are chrF++ on the held-out test set. \emph{Italic} rows are our corpus; "
        r"\textbf{bold} marks the best arm within each model column. "
        r"``--'' means no run exists for that cell yet.\\[4pt]",
        f"Runs included: {len(runs)}. Generated from the block-25 dump.",
        r"\vspace{6pt}",
    ]
    for pair in pairs:
        lang, pivot = pair.split("-")
        # Report ISO 639-3, not the Wikipedia prefix: `als` names Tosk Albanian, and the
        # language here is Alemannic, gsw. The run directories keep the prefix.
        parts.append(rf"\subsection*{{{ISO[lang]} $\leftrightarrow$ {pivot}"
                     rf" \textnormal{{\small ({NAMES[lang]})}}}}")
        blocks = [
            (rf"Into the pivot: {ISO[lang]} $\rightarrow$ {pivot} "
             r"\textnormal{(model trained on this direction only)}",
             "to_pivot", "single"),
            (rf"Out of the pivot: {pivot} $\rightarrow$ {ISO[lang]} "
             r"\textnormal{(from the model trained both ways)}",
             "from_pivot", "both"),
            (rf"Into the pivot: {ISO[lang]} $\rightarrow$ {pivot} "
             r"\textnormal{(from the same model trained both ways)}",
             "to_pivot", "both"),
        ]
        note = coverage_note(data, pair)
        if note:
            parts += [note, r"\vspace{6pt}"]
        wrote = False
        for title, way, setting in blocks:
            body = table(data, pair, way, setting)
            if not body:
                continue
            parts += [rf"\textbf{{{title}}}\\[2pt]", body, r"\vspace{8pt}"]
            wrote = True
        if not wrote:
            parts.append("No scored runs for this pair yet.")
        parts.append(r"\newpage")
    parts.append(r"\end{document}")
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, default=Path("/tmp/d25.json"))
    parser.add_argument("--arm-sizes", type=Path, default=Path("/tmp/arm_sizes.json"),
                        help="prepare_manifest arm sizes, used only for the coverage note")
    parser.add_argument("--out", type=Path, default=Path("dist/results_by_pair.pdf"))
    args = parser.parse_args()

    runs = load(args.dump)
    data = index(runs)
    if args.arm_sizes.exists():
        data["manifest"] = json.loads(args.arm_sizes.read_text())
    tex = document(data, runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "results.tex"
        source.write_text(tex)
        done = subprocess.run(["tectonic", "-o", tmp, str(source)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            print(done.stdout[-3000:])
            print(done.stderr[-3000:])
            raise SystemExit("tectonic failed")
        args.out.write_bytes((Path(tmp) / "results.pdf").read_bytes())
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes) from {len(runs)} runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
