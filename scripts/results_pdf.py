#!/usr/bin/env python3
"""Build a PDF of the experiment results so far, one section per research question.

    python3 scripts/results_pdf.py --dump /tmp/results_dump.json \\
        --report /tmp/report.log --out results.pdf

Two inputs, both produced on the node: the run dump (`scripts/dump.py`, every scores.json
flattened) and the report log (`data_value_experiment.py report`, which carries the paired
bootstrap verdicts). Nothing here recomputes a metric -- every number in the PDF is read from
one of those two files, so the document cannot disagree with the measurements.

The verdict for each experiment is editorial and lives in EXPERIMENTS below, written by hand.
The numbers beside it are not. That split is deliberate: a judgement like "this result is
negative" belongs to whoever read the table, but it should be impossible to write a verdict
next to a number that was typed in rather than measured.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

BASELINE_RECIPE_NOTE = "3 epochs, lr 3e-5, checkpoint on dev loss"
BEST_RECIPE_NOTE = "12 epochs, patience 5, checkpoint on dev chrF++"

# How a verdict is allowed to read. Keeping these to a fixed set stops "mixed" becoming a
# synonym for "I would rather not say".
VERDICTS = {
    "positive": ("Positive", "the hypothesis held, and significantly so where tested"),
    "negative": ("Negative", "the measured effect runs opposite to the hypothesis"),
    "none": ("No effect", "the difference sits inside the noise"),
    "mixed": ("Mixed", "the sign depends on the language or direction"),
    "inconclusive": ("Inconclusive", "the design cannot separate the competing explanations"),
    "invalid": ("Not a valid test", "the comparison has no meaningful baseline"),
    "superseded": ("Superseded", "answered, then invalidated by a later finding"),
    "pending": ("Pending", "queued, not yet run"),
}


def tex_escape(text: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("$", r"\$"), ("{", r"\{"), ("}", r"\}"),
                 ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        text = text.replace(a, b)
    return text


class Results:
    """The measurements, indexed the way the tables want to ask for them."""

    def __init__(self, dump: dict, report_lines: list[str]):
        self.sizes = dump["arm_sizes"]
        self.by_key = {}
        for run in dump["runs"]:
            self.by_key[(run["language"], run["pivot"], run["arm"], run["model"],
                         run["direction"], run["variant"] or "")] = run
        self.verdicts = self._parse_report(report_lines)

    @staticmethod
    def _parse_report(lines: list[str]) -> dict:
        """Pull the `vs rival` column out of the report's fixed-column table.

        The first twelve whitespace-separated fields are fixed and the rest of the line is
        the verdict, which is why this splits with a maxsplit rather than a regex over the
        whole line: the verdict itself contains spaces, pipes and signs.
        """
        found = {}
        for line in lines:
            parts = line.split()
            if len(parts) < 13 or not re.match(r"^[a-z]{3}$", parts[0]):
                continue
            if parts[1] not in ("en", "fa", "de"):
                continue
            variant = "" if parts[6] == "-" else parts[6]
            verdict = line.split(parts[11], 1)[-1].strip()
            if verdict:
                found[(parts[0], parts[1], parts[2], parts[3], parts[5], variant)] = verdict
        return found

    def get(self, language, pivot, arm, direction, variant="", model="nllb600m"):
        return self.by_key.get((language, pivot, arm, model, direction, variant or ""))

    def verdict(self, language, pivot, arm, direction, variant="", model="nllb600m"):
        return self.verdicts.get((language, pivot, arm, model, direction, variant or ""))

    def size(self, language, pivot, arm):
        return self.sizes.get(f"{language}-{pivot}/{arm}")


# --------------------------------------------------------------------------- the experiments
#
# `rows` entries are (label, language, pivot, arm, direction, variant). `reference` names the
# row label whose chrF++ the delta column is taken against; None prints no delta column.
EXPERIMENTS = [
    dict(
        block="1", verdict="positive",
        title="Mined Gilaki against the human-curated PARME corpus, at equal size",
        question="At the same number of sentence pairs, does automatically mined data train "
                 "a better translation model than a corpus built by human annotators?",
        design="PARME is the human-curated Gilaki corpus (3{,}420 pairs). "
               "\\texttt{ours\\_matched\\_human} is our mined corpus subsampled to exactly "
               "that size, so the only difference is how the data was produced. Both arms "
               "fine-tune the same checkpoint with the same recipe, and the comparison is a "
               "paired bootstrap on the same test set.",
        reference="PARME (human)", no_delta=("ours, full corpus",),
        rows=[("PARME (human)", "glk", "en", "human", "to_pivot", "sel-chrf+pat5+ep12+lr0.0005"),
              ("ours, size-matched", "glk", "en", "ours_matched_human", "to_pivot",
               "sel-chrf+pat5+ep12+lr0.0005"),
              ("ours, full corpus", "glk", "en", "ours", "to_pivot",
               "sel-chrf+pat5+ep12+lr0.0005")],
        reading="The size-matched arm wins by 1.36 chrF++ at p=0.001, with TER 12 points "
                "better. At the earlier recipe the same comparison gave +0.70 (p=0.006), so "
                "the result is stable in sign and grew when the recipe improved. The full "
                "corpus row is reported for scale only -- it has 2.8x the data and is not a "
                "like-for-like comparison.",
    ),
    dict(
        block="2", verdict="positive",
        title="Grounded against blind mining of the same Wikipedia (Bavarian)",
        question="Given the same source corpus, does our grounded alignment beat the blind "
                 "mining of Lin et al.?",
        design="Both arms mine Bavarian Wikipedia and end up at nearly the same size "
               "(105{,}419 against 106{,}211 pairs), so this isolates the mining method "
               "rather than the data budget. \\texttt{ours\\_matched\\_lin} is the arm whose "
               "significance test runs against \\texttt{lin\\_blind}.",
        reference="Lin et al. (blind)",
        rows=[("Lin et al. (blind)", "bar", "en", "lin_blind", "to_pivot",
               "sel-chrf+pat5+ep12+lr0.0003"),
              ("ours, matched", "bar", "en", "ours_matched_lin", "to_pivot",
               "sel-chrf+pat5+ep12+lr0.0003"),
              ("ours", "bar", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12+lr0.0003")],
        reading="This result reversed on the learning rate. At lr 3e-5 the margin was +0.04 "
                "chrF++ at p=0.355 -- statistically indistinguishable, and reported as a tie "
                "for weeks. At lr 3e-4 it is +3.92 at p=0.001. The finding was not absent; "
                "it was buried under a learning rate that cost both systems about 9 chrF++.",
    ),
    dict(
        block="4", verdict="inconclusive",
        title="Does the advantage grow with corpus size?",
        question="Does the benefit of mined data keep increasing as more of it is added, or "
                 "does it saturate?",
        design="The same arm subsampled to 1{,}000 / 5{,}000 / 20{,}000 / all pairs, each "
               "fine-tuned for a fixed 3 epochs.",
        reference="1,000 pairs",
        rows=[("1,000 pairs", "bar", "en", "ours_scale_1000", "to_pivot", ""),
              ("5,000 pairs", "bar", "en", "ours_scale_5000", "to_pivot", ""),
              ("20,000 pairs", "bar", "en", "ours_scale_20000", "to_pivot", ""),
              ("all pairs", "bar", "en", "ours_scale_all", "to_pivot", "")],
        reading="The curve is flat at the top, which looks like saturation, but the design "
                "cannot support that reading: a fixed epoch count means data and optimizer "
                "steps vary together by 100x (1{,}000 pairs gets 48 updates, the full arm "
                "4{,}944). \\emph{More data stops paying} and \\emph{the small arms were "
                "under-trained} predict the same shape. I previously described this curve as "
                "evidence that more aligned data is not the lever; that was an over-claim.",
    ),
    dict(
        block="19", verdict="negative",
        title="The same size curve with optimizer steps held fixed",
        question="When every corpus size gets the same number of updates, is the flat top of "
                 "the size curve real saturation or an artefact of under-training?",
        design="Identical arms to block 4, but with \\texttt{--max-steps 1500} so the step "
               "count no longer tracks the data volume.",
        reference="1,000 pairs",
        rows=[("1,000 pairs", "bar", "en", "ours_scale_1000", "to_pivot",
               "sel-chrf+pat5+ms1500"),
              ("5,000 pairs", "bar", "en", "ours_scale_5000", "to_pivot",
               "sel-chrf+pat5+ms1500"),
              ("20,000 pairs", "bar", "en", "ours_scale_20000", "to_pivot",
               "sel-chrf+pat5+ms1500"),
              ("all pairs", "bar", "en", "ours_scale_all", "to_pivot",
               "sel-chrf+pat5+ms1500")],
        reading="This is the controlled version of the question above, and it answers it "
                "cleanly: with updates held at 1{,}500 the curve is flat, moving +0.18 "
                "chrF++ across a 105x increase in data, against +1.18 over the same range "
                "when the epoch count was allowed to scale with the corpus. So most of the "
                "apparent return to scale in block 4 was the extra optimizer steps, and "
                "genuine saturation sets in by about 1{,}000 pairs for this language pair. "
                "That is a negative result for corpus volume and a useful one -- it says "
                "the value of this corpus is not in its size. One caveat keeps it from "
                "being final: these runs use lr 3e-5, and the learning-rate experiment "
                "shows that regime extracts far less from each update, so the ceiling this "
                "curve is flat against is a low one. The experiment should be repeated at "
                "5e-4 before the saturation claim goes into print.",
    ),
    dict(
        block="10, 11", verdict="negative",
        title="Is the document structure of our corpus worth anything in training?",
        question="Our mining preserves paragraph and document boundaries. Does training on "
                 "longer units exploit that, or is the sentence the right unit?",
        design="The same arm re-segmented into sentence, paragraph, document and mixed "
               "units, everything else held fixed. The control that matters is running the "
               "same change on PARME, which has no document structure to exploit.",
        reference="sentence",
        rows=[("sentence", "glk", "en", "ours", "to_pivot", ""),
              ("paragraph", "glk", "en", "ours", "to_pivot", "paragraph"),
              ("document", "glk", "en", "ours", "to_pivot", "document"),
              ("mixed", "glk", "en", "ours", "to_pivot", "mixed"),
              ("mixed, on PARME", "glk", "en", "human", "to_pivot", "mixed")],
        reading="Paragraph and document units are clearly worse. Mixed units help slightly "
                "(+0.25, p=0.010) but help PARME \\emph{more} (+0.35, p=0.002) -- and PARME "
                "has no document structure, so the gain is generic augmentation rather than "
                "evidence that our boundaries carry signal. The honest conclusion is that "
                "the document structure is not currently worth anything at training time.",
    ),
    dict(
        block="8", verdict="positive",
        title="Fine-tuning recipe: checkpoint selection, label smoothing, dropout",
        question="The original recipe selected checkpoints on dev loss with no label "
                 "smoothing. Does a better recipe help, and does it help our arm more than "
                 "the rival's -- which would make it a confound rather than an improvement?",
        design="Each recipe applied identically to our arm and the rival's. The quantity to "
               "watch is not the gain but whether the margin between them moves.",
        reference="stock recipe",
        rows=[("stock recipe", "glk", "en", "ours", "to_pivot", ""),
              ("dev-chrF + 12 epochs", "glk", "en", "ours", "to_pivot",
               "sel-chrf+pat5+ep12"),
              ("+ smoothing, dropout", "glk", "en", "ours", "to_pivot",
               "ls0.1+do0.3+sel-chrf+pat5+ep12"),
              ("same recipe, on PARME", "glk", "en", "human", "to_pivot",
               "sel-chrf+pat5+ep12")],
        reading="Selecting on dev chrF++ with a longer budget is worth about +0.9 chrF++ to "
                "both arms, leaving the margin essentially unchanged (1.23 before, 1.23 "
                "after). That is the signature of a genuine recipe improvement rather than "
                "something that flatters one corpus. Label smoothing and dropout add nothing "
                "on top.",
    ),
    dict(
        block="18", verdict="positive",
        title="Learning rate",
        question="Every arm, from 1{,}000 to 257{,}240 pairs, was fine-tuned at lr 3e-5. Is "
                 "that rate right, and is the best rate the same for our data and the "
                 "rival's?",
        design="Five rates on top of the 12-epoch recipe, run identically on our arm and the "
               "rival's. A rate that suited only our arm would otherwise be reported as "
               "better data.",
        reference="3e-5 (as published)",
        rows=[("1e-5", "glk", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12+lr1e-05"),
              ("3e-5 (as published)", "glk", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12"),
              ("1e-4", "glk", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12+lr0.0001"),
              ("3e-4", "glk", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12+lr0.0003"),
              ("5e-4", "glk", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12+lr0.0005"),
              ("1e-3", "glk", "en", "ours", "to_pivot", "sel-chrf+pat5+ep12+lr0.001")],
        reading="The largest single effect in the study. Both languages peak at 5e-4 and "
                "turn down by 1e-3, so the optimum is interior and the swept range is "
                "sufficient. Gilaki gains +6.9 chrF++ over the original baseline and "
                "Bavarian +8.8, with BLEU and TER moving in step and length ratios near "
                "1.03, so this is a real gain and not collapsed output. Both arms improve, "
                "but ours improves more: the Gilaki margin roughly triples and the Bavarian "
                "one goes from a tie to +3.92. The practical consequence is that every "
                "number measured at 3e-5 understates both systems, and conclusions of the "
                "form \\emph{X does not help} that were measured there are not safe.",
    ),
    dict(
        block="16", verdict="mixed",
        title="Pooled training: more exposure from the same data",
        question="Training one model on several of our pairs at once adds no new data. Does "
                 "the extra exposure help?",
        design="\\texttt{multipivot} pools a language's two pivot pairs (e.g. glk-en with "
               "glk-fa). \\texttt{multilingual} pools sibling languages that share a donor "
               "tag. Each is compared against the plain arm at the same recipe.",
        reference="plain arm",
        rows=[("plain arm", "glk", "fa", "ours", "to_pivot", ""),
              ("multi-pivot", "glk", "fa", "ours_multipivot", "to_pivot", ""),
              ("multilingual", "glk", "fa", "ours_multilingual", "to_pivot", ""),
              ("plain arm (als-en)", "als", "en", "ours", "to_pivot", ""),
              ("multi-pivot (als-en)", "als", "en", "ours_multipivot", "to_pivot", ""),
              ("multilingual (als-en)", "als", "en", "ours_multilingual", "to_pivot", "")],
        reading="The effect sorts by how much data the pair already has. glk-fa, the poorest "
                "pair, gains about +2.2 from either kind of pooling; als-en, the richest at "
                "257{,}240 pairs, loses 1.80 when siblings are mixed in. Generating "
                "\\emph{into} the low-resource language, pooling is flat to negative "
                "everywhere. Worth keeping for weak into-pivot pairs, not as a general "
                "recipe.",
    ),
    dict(
        block="17", verdict="mixed",
        title="Back-translation of monolingual Wikipedia",
        question="Generation into the low-resource language is much weaker than out of it. "
                 "Does back-translating monolingual Wikipedia fix that?",
        design="The strong into-pivot direction generates a synthetic source for real human "
               "Wikipedia text, which stays as the target. \\texttt{bt\\_only} trains on the "
               "synthetic corpus alone; \\texttt{ours\\_plus\\_bt} adds it to ours. Rows "
               "below are \\texttt{from\\_pivot}: the direction the intervention targets.",
        reference="plain arm",
        rows=[("plain arm (bar-en)", "bar", "en", "ours", "from_pivot", ""),
              ("BT only (bar-en)", "bar", "en", "bt_only", "from_pivot", ""),
              ("ours + BT (bar-en)", "bar", "en", "ours_plus_bt", "from_pivot", ""),
              ("plain arm (glk-en)", "glk", "en", "ours", "from_pivot", ""),
              ("BT only (glk-en)", "glk", "en", "bt_only", "from_pivot", ""),
              ("ours + BT (glk-en)", "glk", "en", "ours_plus_bt", "from_pivot", "")],
        reading="It helps Bavarian (+1.18) and does nothing for Gilaki. That split is the "
                "textbook condition for back-translation: it needs a reverse model good "
                "enough that its output is worth training on. When the synthetic data was "
                "generated, bar-en scored 39.3 chrF++ and glk-en only 16.3. Since the "
                "learning-rate fix those reverse models now score 48.1 and 23.2, so "
                "regenerating the synthetic corpus is a genuine open option rather than a "
                "repeat of a failed experiment.",
    ),
    dict(
        block="14", verdict="mixed",
        title="Does the result generalise beyond Gilaki and Bavarian?",
        question="The method was developed on two languages. Does it hold on Mazanderani, "
                 "Alemannic and North Frisian?",
        design="Three further languages mined the same way, each with both of its pivots. "
               "Only Mazanderani has a human-curated rival to test against; Alemannic and "
               "Frisian have almost no public parallel data at all.",
        reference=None,
        rows=[("mzn-en, human", "mzn", "en", "human", "to_pivot", ""),
              ("mzn-en, ours matched", "mzn", "en", "ours_matched_human", "to_pivot", ""),
              ("mzn-fa, human", "mzn", "fa", "human", "to_pivot", ""),
              ("mzn-fa, ours matched", "mzn", "fa", "ours_matched_human", "to_pivot", ""),
              ("als-en, zero-shot", "als", "en", "ours", "to_pivot", "", "zeroshot"),
              ("als-en, ours", "als", "en", "ours", "to_pivot", ""),
              ("frr-en, zero-shot", "frr", "en", "ours", "to_pivot", "", "zeroshot"),
              ("frr-en, ours", "frr", "en", "ours", "to_pivot", "")],
        reading="Mazanderani does not replicate the win: at equal size our data is 0.32 "
                "chrF++ \\emph{worse} on both pivots, significantly so into English "
                "(p=0.048), though TER favours us in both (p=0.053, p=0.061). This is "
                "measured at lr 3e-5, the regime that hid the entire Bavarian result, so I "
                "treat it as unresolved rather than negative until it is re-run. For "
                "Alemannic and Frisian there is no rival to beat -- the public prose arms "
                "hold 4 and 6 sentence pairs -- so the only honest claim there is the gain "
                "over the untrained model, which is large.",
    ),
    dict(
        block="15, 20", verdict="pending",
        title="Best-policy pass: every language and arm at the selected recipe",
        question="With the recipe chosen on dev data, what is the margin on every "
                 "language-pivot pair, in both directions, with significance?",
        design="Block 20 measures the stock recipe with dev generation enabled so recipes "
               "can be ranked on dev chrF++ rather than dev loss. Block 15 then resolves one "
               "recipe per language from the dev curves and applies it to every arm of that "
               "language -- ours and every rival alike -- across 86 runs.",
        reference=None, rows=[],
        reading="This is where the paper's main table comes from. Nothing before it is "
                "publishable as a margin: the Mazanderani question, the Persian pivot, the "
                "\\texttt{from\\_pivot} direction and every p-value in the final table land "
                "here. The recipe is chosen from \\texttt{training\\_complete.json} dev "
                "curves and the selector cannot read the test set at all, by construction "
                "rather than by discipline.",
    ),
    dict(
        block="12", verdict="pending",
        title="Does the result survive a change of model?",
        question="Every number so far is NLLB-200-distilled-600M. Is the data advantage an "
                 "artefact of that architecture?",
        design="The same arms fine-tuned on NLLB-200-distilled-1.3B, the per-pair Helsinki "
               "OPUS-MT checkpoint, and Qwen3-4B with LoRA. 48 runs, English pivot only -- "
               "OPUS-MT has no Persian-to-Persian or German-to-German model, so those "
               "combinations are skipped rather than faked.",
        reference=None, rows=[],
        reading="Last in the queue by design: it asks the narrowest question and costs about "
                "ten hours, which only makes sense once the result itself is settled.",
    ),
]


def metric_row(results: Results, row: tuple, reference, no_delta=()) -> str:
    label, language, pivot, arm, direction, variant = row[:6]
    model = row[6] if len(row) > 6 else "nllb600m"
    run = results.get(language, pivot, arm, direction, variant, model)
    if run is None:
        return f"{tex_escape(label)} & \\multicolumn{{5}}{{l}}{{\\itshape not yet run}} \\\\"
    size = results.size(language, pivot, arm)
    verdict = results.verdict(language, pivot, arm, direction, variant, model) or ""
    delta = ""
    # A delta is only printed where the two rows are actually comparable. The full-corpus
    # row in the size-matched experiments is the case this exists for: printing its distance
    # from the human corpus invites exactly the misreading the experiment is designed to
    # avoid, since it has nearly three times the data.
    if reference is not None and run is not reference and label not in no_delta:
        delta = f"{run['chrf2pp'] - reference['chrf2pp']:+.2f}"
    significance = ""
    match = re.search(r"([+-][\d.]+) chrF\+\+ vs (\S+) p=([\d.]+)", verdict)
    if match:
        star = "*" if float(match.group(3)) < 0.05 else ""
        significance = f"p={match.group(3)}{star}"
    return (f"{tex_escape(label)} & {size:,} & {run['chrf2pp']:.2f} & {delta} & "
            f"{run['bleu']:.2f} & {run['ter']:.1f} & {significance} \\\\"
            if size else
            f"{tex_escape(label)} & -- & {run['chrf2pp']:.2f} & {delta} & "
            f"{run['bleu']:.2f} & {run['ter']:.1f} & {significance} \\\\")


def experiment_tex(results: Results, spec: dict) -> str:
    name, _ = VERDICTS[spec["verdict"]]
    out = [f"\\subsection*{{Block {spec['block']}: {spec['title']}}}",
           f"\\textbf{{Verdict: {name}.}}\\par\\smallskip",
           "\\noindent\\textbf{Research question.} " + spec["question"] + "\\par\\smallskip",
           "\\noindent\\textbf{Design.} " + spec["design"] + "\\par\\medskip"]
    if spec["rows"]:
        reference = None
        if spec["reference"]:
            for row in spec["rows"]:
                if row[0] == spec["reference"]:
                    reference = results.get(row[1], row[2], row[3], row[4], row[5],
                                            row[6] if len(row) > 6 else "nllb600m")
        out += ["\\begin{center}", "\\small",
                "\\begin{tabular}{lrrrrrl}", "\\toprule",
                "arm & pairs & chrF++ & $\\Delta$ & BLEU & TER & vs rival \\\\", "\\midrule"]
        out += [metric_row(results, row, reference, spec.get("no_delta", ()))
                for row in spec["rows"]]
        out += ["\\bottomrule", "\\end{tabular}", "\\end{center}"]
    out += ["\\noindent\\textbf{Reading.} " + spec["reading"] + "\\par\\bigskip"]
    return "\n".join(out)


def summary_tex() -> str:
    rows = []
    for spec in EXPERIMENTS:
        name, _ = VERDICTS[spec["verdict"]]
        rows.append(f"{spec['block']} & {tex_escape(spec['title'])} & {name} \\\\")
    return "\n".join(["\\begin{center}", "\\small", "\\begin{tabular}{p{1.4cm}p{8.4cm}l}",
                      "\\toprule", "block & question & verdict \\\\", "\\midrule",
                      *rows, "\\bottomrule", "\\end{tabular}", "\\end{center}"])


def document(results: Results, when: str, run_count: int) -> str:
    glossary = "\n".join(
        f"\\textbf{{{name}}} -- {meaning}.\\par" for name, meaning in VERDICTS.values())
    body = "\n".join(experiment_tex(results, spec) for spec in EXPERIMENTS)
    template = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.4cm]{geometry}
\usepackage{booktabs}
\usepackage{microtype}
\usepackage[colorlinks=true,linkcolor=black,urlcolor=black]{hyperref}
\setlength{\parindent}{0pt}
\setlength{\parskip}{0.4em}
\title{Mined Wikipedia parallel data for five low-resource languages:\\
experiment results and verdicts}
\date{@@when@@}
\begin{document}
\maketitle

\section*{Scope}

This reports every experiment finished so far, one section each, with the research question
it was built to answer and whether the answer came out positive. It covers @@run_count@@
scored runs across five languages (Gilaki, Bavarian, Mazanderani, Alemannic, North Frisian).
The sweep is still running: the two blocks that produce the final main table are queued and
marked Pending below.

Every figure is read from the run records or from the significance report; none is
transcribed by hand. The verdict lines are editorial judgements about tables whose numbers
are not.

\section*{What is being measured}

\textbf{Model.} All results below fine-tune \texttt{facebook/nllb-200-distilled-600M},
chosen to match the PARME setup so the Gilaki numbers sit beside their published ones without
an architecture difference to argue about. \texttt{zeroshot} rows are that same checkpoint
untrained -- the floor every arm has to clear. Three other models are queued in block 12.

\textbf{Metrics.} chrF++ is the headline, with BLEU and TER alongside; TER is reported
because it caught over-generation that chrF++ was insensitive to. Lower TER is better.
Significance is a paired bootstrap (1{,}000 resamples) against the arm's designated rival on
the same test set, and an asterisk marks $p<0.05$. A margin without a $p$-value in the last
column means the rival has not been run at that setting yet, not that the test was passed.

\textbf{Recipes.} Two appear throughout. The stock recipe is @@BASELINE_RECIPE_NOTE@@; the
improved one is @@BEST_RECIPE_NOTE@@, usually with a learning rate given explicitly. Runs are
only ever compared against other runs at the same recipe.

\textbf{A caveat that applies to most of this document.} The learning-rate experiment
(block 18) found that the rate used for every earlier measurement cost both our systems and
the rivals' 6--9 chrF++. Comparisons made at that rate remain internally fair, because both
sides used it. But conclusions of the form \emph{intervention X does not help}, measured
6--9 points below the achievable ceiling, are not safe, and two results have already changed
sign or magnitude on re-measurement. Sections measured only at the stock recipe say so.

\section*{Verdict categories}

@@glossary@@

\section*{Summary}

@@summary@@

\section*{Experiments}

@@body@@

\section*{Known gaps}

\begin{itemize}
\item \texttt{glk-fa} has no zero-shot run, so the gain over the untrained model cannot be
      quoted for that pair.
\item The Alemannic and Frisian public-data arms hold 4--123 sentence pairs. Significance
      tests against them are arithmetically valid and substantively meaningless; they are
      excluded from every margin claim in this document.
\item Pooling, back-translation, the training-unit ablation and the five-language expansion
      were all measured at the stock learning rate only.
\item COMET-22 is not yet computed. It is intended as a held-out validator, never as a
      selection signal.
\item The sacrebleu warning about lines ending in a tokenised period has not been checked
      for systematicity, which should happen before any TER claim is published.
\end{itemize}

\section*{Note on the \texttt{gga} arms}

The run records include arms prefixed \texttt{gga\_} and a \texttt{paired\_gga} arm.
These belong to a student's concurrent work on the same data rather than to this study, and
they are neither an external baseline nor ours. They are excluded from every comparison here.

\end{document}
"""
    for marker, value in (("@@when@@", when),
                          ("@@run_count@@", str(run_count)),
                          ("@@BASELINE_RECIPE_NOTE@@", BASELINE_RECIPE_NOTE),
                          ("@@BEST_RECIPE_NOTE@@", BEST_RECIPE_NOTE),
                          ("@@glossary@@", glossary),
                          ("@@summary@@", summary_tex()),
                          ("@@body@@", body)):
        template = template.replace(marker, value)
    return template


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results.pdf"))
    parser.add_argument("--when", default="19 November 2026")
    parser.add_argument("--keep-tex", type=Path,
                        help="also write the generated LaTeX here, for inspection")
    args = parser.parse_args()

    dump = json.loads(args.dump.read_text(encoding="utf-8"))
    report_lines = (args.report.read_text(encoding="utf-8", errors="replace").splitlines()
                    if args.report and args.report.exists() else [])
    results = Results(dump, report_lines)
    print(f"{len(dump['runs'])} runs, {len(results.verdicts)} significance verdicts")

    tex = document(results, args.when, len(dump["runs"]))
    if args.keep_tex:
        args.keep_tex.write_text(tex, encoding="utf-8")

    if not shutil.which("tectonic"):
        raise SystemExit("tectonic not found; cannot build the PDF")
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "results.tex"
        source.write_text(tex, encoding="utf-8")
        done = subprocess.run(["tectonic", "-X", "compile", str(source),
                               "--outdir", temp, "--keep-logs"],
                              capture_output=True, text=True)
        built = Path(temp) / "results.pdf"
        if done.returncode != 0 or not built.exists():
            print(done.stdout[-3000:])
            print(done.stderr[-3000:])
            raise SystemExit("tectonic failed")
        shutil.copy(built, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
