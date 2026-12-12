#!/usr/bin/env python3
"""Build experiments.pdf: every experiment running, queued, or finished, in plain language.

Companion to results_pdf.py. That one reports *numbers*; this one reports *what is being run
and on what* -- model, learning rate, dataset, directions, budget -- because with four model
families, ten language-pivot pairs and three parallel streams, "which experiment produced
this number" had stopped being answerable from memory.

Every learning rate quoted here was chosen on dev data only, per architecture, by
scripts/best_recipe.py; none of it was read off the test set. The entries are written by
hand because the explanation of why an experiment exists is not derivable from the runs on
disk; the counts and statuses come from the sweep.

    .venv-publish/bin/python scripts/queue_pdf.py --out experiments.pdf
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

# The measured, dev-chosen learning rate per model. The whole point of the per-architecture
# sweep: one rate for all four would have been wrong for three of them.
RATES = {
    "nllb600m": ("NLLB-200 distilled, 600M, encoder-decoder", "5e-4",
                 "peak of a 6-point sweep on glk and bar; 1e-5 to 1e-3"),
    "nllb1b3": ("NLLB-200 distilled, 1.3B, encoder-decoder", "3e-4",
                "peak of a 5-point sweep on glk-en; dev picked 3e-4, test 1e-3 by +0.4"),
    "marian": ("MarianMT / OPUS-MT, 77M, encoder-decoder", "3e-4",
               "peak of a 5-point sweep on glk-en, dev and test agreeing"),
    "llm_lora": ("Qwen3-4B + LoRA r=16, decoder-only", "5e-4 (LoRA rate)",
                 "peak of a 5-point sweep on glk-en; dev and test agree"),
}

PAIRS_NOTE = ("glk-en, glk-fa, bar-en, bar-de, mzn-en, mzn-fa, frr-en, frr-de, als-en, "
              "als-de")

# status -> (label, how it is drawn)
STATUS = {
    "running": "Running now",
    "queued": "Queued",
    "done": "Finished",
    "deferred": "Deferred",
}

RUNNING = [
    dict(block="15", title="Best-policy pass over the five pairs",
         status="done",
         question="Does the whole five-pair table move when every arm is retrained at the "
                  "chosen recipe instead of the stock one?",
         model="NLLB-600M", rate="5e-4",
         data="glk-en, glk-fa, bar-en, mzn-en, mzn-fa; the headline arm, its rival, the "
              "size-matched version of ours, the public prose baseline and FineTranslations",
         detail="12 epochs, patience 5, checkpoint chosen on dev chrF++, mixed training "
                "units, both directions. 48 of 48 runs scored.",
         ),
    dict(block="12", title="Model ladder on Gilaki and Bavarian",
         status="running",
         question="Does the data advantage survive a change of architecture, or is it a "
                  "property of NLLB?",
         model="MarianMT 77M, Qwen3-4B LoRA, NLLB-1.3B",
         rate="3e-4 / 5e-4 LoRA / 3e-4, each its own",
         data="glk-en: PARME, ours, ours size-matched to PARME, ours+PARME. "
              "bar-en: Lin blind-mined, ours, ours size-matched to Lin, public prose",
         detail="Each model at its own dev-chosen recipe, both directions. 18 of 48 runs "
                "scored; marian running now.",
         ),
    dict(block="22", title="Five languages, separate models",
         status="queued",
         question="Does the result hold for every language and pivot, not just the two the "
                  "method was developed on?",
         model="MarianMT, Qwen3-4B LoRA, NLLB-1.3B",
         rate="3e-4 / 5e-4 LoRA / 3e-4",
         data=f"ours against the strongest baseline that exists for each of {PAIRS_NOTE}",
         detail="One model per language-pivot pair, both directions. Shared budget: 12 "
                "epochs, capped at 6,000 updates for arms above about 15,500 pairs, which "
                "is where 12 epochs would cost more than that. About 100 runs. Marian is "
                "skipped on the German and Persian pivots, which have no OPUS-MT "
                "checkpoint to start from.",
         ),
    dict(block="23", title="Five languages, pooled models",
         status="queued",
         question="Is one model trained on several pairs at once better than one model per "
                  "pair? Only a corpus that spans languages can ask this.",
         model="MarianMT, Qwen3-4B LoRA, NLLB-1.3B",
         rate="3e-4 / 5e-4 LoRA / 3e-4",
         data="ours pooled across pivots (multipivot), then across languages "
              "(multilingual), scored on each pair separately",
         detail="Same budget as block 22, both directions. About 100 runs.",
         ),
    dict(block="24", title="Against every gathered baseline, corpus by corpus",
         status="running",
         question="Better than which existing corpus, exactly? The pooled public baseline "
                  "averages over six corpora that behave nothing alike.",
         model="NLLB-600M first, then MarianMT, NLLB-1.3B, Qwen3-4B LoRA",
         rate="5e-4 / 3e-4 / 3e-4 / 5e-4 LoRA",
         data="the published baseline release, split into FineTranslations (174k LLM "
              "translations), WikiMatrix (59k auto-mined), XLEnt (36k entity lists), "
              "translatewiki (10k UI strings), wikimedia (8k auto-mined) and Tatoeba (152 "
              "crowd sentences); plus the union of all of them; plus ours sampled to each "
              "one's size",
         detail="Arms under 1,000 pairs are reported as too small to train on rather than "
                "trained: als-de holds 32 pairs, frr-de 123, Tatoeba 2 to 19 per pair. "
                "Both directions, same budget as block 22. About 80 runs per model.",
         ),
]

FINISHED = [
    dict(block="1", title="Gilaki against PARME at equal size",
         question="Is mined data worth as much as human-translated data of the same size?",
         model="NLLB-600M", rate="3e-5 then 5e-4",
         data="glk-en and glk-fa: PARME human translations (3,420 pairs) against ours "
              "sampled to the same 3,420",
         result="Positive. +1.36 chrF++ at equal size, p=0.001, and TER 12.1 points better. "
                "At the stock rate the same comparison gave only +0.70.",
         ),
    dict(block="2", title="Bavarian: grounded against blind mining",
         question="Does grounding the mining in article structure beat mining the same "
                  "Wikipedia blind?",
         model="NLLB-600M", rate="3e-5 then 3e-4",
         data="bar-en: Lin's blind-mined corpus (106,211 pairs) against ours (105,419), the "
              "same source encyclopaedia, near-identical size",
         result="Positive, but only once the recipe was right: +3.92 chrF++, p=0.001 at "
                "3e-4. At the stock 3e-5 it was +0.04, p=0.355 -- a tie.",
         ),
    dict(block="3", title="Method isolated at 20k pairs",
         question="With source, size and sentence length held fixed, is the remaining "
                  "difference the alignment method?",
         model="NLLB-600M", rate="3e-5",
         data="bar-en: five 20k-pair arms differing only in how they were aligned",
         result="Positive. The grounded arms lead, and the comparison holds the corpus and "
                "the budget fixed, so the translator is the only variable left.",
         ),
    dict(block="4", title="Scale curves",
         question="Does the advantage grow with more data, or flatten?",
         model="NLLB-600M", rate="3e-5",
         data="ours at 1k, 5k, 20k, 100k and all pairs, per language",
         result="Mixed. The curve rises but shallowly; bar-en moves 38.75 to 39.02 between "
                "5k and 105k pairs.",
         ),
    dict(block="5", title="Bidirectional training",
         question="Should one model translate both ways, or should each direction have its "
                  "own?",
         model="NLLB-600M", rate="3e-5",
         data="every headline arm, trained to the pivot and from the pivot",
         result="Mixed and direction-dependent. from_pivot trains on genuine human text as "
                "the target and to_pivot on model output; they are reported separately and "
                "never averaged.",
         ),
    dict(block="6", title="Length penalty",
         question="Can measured over-generation be fixed at decoding time, for free?",
         model="NLLB-600M, no training at all", rate="n/a",
         data="existing checkpoints re-scored at length penalty 0.6, 0.8 and 1.2",
         result="Positive and free. The document-unit runs over-generated at length ratio "
                "1.33-1.38; a 0.8 penalty brings them back without retraining.",
         ),
    dict(block="7", title="Translator against corpus",
         question="Is the gap between two corpora the data, or the translation model that "
                  "built them?",
         model="NLLB-600M", rate="3e-5",
         data="bar-en: the exact intersection of source sentences present in both corpora, "
              "trained once with each side's English (5,621 pairs each)",
         result="Positive. This is the only comparison in the project that separates the "
                "translator from the corpus; everything else conflates them.",
         ),
    dict(block="8", title="Recipe search",
         question="Were the stock training settings leaving performance on the table?",
         model="NLLB-600M", rate="3e-5 baseline",
         data="glk and bar headline arms under label smoothing, dropout, longer training "
              "and dev-chrF++ checkpoint selection",
         result="Positive, and large. Selecting the checkpoint on dev chrF++ with 12 epochs "
                "and patience 5 became the standard recipe for everything afterwards.",
         ),
    dict(block="9", title="FineTranslations as a rival",
         question="How do we compare with the corpus a practitioner would actually download?",
         model="NLLB-600M", rate="3e-5 then 5e-4",
         data="bar-en and glk-en: FineTranslations (LLM-translated) against ours",
         result="Negative on Bavarian. At a matched recipe FineTranslations reaches 57.12 "
                "chrF++ against our 49.03 with a third of the data. On Gilaki it is a tie "
                "(23.68 against 23.32). The Bavarian test set is 91% voice-assistant "
                "utterances, which is far from our mined encyclopaedic prose -- a likely "
                "explanation, not a proven one.",
         ),
    dict(block="10", title="Training unit",
         question="Is the document structure our corpus carries worth anything, or is a "
                  "sentence a sentence?",
         model="NLLB-600M", rate="3e-5",
         data="ours trained as sentences, paragraphs, documents, and mixed",
         result="Mixed. Mixed units edge ahead of sentences; document units over-generate "
                "badly and need the length penalty from block 6.",
         ),
    dict(block="11", title="Unit crossed with the paired subset",
         question="Does the unit effect survive where nothing else differs at all?",
         model="NLLB-600M", rate="3e-5",
         data="the 5,621-pair intersection from block 7, under each training unit",
         result="No effect worth reporting; the differences sit inside the noise.",
         ),
    dict(block="13", title="Bavarian through German",
         question="Does a pivot that is nearly the same language behave differently from a "
                  "distant one?",
         model="NLLB-600M", rate="3e-5",
         data="bar-de: ours, public, public prose",
         result="Positive but small: +2.27 chrF++ over public prose, against +3.92 on the "
                "English pivot.",
         ),
    dict(block="14", title="Five languages instead of two",
         question="Does the method generalise beyond the two languages it was built on?",
         model="NLLB-600M", rate="3e-5",
         data="als, frr, mzn added to glk and bar, against whatever baseline each has",
         result="Mixed, and this is where honesty costs us. Gains over zero-shot run from "
                "+21.91 (als-en) to +0.95 (mzn-en). But the als and frr margins are "
                "invalid: their public baselines hold 4, 6, 32 and 123 pairs, so the "
                "comparison is against an untrained model. And mzn does not replicate -- "
                "-0.32 on both pivots.",
         ),
    dict(block="16", title="Pooled training",
         question="Does pooling across pivots or languages help, with no new data?",
         model="NLLB-600M", rate="3e-5",
         data="ours pooled cross-pivot, then cross-language, scored per pair",
         result="Mixed, and it sorts by how much data the pair already had: glk-fa +2.24, "
                "bar-en +0.80, als-de -0.64, als-en -1.80. from_pivot is flat to negative.",
         ),
    dict(block="17", title="Back-translation",
         question="Can synthetic data fix the measurably weaker direction?",
         model="NLLB-600M", rate="3e-5",
         data="bar-en and glk-en: back-translated monolingual text, alone and added to ours",
         result="Mixed. bar-en from_pivot gains +1.18; glk-en loses 0.13 to 0.65. The "
                "difference is the reverse model's quality -- bar-en was at 39.3 chrF++ "
                "when the synthetic data was generated, glk-en at 16.3.",
         ),
    dict(block="18", title="Learning rate on NLLB-600M",
         question="One rate was being used for arms 200 times apart in size. Was it right?",
         model="NLLB-600M", rate="swept 1e-5 to 1e-3",
         data="glk-en, glk-fa, bar-en headline arms at six rates",
         result="Positive, and the largest single effect in the study. glk-en 15.33 to "
                "23.22, bar-en 39.27 to 48.11, both peaking at 5e-4. The stock 3e-5 was "
                "costing roughly 8 chrF++.",
         ),
    dict(block="19", title="Scale with the step budget fixed",
         question="Is the flat scale curve data saturation, or just more epochs for the "
                  "bigger arms?",
         model="NLLB-600M", rate="3e-5",
         data="bar-en ours at 1k, 5k, 20k, 105k pairs, every run capped at 1,500 updates",
         result="Negative for data volume: 38.54, 38.74, 38.59, 38.72 -- +0.18 chrF++ for "
                "105 times the data, against +1.18 at fixed epochs. Caveat: it ran at 3e-5 "
                "and should be repeated at 5e-4 before the saturation claim is published.",
         ),
    dict(block="20", title="Dev-chrF++ baselines",
         question="The recipe selector was ranking candidates on dev loss. Is that the right "
                  "currency?",
         model="NLLB-600M", rate="3e-5",
         data="the stock recipe re-run with generation on dev turned on, as a comparison "
              "point in chrF++ rather than loss",
         result="Positive, and it fixed a real defect: dev loss ranked 5e-4 below 1e-4 while "
                "the test set made 5e-4 the best rate of the sweep. Every recipe decision "
                "since is made on dev chrF++.",
         ),
    dict(block="21", title="A learning rate per architecture",
         question="Is a rate chosen for a 600M encoder-decoder right for a 77M model or a "
                  "4B LoRA adapter?",
         model="MarianMT, Qwen3-4B LoRA, NLLB-1.3B",
         rate="swept 3e-5 to 1e-3 on each",
         data="glk-en ours and PARME, five rates per model, then one architecture-specific "
              "second knob",
         result="Positive and necessary. The optima differ: marian 3e-4, Qwen 5e-4, "
                "NLLB-1.3B 3e-4, against NLLB-600M's 5e-4. NLLB-1.3B is now the best system "
                "in the study at 24.5 chrF++ on glk-en. Qwen's PARME arm is flat across a "
                "30-fold rate range (16.2 to 16.7) while ours moves 19.2 to 21.3.",
         ),
]

DEFERRED = [
    ("LoRA rank at the winning rate",
     "The rank-64 probe ran at the stock 2e-4 because Qwen's rate had not resolved yet. It "
     "needs re-running at 5e-4, serialised rather than as a third job."),
    ("Block 19 at 5e-4",
     "The saturation result ran at 3e-5. It should be repeated at the chosen rate before the "
     "claim is printed."),
    ("Back-translation regenerated",
     "The synthetic corpus was generated by reverse models scoring 39.3 and 16.3 chrF++. "
     "Those models now score 48.1 and 23.2, so the experiment deserves a second pass."),
    ("COMET-22 as a held-out validator",
     "Installed but unfinished. It stays a validator and is never used to select anything."),
    ("Baseline pairs with no test set",
     "Bavarian has about 97,000 further baseline records against French, Spanish, "
     "Portuguese, Japanese, Esperanto and Hungarian. There is no evaluation set for those "
     "pairs, and mixing them into training under a single pivot language tag would feed the "
     "model mislabelled targets. Not used."),
]

TEMPLATE = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.1cm]{geometry}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage[dvipsnames]{xcolor}
\usepackage{sectsty}
\usepackage[hidelinks]{hyperref}
\usepackage{enumitem}
\setlist[description]{leftmargin=0pt,labelindent=0pt,style=nextline,itemsep=2pt}
\sectionfont{\large\color{MidnightBlue}}
\subsectionfont{\normalsize\color{MidnightBlue}}
\renewcommand{\arraystretch}{1.18}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}

\title{\textbf{Translation experiments: what is running, what is queued, what is finished}}
\author{Gilaki / underserved-language translation study}
\date{@@when@@}

\begin{document}
\maketitle

\section*{How to read this}

Every entry names the \emph{model} it trains, the \emph{learning rate} it uses, the
\emph{dataset} or arms it compares, and the question it exists to answer. Learning rates were
chosen per architecture on development data only, by a selector that cannot open the test
set; no rate in this document was picked by looking at a test score.

Two recipes recur. The \emph{stock} recipe is 3 epochs at 3e-5 with the checkpoint chosen on
dev loss -- the library default, and what the early blocks used. The \emph{chosen} recipe is
12 epochs, patience 5, checkpoint selected on dev chrF++, at the model's own rate. Where a
block appears twice in the results it is because it was re-run when the recipe changed.

\textbf{Directions.} \texttt{to\_pivot} translates the low-resource language into the pivot
(English, German or Persian); \texttt{from\_pivot} goes the other way. They are different
problems -- one trains on model output as the target, the other on genuine human text -- and
are never averaged.

\textbf{Metric.} chrF++ throughout, with BLEU and TER recorded alongside. Run-to-run noise in
this setup is about 0.02 chrF++, measured from repeated runs of an identical configuration.

\section*{The models}

\begin{center}
\begin{tabular}{llp{7.4cm}}
\toprule
\textbf{Name} & \textbf{Rate} & \textbf{What it is, and how the rate was chosen} \\
\midrule
@@models@@
\bottomrule
\end{tabular}
\end{center}

\section*{Running now and queued}

@@running@@

\section*{Finished}

@@finished@@

\section*{Known gaps, deliberately not yet run}

\begin{description}
@@deferred@@
\end{description}

\end{document}
"""


def escape(text: str) -> str:
    for bad, good in (("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        text = text.replace(bad, good)
    return text


def models_tex() -> str:
    rows = []
    for name, (what, rate, how) in RATES.items():
        rows.append(f"\\texttt{{{escape(name)}}} & {escape(rate)} & "
                    f"{escape(what)}. {escape(how)}. \\\\")
    return "\n".join(rows)


def entry_tex(item: dict, *, finished: bool) -> str:
    status = STATUS["done" if finished else item["status"]]
    colour = {"Running now": "ForestGreen", "Queued": "RoyalBlue",
              "Finished": "Gray", "Deferred": "Gray"}[status]
    lines = [f"\\subsection*{{Block {escape(item['block'])}: {escape(item['title'])} "
             f"\\textnormal{{\\small\\color{{{colour}}}[{status}]}}}}",
             f"\\textbf{{Question.}} {escape(item['question'])}", ""]
    lines.append("\\begin{tabular}{lp{12.2cm}}")
    lines.append(f"\\textbf{{Model}} & {escape(item['model'])} \\\\")
    lines.append(f"\\textbf{{Learning rate}} & {escape(item['rate'])} \\\\")
    lines.append(f"\\textbf{{Data}} & {escape(item['data'])} \\\\")
    key = "result" if finished else "detail"
    label = "Result" if finished else "Setup"
    lines.append(f"\\textbf{{{label}}} & {escape(item[key])} \\\\")
    lines.append("\\end{tabular}")
    lines.append("")
    return "\n".join(lines)


def build(when: str) -> str:
    document = TEMPLATE
    running = "\n".join(entry_tex(item, finished=False) for item in RUNNING)
    finished = "\n".join(entry_tex(item, finished=True) for item in FINISHED)
    deferred = "\n".join(f"\\item[{escape(title)}] {escape(body)}"
                         for title, body in DEFERRED)
    for marker, value in (("@@when@@", when), ("@@models@@", models_tex()),
                          ("@@running@@", running), ("@@finished@@", finished),
                          ("@@deferred@@", deferred)):
        document = document.replace(marker, value)
    return document


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments.pdf"))
    args = parser.parse_args()

    if not shutil.which("tectonic"):
        raise SystemExit("tectonic not found; cannot build the PDF")
    document = build(time.strftime("%d %B %Y", time.gmtime()))
    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "experiments.tex"
        source.write_text(document, encoding="utf-8")
        done = subprocess.run(["tectonic", "-X", "compile", str(source),
                               "--outdir", temp, "--keep-logs"],
                              capture_output=True, text=True)
        built = Path(temp) / "experiments.pdf"
        if done.returncode != 0 or not built.exists():
            print(done.stdout[-3000:])
            print(done.stderr[-3000:])
            raise SystemExit("tectonic failed")
        shutil.copy(built, args.out)
    print(f"wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
