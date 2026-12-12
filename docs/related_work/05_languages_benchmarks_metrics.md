# Our languages, test sets, models and metrics

Everything here is something the project already uses. The point of the section is that until
now none of it was cited as literature, only consumed as a file.

## The languages

**Gilaki and Mazanderani.** The trajectory is short and recent: a rule-based Persian-to-Gilaki
transfer system built on Apertium and STAMP (University of Washington MSc, 2015, arguing SMT
was hopeless at the available data scale) → @ahmadi2023script framing script normalisation as
MT for Mazanderani, Gilaki and six other varieties written in Persian or Arabic script →
@ahmadi2025parme building the first parallel corpora → @indoiranian2025inclusive (NeurIPS 2025)
benchmarking LLMs on Mazanderani, Gilaki and Ossetian and documenting dialect confusion,
hallucination and cultural mistranslation as failure modes.

DOLMA-NLP is the group behind PARME, the IWSLT paper and Interspeech ASR work on these
varieties. SilkRoadNLP (First Workshop on NLP and LLMs for the Iranian Language Family, 2026)
is where the newest work in this area appears and should be monitored.

The binding constraint named across all of it is parallel data, compounded by orthographic
inconsistency from Persian-script interference. @ahmadi2023script is therefore relevant to our
preprocessing, not just our citations.

**Bavarian and Alemannic.** @lin2025construction is the direct prior work (see
`03_synthetic_and_mt_corpora.md`). Bavarian also has dialectal SLU resources via xSID
(@vandergoot2021xsid) and NaLiBaSID, and a multi-dialectal Bavarian slot-and-intent line of
work. There is an indirect-question-answering benchmark covering English, German and Bavarian.

## Test sets

- @ahmadi2025parme — glk and mzn test data, and the source of our `human` arm. ~45 volunteers
  over 10 weeks, at least two translators checking each translation. Covers Gilaki, Zazaki,
  Southern Kurdish, Mazanderani, Hawrami, Laki Kurdish, Luri Bakhtiari, Talysh. Verify the full
  author list before citing.
- @caswell2025smol — our record format (`smolsent`) and the glk test portion. Worth noting in
  the paper: SMOL is professionally translated **web** data, unlike FLORES (Wikipedia) or
  Europarl/UDHR, so it is a harder and less Wikipedia-contaminated target than FLORES.
- @federmann2022ntrex — NTREX-128 news references.
- @vandergoot2021xsid — xSID, our bar/gsw/nap data.
- @tiedemann2020tatoeba — the Tatoeba Challenge test splits.
- FLORES+ under the Open Language Data Initiative, now ~230 varieties. Gated; not redistributed
  by us.

## Models

@nllb2022 for nllb600m and nllb1b3; @junczysdowmunt2018marian for the Marian/opus-mt arm;
@hu2022lora for the LoRA configuration behind llm_lora and gemma_lora.

## Metrics

@popovic2017chrfpp is the headline metric (chrF++, `word_order=2`) and @popovic2015chrf is
plain chrF. These are two different numbers two to three points apart, and this project has
confused them at least once, which is why `results/runs.jsonl` exports them as `chrf_pp` and
`chrf` rather than under the sacrebleu key names.

@post2018sacrebleu for reporting discipline. @rei2022comet22 for COMET-22, which exists as a
key in every `scores.json` and is populated in none.

## Baselines

@tiedemann2012opus is the source of every `baseline_*` arm. The als/gsw code collision —
`als` being Tosk Albanian in ISO 639-3 while Alemannic sits under `gsw` — is a practical trap
this literature does not flag prominently, and it cost us ~17,000 records until it was fixed.
Worth a footnote: it is the kind of error that silently shrinks a baseline and flatters the
proposed method.
