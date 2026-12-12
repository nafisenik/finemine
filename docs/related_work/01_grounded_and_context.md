# Evidence-conditioned and document-level translation

The question: has anyone else conditioned translation on a *parallel article* and used the
result as training data?

## Document as the unit

@post2023escaping is the position paper: document context resolves ambiguities, the document
is the natural setting for nearly all translation, and MT is stuck in a sentence-level
paradigm. They source document-level training data from back-translation and show gains on
de-en, en-fr, en-ru. Caveat they state themselves: 250-token maximum context, and artificial
sentence boundaries inserted into the input.

@karpinska2023llm is the empirical counterpart, and the strongest support for our paragraph
unit: human evaluation across 18 language pairs finds that asking GPT-3.5 to translate a
paragraph at once beats sentence-by-sentence translation. Critical errors persist.

@contextsurvey2025 surveys the area and reports two things worth knowing: whole-document in a
single turn scores best, and feeding *previously translated* context back in propagates
errors. Our pipeline does the former and not the latter.

A sceptical counter-current exists — some work argues the context encoder acts as a noise
generator improving robustness rather than genuinely using discourse. Worth acknowledging.

## Retrieval-augmented MT

This is the literature closest in spirit, and it is doing a different thing. All of it
conditions *inference*: retrieve similar source-target pairs, dictionary entries, or grammar
excerpts and put them in the prompt, so the LLM translates better right now.

- @merx2024mambai (EURALI 2024): a Mambai manual plus native-speaker sentences; prompts
  augmented with dictionary entries and retrieved parallel sentences improve quality, but
  in-domain and out-of-domain remain far apart.
- @court2024shortcomings (WMT 2024): retrieval from digitised pedagogical materials. Two
  findings we should cite — it is unclear whether failure is retrieval or comprehension, and
  translating *into* a low-resource language is much harder than out of it. The second
  matches our own measured weak side.
- @contextvolume2026: context volume drives performance; the retrieval algorithm is
  secondary.
- @ragcracks2025: prior work assumes retrieved knowledge is correct, and noisy context
  degrades output. Directly relevant to our rule that the parallel article may inform wording
  but never supply content.

## Where this leaves us

No paper found conditions generation on a linked parallel article and then trains a model on
the output. The distinction to make in the paper is **inference-time conditioning versus
corpus construction**: they produce translations, we produce a corpus and discard the
generator.

The honest risk is @rasooli2021wikily (see `02_wikipedia_bitext_mining.md`), which uses
Wikipedia's link structure as supervision. It should be read in full before claiming novelty.
