# Writing style for the paper

Measured, not guessed. Every frequency below was counted from six machine-translation
papers published 2016–2021, downloaded to `cache/style_corpus/` and converted with
`pdftotext`: WikiMatrix (1907.05791), CCMatrix (1911.04944), Sennrich et al. on
back-translation (1511.06709), Artetxe & Schwenk margin-based mining (1811.01136), Edunov
et al. on back-translation at scale (1808.09381), and Koehn & Knowles on six challenges
for NMT (1706.03872). The counted vocabulary is 29,569 alphabetic tokens of three or more
characters.

Reproduce with the frequency script in the session log, or re-run the download loop and
count again.

## Verbs the field actually uses

Counts are occurrences per 10,000 tokens, summed over inflections.

| verb | /10k | verb | /10k |
|---|---|---|---|
| show / shows / showed | 18.9 | extract | 3.7 |
| improve / improves / improved | 11.0 | evaluate | 3.7 |
| provide / provides | 9.8 | apply / applies | 3.7 |
| outperform / outperforms | 9.8 | contain / contains | 4.0 |
| compare / compares | 8.1 | measure / measures | 4.0 |
| obtain / obtains | 7.1 | require / requires | 4.0 |
| report / reports | 7.1 | produce / produces | 3.4 |
| achieve / achieves | 6.8 | propose | 3.0 |
| observe / observed | 6.4 | filter | 3.0 |
| find / finds | 6.1 | follow / follows | 4.1 |
| increase / increases | 3.4 | yield / yields | 1.4 |
| allow / allows | 3.1 | suggest | 1.4 |
| describe / describes | 2.4 | indicate / indicates | 0.6 |

## Verbs absent from the corpus — do not use

These returned **zero** occurrences across all six papers:

```
demonstrate  demonstrates  highlight  highlights  reduce  leverages  utilize  utilizes
delve  showcase  showcases  underscore  underscores  foster  fosters  navigate  navigates
elevate  elevates  resonate
```

`demonstrate` and `highlight` being absent is the most useful finding here: this field
writes *show*, *report* and *observe*. `leverage` occurs once, `surpass` once.

## Adjectives the field uses

| adjective | /10k | adjective | /10k |
|---|---|---|---|
| parallel | 84.5 | low | 7.1 |
| neural | 47.0 | larger | 7.1 |
| monolingual | 45.3 | additional | 6.8 |
| multilingual | 25.0 | previous | 6.4 |
| different | 18.9 | possible | 6.1 |
| large | 16.6 | higher | 6.1 |
| comparable | 15.2 | small | 5.7 |
| available | 14.5 | various | 4.1 |
| statistical | 14.2 | overall | 4.1 |
| best | 13.9 | recent | 3.4 |
| similar | 9.8 | important | 3.4 |
| better / several | 9.1 | noisy | 2.7 |
| bilingual | 8.8 | simple | 2.7 |
| high / effective | 7.8 | substantial | 2.0 |

## Adjectives absent — do not use

```
intricate  pivotal  paramount  commendable  meticulous  compelling  unwavering  seamless
nuanced  clean  significant
```

`robust` occurs 7 times, `crucial` twice, `comprehensive` once. Treat all three as near
their ceiling: one use each in a full paper, at most.

## AI-writing markers

Counts of the Juzek & Ward focal-word list in the same pre-2022 corpus:

| word | count | word | count |
|---|---|---|---|
| delve | 0 | pivotal | 0 |
| intricate | 0 | resonate | 0 |
| commendable | 0 | testament | 0 |
| meticulous | 0 | underscore | 0 |
| elevate | 0 | showcase / showcasing | 0 |
| foster | 0 | compelling | 0 |
| tapestry | 0 | paramount | 0 |
| realm | 0 | unwavering | 0 |
| navigate | 0 | holistic | 0 |
| landscape | 0 | nuanced | 0 |
| interplay | 0 | myriad | 0 |
| surpass | 1 | leverage | 1 |
| multifaceted | 1 | comprehensive | 1 |
| crucial | 2 | robust | 7 |
| alignment | 55 | | |

`alignment` is a legitimate technical term here and is not a marker. Everything else on
that list is either absent or marginal, so using any of them is a visible departure from
how this field writes.

## Structural tells, which matter more than vocabulary

Single words prove nothing; concentration and structure do. Avoid:

- **Triadic phrasing.** "X, Y and Z" repeatedly, especially with parallel adjectives.
- **Antithesis templates.** "Not only … but also", "It is not X, it is Y", "While X, Y".
  These have risen sharply in NLP papers and are now a recognised tell.
- **Formulaic signposting.** "Firstly / Secondly / Finally", "It is important to note
  that", "In this section, we will".
- **Uniform paragraph length and uniform sentence length.** Human academic prose varies.
- **Em dashes.** Insertion rates vary 200-fold across models; the safest policy in a LaTeX
  paper is none, using commas, colons or parentheses instead.
- **Stacked hedges.** "may potentially suggest that it could be the case".
- **Long-word inflation.** One measured effect of AI rewriting is words of seven or more
  letters rising from 357 to 444 per 1,000. Prefer the short word where one exists.

## Rules applied in `main.tex`

1. Every verb used appears in the measured list above.
2. No word from the absent lists appears anywhere in the draft.
3. No em dashes. No "not only … but also". No "Firstly/Secondly".
4. Claims are stated with numbers rather than intensifiers: "20 to 25 chrF++" rather than
   "substantial gains".
5. Each result paragraph names its own counter-evidence in the same paragraph — the
   Alemannic--English loss, the FineTranslations win, the 1.66x word gap in the
   conditioning ablation — rather than deferring all of it to Limitations.
6. No slogans. The title is a claim with a measurement behind it; the section headings are
   descriptive.

## Sources

- Juzek & Ward, "Why Does ChatGPT 'Delve' So Much?" — the 21 focal words.
- Liang et al., "Mapping the Increasing Use of LLMs in Scientific Papers" (2024).
- "I would rather quit NLP than read another paper like this: The rise of antithesis in NLP
  papers" (arXiv 2610.10092) — the antithesis template tell.
- ACL style files: https://github.com/acl-org/acl-style-files
