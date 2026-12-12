# Title candidates

Every title considered for this paper, with why it was raised and why it was dropped. Kept
because the same objections kept recurring, and because several candidates were discarded for
reasons that still apply to anything similar.

**The title is settled.** This file is a record, not an open question.

> **LLMs Outperform Bitext Mining by Translating \
> From Languages They Cannot Write**

Set in `main.tex` on 2026-11-28. Single sentence, no colon. It states the result and the
mechanism in one clause, and the mechanism is ours rather than the one we argue against:
the generator reads the low-resource article and writes the pivot side, which is the direction
it is good at. See Phase 8.

## Constraints that emerged

These were settled during the discussion and apply to any new candidate.

1. **The title is the author's call.** Concerns get stated once, then the title gets built.
2. **No "at equal size"** or any size qualifier in the title. Ruled out explicitly. Size
   control belongs in the abstract and in Section 4.2.
3. **No slogans**, and every word should appear in the measured pre-2022 MT register in
   `STYLE.md`. `outperform` runs 9.8 per 10,000 tokens there; `unlocking`, `demonstrate` and
   `highlight` appear zero times.
4. **No circular selection.** The languages were not chosen because mining fails on them.
   They were chosen for having a usable Wikipedia, a human test set, and no commercial MT.
   Mining's failure is a result, not a criterion.
5. **A figurative title must be load-bearing.** It has to name a mechanism and be cashed out
   in the opening paragraph, or a reviewer reads it as decoration.

## Phase 1: "Bitext Mining Has Stopped Working"

The first line of candidates. All share a premise that turned out to be wrong.

| title | outcome |
|---|---|
| Bitext Mining Has Stopped Working for the Languages That Need It Most: Grounded Generation over Wikipedia's Link Graph | subtitle rejected; "interlanguage links" read badly |
| Bitext Mining Has Stopped Working for the Languages That Need It Most | kept briefly as the bare form |
| ... : A Case Study of Low-Resource Languages | "case study" sounds small and local |
| ... : Parallel Corpora for Machine Translation in Underserved Wikipedias | too long; the colon was cut |
| ... for the Languages That Need Machine Translation Most | wrong noun: the missing thing is data, not translation |
| ... for the Languages That Need Parallel Data Most | the accurate version of the above |
| ... : A Finer Wiki Parallel Corpus for MT of Low-Resource Languages | subtitle too vague |
| ... : Generating Parallel Data from FineWiki for Low-Resource Machine Translation | accurate but long |

**Why the whole phase was dropped:** "has stopped working" implies mining once worked for
these languages. It never did. WikiMatrix covers **2 of the 22** audited languages, and
Wikimedia's own mined output gives frr **80** pairs, glk 694, als 2,825, mzn 3,266. There was
no decline to describe.

## Phase 2: corpus short names

Considered as a leading `Name:` prefix. Collision checks were run on each.

| name | status |
|---|---|
| FineMine | free; used longest |
| ParaWiki | free |
| Verbatim | free in NLP |
| Diptych | free (two unrelated image models) |
| MTWiki | effectively free |
| GlotMine / GlotMT | raised, not pursued |
| MTwiki+ | `+` is unusable in Hugging Face repo names (FLORES+ ships as `flores_plus`) |
| WikiMT | **taken** — `sander-wood/wikimt-x`, WikiMusicText |
| payvand | rejected by the author |

**Why the phase was dropped:** a named-corpus prefix spends the most valuable words in the
title on a name a reader does not yet know.

## Phase 3: "Scale" and "Generation over Retrieval"

| title | outcome |
|---|---|
| FineMine: Mine Documents, Generate Sentences for Low-Resource Machine Translation | the clearest statement of the method; imperative mood read as a slogan |
| FineMine: Bitext Mining Fails the Languages That Need It Most | kept; the objection that it self-contradicts was withdrawn, since *bitext* mining is sentence retrieval while FineMine refers to mining pages |
| FineMine: Let's Scale ... (four variants) | "Let's" is not used in ACL titles |
| Scaling Under-Resourced Machine Translation with LLM-Generated Data Where Bitext Mining Fails | long, and selects languages on mining's failure |
| Generation over Retrieval: Scaling Under-Resourced MT ... Where Bitext Mining Fails | "Generation over Retrieval" was liked; the rest was too long |
| Generation over Retrieval: Low-Resource Machine Translation Where Bitext Mining Fails | closest of this phase |
| Generation Beats Mining at Equal Size: Parallel Data for Low-Resource Machine Translation | rejected by the author |
| Bitext Mining for Low-Resource Languages Needs Generation, Not Retrieval | we also use retrieval, at the page level, so the contrast is false |
| Time to Stop Mining Sentences: Generated Parallel Data for Low-Resource Machine Translation | modelled on the WMT tradition |

**On "scaling":** checked against the data and it holds, but only as a capability claim.
"Scaling Machine *Translation*" is supported on **6 of 7** pairs against `baseline_all`. As a
data-volume claim it is true for only 4 of 7, since ours is smaller on bar-en (0.12x), als-en
(0.18x) and glk-en (0.25x).

## Phase 4: "LLMs Outperform Bitext Mining"

The line that survived. All variants are the author's.

| title | outcome |
|---|---|
| LLMs are here to outperform classical bitext mining for under-resourced languages | "are here to" is purposive and reads as marketing |
| LLMs Outperform Classical Bitext Mining for Under-Resourced Languages | the assertive form |
| Parallel Data from Wikipedia: LLMs Outperform Classical Bitext Mining ... | proposed prefix, not adopted |
| **LLMs Outperform Bitext Mining for Low-Resource Machine Translation** | **set in `main.tex`; the stable core** |
| At Equal Size, LLMs Outperform Bitext Mining ... | set, then removed. Size qualifiers are excluded from the title permanently |
| LLMs can Outperform Bitext Mining ... | the modal hedges without saying on what; "at equal size" was the more precise qualifier, and it was ruled out too |
| LLMs Outperform Bitext Mining ...: Evidence from Germanic and Caspian Languages | set, then superseded. The families are taxonomically exact (see below) and should move to the abstract |

**The claim is supported.** `ours` beats every mined arm in **24 of 24** comparisons across
WikiMatrix, Wikimedia and XLEnt. The strongest clean statement is Wikimedia: we win by +1.60 to
+9.05 chrF++ on **38% to 63% of the words**. Two caveats travel with it: every cell is
`to_pivot`, and the XLEnt comparison is pair-matched, which hands us 5.7x to 7.6x the text.

**On the families.** Verified from Glottolog paths in our own audit: bar, als and frr all sit
under `germ1287 > west2793` (West Germanic); glk and mzn both sit under `casp1236`, which is
Glottolog's literal **Caspian** node. Two unrelated branches, two scripts, three pivots.

## Phase 5: claims that were checked and failed

Raised, tested against the data, and withdrawn.

| claim | why it failed |
|---|---|
| Bitext mining struggles with low-resource languages, **but LLMs can match human performance** | "Human-level" is a quality claim and there is no human evaluation. Worse, the only human comparison we own is confounded: the `human` arm is PARME's *train* split and the test set is PARME's *test* split, so it has a total domain match no Wikipedia corpus can have. Unusable in either direction. |
| Bitext mining **sucks** for low-resource languages, here is our approach to solve the issue | register; and "here is our approach" describes the paper rather than stating a finding, which every paper at the conference could do |
| LLMs are here for MT of low-resource languages **with improving bitext mining** | we do not improve mining, we replace its second stage. The idea underneath is right and is now in Related Work: mining is document retrieval plus sentence alignment, and we keep the first and replace the second |
| Unlocking the next level of languages for Machine Translation | "Unlocking" appears zero times in the measured pre-2022 corpus. Also a scope problem: Bapna et al. (2022) earn "the next thousand languages" with a thousand; we have five |

## Phase 6: proposals from the findings

Offered during the award discussion, not adopted. Listed because each is backed by a
measurement and any could become a different paper.

| title | the finding behind it |
|---|---|
| Sentence Pairs Are Not a Measure of Corpus Size | van Noord et al. (2025) match on sentence pairs; record granularity spans 1.6–2.3 words (XLEnt), 13–15 (mined sentences) and 149–199 (FineTranslations). A correction to published method |
| Bitext Mining Covers Two of the Twenty-Two Languages That Need It | the coverage census; 4.07% of the 1,399,789 baseline records are human-made |
| Generated Parallel Data Replaces Mining, Not Translators | +20 to +25 chrF++ over mining, against a 19x data premium versus human translation (mzn-fa: 38.13 on 476,220 words versus 37.59 on 24,576) — though that premium rests on the confounded human arm |
| Document Retrieval Survives, Sentence Alignment Does Not | Omnilingual MT adopts *global* mining and names *hierarchical* mining as the branch it declines; we take that branch |
| Mining Where the Light Is: Bitext Mining Reaches the Languages That Least Need It | the streetlight effect. Mining needs an encoder that already represents the language, which needs parallel data, which is the missing thing |

## Phase 7: the figurative title

> Translating Into a Language You Cannot Write: \
> LLMs Outperform Bitext Mining for Low-Resource Machine Translation

Set in `main.tex`, then superseded by Phase 8.

**What it rests on:** the generator scores **11.88 chrF++** writing Gilaki against **45.32**
reading it on `gil1000`, and **21.88 against 38.32** on `smol`. Those two test sources have
opposite `is_src_orig`, so they flatter opposite directions, and the asymmetry keeps its sign
on both — translationese explains about half the magnitude and none of the sign.

**The risk:** the figure names the method we *avoid* — forward generation, which is what de
Gibert et al. and TopXGen do — not ours. A reader's first guess will be the opposite. It only
works if the opening paragraph states the mechanism and the number immediately.

**Precedent:** *Mission: Impossible Language Models* won ACL 2024 best paper on the same move.
Figurative titles do succeed; decorative ones do not.

## Phase 8: the final title

> **LLMs Outperform Bitext Mining by Translating \
> From Languages They Cannot Write**

Set in `main.tex` on 2026-11-28. Final.

**Why this is the right one.** It keeps the Phase 7 figure and fixes its single defect. Phase 7
named the method we *avoid* — forward generation into the low-resource language, which is what
de Gibert et al. and TopXGen do — so a reader's first guess was the opposite of our design.
Phase 8 swaps the preposition and the figure now names **our** method: the generator reads the
low-resource Wikipedia article and writes the pivot side. "Cannot write" is no longer a
confession about our output, it is the constraint the design respects.

**Both halves are measured.**

- *Outperform bitext mining*: 24 of 24 comparisons across WikiMatrix, Wikimedia and XLEnt.
  Wikimedia is the clean cell — +1.60 to +9.05 chrF++ on 38% to 63% of the words.
- *Cannot write*: the generator scores 11.88 chrF++ writing Gilaki against 45.32 reading it
  (`gil1000`), and 21.88 against 38.32 (`smol`). Opposite `is_src_orig` on those two test
  sources, same sign both times.

**Structural notes.** One sentence, no colon, present tense, "by" carrying the mechanism — the
same shape as *Language Models Resist Alignment* (ACL 2025 best paper) rather than the WMT
prefix-colon-verdict formula. No size qualifier, per the standing constraint. The
Germanic/Caspian framing and the matched-size condition are not in the title and belong in the
abstract.

## Reference titles consulted

Not candidates. Used to calibrate register.

- **Award winners.** ACL 2026: *The Imperfective Paradox*; *Memory Efficiency and
  Resource-Rational Encoding*; *Characterizing the Expressivity of Local Attention*.
  ACL 2025: *Native Sparse Attention*; *Language Models Resist Alignment*; *Fairness through
  Difference Awareness*; *Theory of Response Sampling*. EMNLP 2026: *DiscoTrace*; *Don't Read
  Everything*. EMNLP 2025: *Infini-gram mini*. ACL 2024: *Mission: Impossible Language
  Models*; *Aya*; *Oracle Bone*. EMNLP 2024: image transcreation; *Thousands of Languages*.
- **PARME**, our own glk/mzn test set, won ACL 2025 Outstanding Paper.
- **WMT has no best-paper award**, but its Findings titles are the story-title tradition:
  *LLMs Are Here but Not Quite There Yet* (WMT23), *The LLM Era Is Here but MT Is Not Solved
  Yet* (WMT24), *Time to Stop Evaluating on Easy Test Sets* (WMT25). The formula is a
  descriptive prefix, a colon, then a full-sentence present-tense verdict.
- **Neighbours whose titles we were measured against:** *Scaling Low-Resource MT via Synthetic
  Data Generation with LLMs* (de Gibert et al., EMNLP 2025); *TopXGen* (Zebaze et al.,
  Findings EMNLP 2025); *Omnilingual MT: Machine Translation for 1,600 Languages* (FAIR,
  arXiv 2603.16309); *Building Machine Translation Systems for the Next Thousand Languages*
  (Bapna et al., arXiv 2205.03983); *Polyglot Teachers* (Miranda, Vulić, Korhonen, EMNLP
  2026).
