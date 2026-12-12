# Mining parallel text from Wikipedia and the web

The question: what does the standard approach already achieve, and has grounding been tried?

## WikiMatrix is the direct contrast

@schwenk2021wikimatrix mines 135M parallel sentences over 1620 pairs from Wikipedia in 85-96
languages using LASER embeddings. The sentence that matters for our positioning: **it does not
use the interlanguage links Wikipedia provides**, searching instead over all articles per
language. So the closest large-scale Wikipedia resource deliberately discards the signal our
method is built on.

They also state the limitation that motivates this project: for languages with small
Wikipedias, aligning yields only very small amounts of parallel text. That is precisely the
regime glk, mzn, frr and bar sit in, and it is why extraction fails there while generation
can work.

Quality caveat from @qualitydoesmatter2024: WikiMatrix contains many partial sentences.

## Document-pre-selected mining is closer to us

- **CCAligned / M2M-100** (@fan2021beyond): pre-selects document pairs by URL, then mines
  within paired documents only. Same two-stage shape as ours — pair documents, then work
  inside the pair — but still extraction rather than generation.
- **MLQA** limits the parallel-sentence search to documents on the same topic.
- **MT-WIKI** builds a Wikipedia-based multilingual parallel corpus exploiting the resource at
  the document level.
- @schwenk2019ccmatrix scales the same embedding approach to CommonCrawl.
- @contrastivebitext2022 adapts mining to low-resource languages via contrastive learning,
  addressing the problem that LASER and mBERT only cover languages already in the pretrained
  model.

## The nearest prior art

@rasooli2021wikily bootstraps supervision purely from Wikipedia structure: first sentences and
titles of linked pages, plus cross-lingual image captions, as seed parallel data for inducing
dictionaries and cross-lingual embeddings, then mining. In low-resource settings it beat
supervised models boosted by back-translation.

Same raw signal as ours — interlanguage links. Different method, pre-LLM, and it does not
condition generation on the linked article's prose. **Read in full before claiming novelty.**

## Wikipedia against web text

@smith2013dirt ran the Wikipedia-versus-web comparison in 2013. See the novelty assessment in
`README.md` for the numbers; the short version is that web-mined beat Wikipedia-mined on all
three test sets, by most out of domain, which is the same direction as our block 30. Not
size-matched, SMT-era, high-resource pairs.

They also record a contamination problem we share and should cite: Wikipedia text is copied
across the public internet, and they had no simple way to filter it out of web-mined data.
Their suggested remedy is a two-step process — mine the web first, then use models bootstrapped
from that to mine comparable sources like Wikipedia.
