# Pivots, multi-pivot transfer and related-language pooling

The question: is `ours_multipivot` / `ours_multilingual` a new finding? No.

## Foundations

@johnson2017google established that one multilingual model over many pairs enables zero-shot
translation and helps low-resource pairs. @zoph2016transfer established parent-child transfer:
train on a high-resource pair, fine-tune on the low-resource one. The surveys
(@haddow2022survey, @ranathunga2023survey) organise the space into multilingual training,
transfer learning, and pivoting, and note the two can be combined by fine-tuning from a
multilingual model.

## Pivoting and pivot selection

Standard pivoting decomposes X→Z into X→Y and Y→Z, and degrades when the two legs are
distantly related. Pivot selection materially affects quality. @kim2019pivot is the
step-wise-pretraining reference for non-English low-resource pairs; a joint-training approach
(IJCAI 2017) reduces error propagation between the legs with connection terms.

Recent work finds multilingual models can beat pivot-based zero-shot translation outright,
since a multilingual model can handle a pair as long as both languages appear with any other
language in parallel data.

## Multi-pivot specifically

@loresmt2022multipivot is the closest prior art to `ours_multipivot`: multiple *related*
languages as pivots for Indic languages, using Bengali, Gujarati, Tamil and Hindi. Reported
+2.03 BLEU from multiple pivots, and +3.67 BLEU / +5.94 chrF when combined with strategic
decoder initialisation.

So the mechanism is established and the gain magnitude is known. Our `ours_multipivot` result
should be presented as consistent with this, not as a discovery.

## What is actually ours here

Not the multilinguality — the fact that only a mined corpus *can* run this comparison for these
languages. Every rival corpus in the experiment (PARME human translations, FineTranslations,
the OPUS baselines, Lin et al.'s Bavarian set) covers a single pivot. `ours_multipivot` and
`ours_multilingual` are therefore arms no competing resource can supply, which is a claim about
the resource's coverage rather than about pooling.

Our pooling groups follow relatedness and script: glk with mzn, bar with als and frr. That
matches the lexical-similarity-based pivoting line in the surveys.

## Unexplored

Adapter-based cross-lingual transfer (MAD-X and successors) is adjacent and unsearched. Given
that two of our model columns are LoRA adapters (@hu2022lora), a reviewer may ask why
language-specific adapters were not compared.
