# Licences and redistribution

This repository is **private**. It holds code, scores and model output; it holds no model
weights and no training corpora. Two kinds of file carry other people's text, and their terms
survive into anything copied out of here.

## Test-set text inside the results

`results/predictions/**/predictions.jsonl.gz` — 763 files, 1,392,142 records. Each record is
one test sentence with its reference and the model's output, kept together because a
hypothesis without its reference cannot be re-scored. The references and inputs are upstream
test data:

| source | records | licence | obligation |
|---|---|---|---|
| PARME | 395,000 | MIT | attribution |
| NaLiBaSID | 319,906 | CC-BY-SA-4.0 | share-alike |
| **Gil1000** | 258,550 | **GPL-3.0** | copyleft |
| DOLMA bitext | 190,618 | CC-BY-4.0 | attribution |
| NTREX | 147,445 | CC-BY-SA-4.0 | share-alike |
| Tatoeba Challenge | 46,763 | CC-BY-2.0-FR | attribute Tatoeba contributors |
| xSID | 22,414 | CC-BY-SA-4.0 | share-alike |
| MaiBaam | 11,446 | CC-BY-SA-4.0 | share-alike |

`results/generator_directions/*/hypotheses.jsonl` — 5,410 further test sentences from the same
eight sources plus SMOL (CC-BY-4.0), scored in both directions.

`results/forward_generation/*/pairs/` — the `low` field is Wikipedia prose (CC-BY-SA-4.0); the
`pivot` field is model output. Share-alike applies to the pairs.

Anything published from these inherits the strictest term above, which is GPL-3.0. Everything
else in `results/` — the export, `report.json`, the manifests, the counts, the per-pair PDF —
is scores and metadata with no corpus text.

## Not here at all

FLORES+, Ghana NLP `nsanku`, Betthupferl and the Frontull Ladin sets are test sets for these
languages whose terms forbid re-hosting. No text from them is in this repository or in the
corpora it describes. FLORES+ in particular forbids re-hosting anywhere a web crawler could
reach it.

The training corpora are absent, which keeps two things out of this repository that could not
have been published from it:

- `cis-lmu/bavarian_to_english`, used by the `lin_blind` arm, whose repository **declares no
  licence**. Its scores and predictions are here; its training text is not.
- MLC (Megrelian), CC-BY-**NC**-SA-4.0, the only non-commercial source. It does not appear in
  any retained prediction file.

## Concurrent work

The `gga_*` arms — `gga_laser`, `gga_bge_m3`, `gga_blind`, `gga_variant_a`, `gga_variant_b` —
are data produced by a student under the same supervision as this work. They are concurrent
work: neither an external baseline nor ours, and labelled that way in `arms.json`, in
`results/report.json` and in the paper. Do not relabel them in either direction.

The `lin_blind` arm is external work (Lin et al., SIGTYP 2025, `2025.sigtyp-1.13`).

## Our own work

`scripts/`, `analysis/`, `configs/`, `tests/`, `verify.py` and `paper/` are this project's own,
except `paper/tex-earlier/acl.sty` and `acl_natbib.bst`, which are the ACL template files
distributed by the ACL.

The generated corpus itself (not in this repository) pairs Wikipedia prose under CC-BY-SA-4.0
on the under-resourced side with model output on the pivot side; Wikipedia's share-alike term
applies to those pairs.

## Credentials

Nothing here contains a credential. Every file was scanned — including the gzipped predictions,
decompressed — for Hugging Face tokens, API keys, GitHub tokens, AWS keys, private keys, bearer
tokens and password literals. The `scripts/hcc_*.sh` helpers read a cluster password from the
macOS Keychain at run time and contain no secret themselves; the generation scripts take an API
key only from the environment via `--api-key-env`.
