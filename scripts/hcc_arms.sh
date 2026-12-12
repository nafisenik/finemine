#!/bin/bash
# The arm sweep, run server-side as a single sequential loop on one pinned GPU.
#
# Blocks are ordered by value divided by cost, not by the order they were thought of. One GPU
# runs them in sequence, so whatever is last may never run -- which makes the ordering a real
# decision rather than bookkeeping. Cost is in runs; on these arm sizes a run of nllb600m is
# about three minutes, nllb1b3 about nine, the 4B LoRA about twelve.
#
#   #   block              runs  what only this block answers                       cost
#   --  -----------------  ----  -------------------------------------------------  ----
#   1   Gilaki vs PARME      18  beats human-curated data at equal size             done
#   2   Bavarian vs Lin      14  grounded vs blind, same source wikipedia           done
#   3   Bavarian 20k 5-way    6  method isolated: size and source held fixed        done
#   4   Scale curves          8  does the advantage grow with data                  done
#   5   Bidirectional        27  one model both ways, or two models                 done
#   6   Length penalty       12  fixes measured over-generation. TRAINS NOTHING.    ~20m
#   7   Paired translator     4  is the gap the model (astra vs Gemma) or the data  ~15m
#   8   Recipe               24  dev-chrF selection, label smoothing, dropout       ~90m
#   9   FineTranslations     12  the rival a practitioner will actually reach for   ~45m
#  10   Training unit        16  is our document structure worth anything           ~60m
#  11   Unit x paired         4  the unit effect where nothing else differs         ~15m
#  13   Bavarian via German  10  the pivot that is nearly the same language         ~35m
#  18   Learning rate        10  one rate was used for arms 200x apart in size      ~2h
#  19   Scale, steps fixed    8  separates 'data saturated' from 'under-trained'    ~2h
#  16   Pooled training      ~8  more exposure, no new data; only we can run it     ~40m
#         runs twice: cross-pivot now, cross-language after 14 prepares the siblings
#  17   Back-translation     16  aimed at the measured weak side (generation)       ~3h
#  14   als, frr, mzn        60  five languages instead of two                       ~4h
#  20   Dev-chrF baselines   28  the recipe comparison point, in chrF++ not loss      ~5h
#  15   Best-policy pass     54  one recipe, every arm of the five pairs with rivals ~15h
#  21   Rate per ladder model 24 a rate for a 4B LoRA is not a rate for a 600M        ~8h
#  12   Model ladder         48  does a data result survive a change of model       ~14h
#
# Blocks 20+15 and 21+12 touch disjoint runs, so they are launched as two parallel streams
# on the one GPU (ONLY="20 15" and ONLY="21 12"). 144GB of device memory fits two of these
# jobs comfortably; one sequential stream left most of it idle.
#
# Why this order:
#   * 6 trains nothing at all. It re-scores models that already exist at three length
#     penalties, and the over-generation it targets is measured rather than suspected:
#     length ratio 1.33 on the document-unit run and 1.36-1.38 on the mining arms, against
#     1.014 for ours. Free, and it addresses a known defect.
#   * 7 is four short runs and is the only block that can separate translator from corpus.
#     Every other comparison in the project conflates the two.
#   * 8 is where the literature is most emphatic and this setup was most wrong: selecting
#     checkpoints on dev loss, and no label smoothing at all on small data.
#   * 12 is last. Six hours, and it answers the narrowest question -- whether a result
#     survives a change of architecture -- which only matters once the result is settled.
#
# Set ONLY to run a subset, e.g. ONLY="6 7" for the two cheap decisive blocks.
#
# Both directions are run for the headline arms. from_pivot trains on genuine human Wikipedia
# text as the target; to_pivot trains on model output. They answer different questions and are
# never averaged.
set -u
cd "$(dirname "$0")/.."

MODEL="${MODEL:-nllb600m}"
PY="python3 scripts/data_value_experiment.py"
ONLY="${ONLY:-}"

# How many runs this block actually dispatched. A block that trains nothing is the
# recurring failure in this project: a container without torch, a zero-byte script, and
# most recently block 20 calling a helper that had been deleted -- an undefined function
# inside $(...) yields empty output, so its loop body never ran and the block reported
# success having done nothing. `set -u` does not catch that. Counting dispatches does.
DISPATCHED=0

# Preflight. Twice now this sweep has printed SWEEP COMPLETE having trained nothing: once
# because a curl that does not exist in this container left a stale script in place, and once
# because a bad base64 flag truncated the experiment script to zero bytes. Both times every
# block ran, every command exited 0, and the flag was written. An empty file is valid Python
# and `|| return 0` turns any failure into a skip, so nothing downstream could notice.
#
# So: prove the script is real and runnable before the first block, and refuse to start
# otherwise. A sweep that will do nothing should fail loudly in the first second.
preflight () {
  local script="scripts/data_value_experiment.py"
  [ -s "$script" ] || { echo "FATAL: $script is missing or empty"; return 1; }
  local bytes; bytes=$(wc -c < "$script")
  [ "$bytes" -gt 50000 ] || { echo "FATAL: $script is only $bytes bytes"; return 1; }
  # --help exercises the real argument parser, so a half-written file fails here too.
  $PY --help > /dev/null 2>&1 || { echo "FATAL: $script does not run"; return 1; }
  # The runtime, not just the script. Launched on the host rather than inside the poem
  # container this sweep found no torch, every train and evaluate printed one line and
  # exited 0, `|| return 0` turned each into a skip, and all fifteen blocks "completed" in
  # four seconds. The script being valid is not the same as the environment being right.
  python3 -c 'import torch, transformers' 2>/dev/null || {
    echo "FATAL: torch/transformers missing -- run this inside the poem container,"
    echo "       not on the host: podman exec poem bash -lc '... hcc_arms.sh'"
    return 1
  }
  python3 -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || {
    echo "FATAL: no CUDA device visible; check CUDA_VISIBLE_DEVICES"; return 1; }
  [ -f dist/data_value/prepare_manifest.json ] || { echo "FATAL: no prepare manifest"; return 1; }
  echo "preflight ok: $script $bytes bytes, $(python3 -c "
import json;print(len(json.load(open('dist/data_value/prepare_manifest.json'))['arms']))") arms in manifest"
}

FLAG="dist/data_value/sweep.flag${ONLY:+.$(echo "$ONLY" | tr " " "_")}"
rm -f "$FLAG"
preflight || { echo "SWEEP ABORTED $(date -u +%FT%TZ)"; exit 1; }

arm () {
  local lang="$1" pivot="$2" name="$3" direction="$4" model="${5:-$MODEL}" extra="${6:-}"
  local tag="$lang-$pivot/$name/$model/$direction"
  # With a recipe the run lands in its own variant directory, which this check cannot see;
  # train and evaluate skip on their own completion markers in that case.
  if [ -z "$extra" ] \
     && [ -f "dist/data_value/runs/$lang-$pivot/$name/$model/$direction/scores.json" ]; then
    echo "[skip] $tag already scored"
    return 0
  fi
  if [ ! -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ]; then
    echo "[skip] $tag not prepared"
    return 0
  fi
  # Claim the run before starting it, so several streams can safely be given the same list
  # and divide it between them. Block 25 needed no claim because its three streams own
  # disjoint language pairs, but block 26's eight runs are all glk-en: handed the same list,
  # three streams would each train the same rung, and the skip above cannot stop them because
  # with a recipe the run lives in a variant directory this check never looks at. It also
  # makes a watchdog restart safe if two streams are ever given overlapping pairs.
  #
  # The key includes the recipe. Keyed on the tag alone, block 26's four learning rates
  # collapse to two keys -- glk-en/{ours,human}/gemma_lora/to_pivot -- and the streams would
  # serialise on rungs that have nothing to do with each other.
  # cksum, not md5sum: POSIX, and present on both the node and the laptop the tests run on.
  # md5sum is absent on macOS, where it failed into an *empty* key -- which silently collapsed
  # all four of block 26's learning rates onto one lock and would have serialised the sweep
  # into a single stream. Hence the emptiness check: a hash that did not compute must stop the
  # run, not quietly turn the lock into a global mutex.
  local key lock holder
  key="$(printf '%s|%s' "$tag" "$extra" | cksum | tr -cd '0-9 ' | tr ' ' -)"
  if [ -z "${key//[-]/}" ]; then
    echo "[FATAL] cannot hash the run key for $tag; cksum produced nothing" >&2
    return 1
  fi
  lock="dist/data_value/locks/$(printf '%s' "$tag" | tr / _)-$key"
  mkdir -p dist/data_value/locks
  if ! mkdir "$lock" 2>/dev/null; then
    holder="$(cat "$lock/pid" 2>/dev/null || true)"
    # A live holder is a pid that still exists AND is still a sweep stream. kill -0 alone is
    # not enough: it succeeds on a zombie, because a killed process keeps its pid slot until
    # the parent reaps it, and a stream killed by stopstream.sh is orphaned and sits defunct
    # for a while. That read bar-en/finetrans_wiki as "held by pid 763618" and skipped the
    # arm when 763618 was [bash] <defunct> with an empty cmdline. The cmdline test also
    # covers the other direction -- a recycled pid now belonging to something unrelated.
    if [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null \
       && tr '\0' ' ' < "/proc/$holder/cmdline" 2>/dev/null | grep -q "hcc_arms"; then
      echo "[skip] $tag held by pid $holder"
      return 0
    fi
    # A lock whose holder is gone is a run killed mid-flight, not a run in progress. Left
    # un-reclaimed it would make that cell permanently unrunnable and quietly absent from the
    # table, which is the worse failure of the two.
    echo "[stale lock] $tag reclaiming from pid ${holder:-unknown}"
    rm -rf "$lock"
    mkdir "$lock" 2>/dev/null || { echo "[skip] $tag lost the lock race"; return 0; }
  fi
  echo $$ > "$lock/pid"
  arm_dispatch "$lang" "$pivot" "$name" "$direction" "$model" "$extra"
  rm -rf "$lock"
}

arm_dispatch () {
  local lang="$1" pivot="$2" name="$3" direction="$4" model="$5" extra="$6"
  local tag="$lang-$pivot/$name/$model/$direction"
  echo "=== $(date -u +%H:%M:%S) $tag${extra:+ recipe:$extra}"
  DISPATCHED=$((DISPATCHED+1))
  # Failures are kept, not discarded. `|| return 0` is deliberate -- one broken arm must not
  # stop a sweep of several hundred -- but the previous version threw the reason away with
  # it, and a bar-de arm that died in six seconds left nothing to diagnose. Now the last
  # lines land in a per-arm log and a one-line summary goes to the sweep log.
  local failed="dist/data_value/runs/$lang-$pivot/$name/$model/$direction/failed.log"
  mkdir -p "$(dirname "$failed")"
  # shellcheck disable=SC2086
  # stderr goes to a file and is echoed afterwards, not teed. Process substitution races the
  # read that follows it: block 12 lost sixteen runs to "libgomp: Thread creation failed" and
  # every one was reported as "[FAILED train] ... --" with the reason already gone, which cost
  # three round trips to rediscover by hand.
  if ! $PY train --language "$lang" --pivot "$pivot" --arm "$name" \
                 --model "$model" --direction "$direction" $extra 2> "$failed"; then
    cat "$failed" >&2
    echo "[FAILED train] $tag -- $(grep -iE 'error|Error|raise|SystemExit' "$failed" \
          | tail -2 | tr '\n' ' ')"
    return 0
  fi
  # The same flags go to evaluate: the recipe is part of the run's path, so an evaluate
  # without them would look in the wrong directory.
  # shellcheck disable=SC2086
  # A bidirectional model is one model that translates both ways, so it is scored twice --
  # once per direction, each score in its own folder. Without this it was scored only into
  # the pivot, and the paper table would have had no from-pivot column for the condition
  # whose entire point is that both directions come out of a single model.
  local ways="$direction"
  [ "$direction" = "both" ] && ways="to_pivot from_pivot"
  local way
  for way in $ways; do
    if ! $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" \
                      --model "$model" --direction "$direction" \
                      --eval-direction "$way" $extra 2> "$failed"; then
      cat "$failed" >&2
      echo "[FAILED eval] $tag $way -- $(grep -iE 'error|Error|raise|SystemExit' "$failed" \
            | tail -2 | tr '\n' ' ')"
    fi
  done
  rm -f "$failed"
}

# The untrained floor. zeroshot is a model, not a corpus, so it rides on an arm that exists
# purely to supply the test split -- every arm of one language-pivot shares the same one.
# Without this line there is no answer to "is any of this better than NLLB off the shelf".
floor () {
  arm "$1" "$2" ours "$3" zeroshot
}

# ------------------------------------------------------------------------------ 1. Gilaki
block_1 () {
  for d in to_pivot from_pivot; do
    floor glk en "$d"
    arm glk en human              "$d"
    arm glk en ours               "$d"
    arm glk en ours_matched_human "$d"
    arm glk en ours_plus_human    "$d"
    arm glk fa human              "$d"
    arm glk fa ours               "$d"
    arm glk fa ours_matched_human "$d"
    arm glk fa ours_plus_human    "$d"
  done
}

# ---------------------------------------------------------------------------- 2. Bavarian
block_2 () {
  for d in to_pivot from_pivot; do
    floor bar en "$d"
    arm bar en lin_blind        "$d"
    arm bar en ours             "$d"
    arm bar en ours_matched_lin "$d"
    arm bar en public           "$d"
    arm bar en public_prose     "$d"
    arm bar en ours_plus_public "$d"
  done
}

# The size-controlled five-way, plus ours at the same budget. One direction only -- every arm
# here shares one source set, so the comparison is already controlled.
block_3 () {
  for name in gga_blind gga_laser gga_bge_m3 gga_variant_a gga_variant_b ours_matched_gga; do
    arm bar en "$name" to_pivot
  done
}

block_4 () {
  for size in 1000 5000 20000 all; do
    arm glk en "ours_scale_$size" to_pivot
    arm bar en "ours_scale_$size" to_pivot
  done
}

# ----------------------------------------------------------------------- 5. Bidirectional
#
# The single-direction models answer "what does this corpus teach in this direction". A
# bidirectional model answers a different question: NLLB carries the direction in its
# language tags, so one model can learn both ways at once and the two directions can
# reinforce each other. Which setup suits this data is itself a finding, and the pair is only
# comparable because every other variable is held fixed.
bidir () {
  local lang="$1" pivot="$2" name="$3"
  local base="dist/data_value/runs/$lang-$pivot/$name/$MODEL/both"
  if [ ! -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ]; then
    echo "[skip] $lang-$pivot/$name bidirectional not prepared"; return 0
  fi
  if [ ! -f "$base/training_complete.json" ]; then
    echo "=== $(date -u +%H:%M:%S) $lang-$pivot/$name/$MODEL/both (train)"
    $PY train --language "$lang" --pivot "$pivot" --arm "$name" \
              --model "$MODEL" --direction both || return 0
  fi
  for score_as in to_pivot from_pivot; do
    [ -f "$base/$score_as/scores.json" ] && continue
    echo "=== $(date -u +%H:%M:%S) $lang-$pivot/$name/$MODEL/both -> $score_as"
    $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" \
                 --model "$MODEL" --direction both --eval-direction "$score_as" || return 0
  done
}

block_5 () {
  for name in human ours ours_matched_human ours_plus_human; do
    bidir glk en "$name"
    bidir glk fa "$name"
  done
  for name in lin_blind ours ours_matched_lin public_prose ours_plus_public; do
    bidir bar en "$name"
  done
}

# ---------------------------------------------------------------------- 6. Length penalty
#
# Trains nothing. The models already exist; this re-scores them with the beam search told to
# prefer shorter output. Wu et al. use 0.6; 0.8 and 1.2 bracket it so the shape of the curve
# is visible rather than one point being cherry-picked.
#
# The length penalty is a decoding choice, so each value writes to its own directory beneath
# the one trained model. Without that separation a sweep overwrites the very result it is
# being compared against and only the last value survives.
rescore_lp () {
  local lang="$1" pivot="$2" name="$3" unit="${4:-sentence}"
  local extra=""
  [ "$unit" != "sentence" ] && extra="--unit $unit"
  for lp in 0.6 0.8 1.2; do
    echo "=== $(date -u +%H:%M:%S) $lang-$pivot/$name unit=$unit lp=$lp"
    # shellcheck disable=SC2086
    $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                 --direction to_pivot --length-penalty "$lp" $extra || continue
  done
}

block_6 () {
  rescore_lp bar en ours
  rescore_lp glk en ours
  rescore_lp glk en ours document     # the worst over-generator, so the clearest test
  rescore_lp glk en ours paragraph
}

# ------------------------------------------------------------------ 7. Paired translator
#
# Block 3 cannot tell a translator from a corpus: the two corpora also differ in sentences per
# document (8.5 against 31.8), sentence length (69 against 79 characters) and article count
# (2,365 against 629). Both mine the same Bavarian Wikipedia, so 5,621 source sentences appear
# in both with a different English translation each. Training on exactly that intersection
# holds everything fixed except which model produced the English.
block_7 () {
  for d in to_pivot from_pivot; do
    arm bar en paired_gga  "$d"
    arm bar en paired_ours "$d"
  done
}

# ------------------------------------------------------------------------- 8. The recipe
#
# Every block above uses one recipe: 3 epochs, lr 3e-5, no label smoothing, the model's own
# dropout, and the checkpoint with the lowest dev LOSS. The low-resource MT literature argues
# against three of those five, so they are measured rather than assumed -- and measured as
# opt-in variants, because changing a default would make every run already scored
# incomparable with everything after it.
#
#   * Select on a generation metric, not dev loss. The two diverge, with a reported case of
#     perplexity bottoming out at 30k steps while dev BLEU climbed to 70k. The most
#     consistent recommendation in the literature, and the cheapest to adopt.
#   * Label smoothing should be raised on small data, not dropped: 0.1-0.2, with dropout
#     around 0.3. This setup had none at all, to work around a Trainer bug.
#   * Train into the overfitting regime and select afterwards rather than guessing an epoch
#     count -- hence 12 epochs with patience, not a longer fixed run.
#
# One variable at a time, then the combination, so a gain can be attributed. The rivals get
# the identical treatment, or a gain from better training would be reported as better data.
recipe () {
  local lang="$1" pivot="$2" name="$3"
  local sel="--select-on chrf --patience 5 --epochs 12"
  local reg="--label-smoothing 0.1 --dropout 0.3"
  for flags in "$sel" "$reg" "$sel $reg"; do
    echo "=== $(date -u +%H:%M:%S) $lang-$pivot/$name recipe: $flags"
    # Reasons kept, not discarded. `|| continue` hid a real bug for a whole night: the
    # label-smoothing runs died after 16 seconds on a transformers incompatibility, eight of
    # block 8's twelve runs never happened, and the sweep log showed no failures at all.
    # shellcheck disable=SC2086
    # Redirected to a file rather than piped: in a pipeline `if !` tests the LAST command's
    # status, so `$PY ... | tail` would report tail's success and hide the very failure this
    # is here to catch.
    local log="dist/data_value/runs/$lang-$pivot/$name/recipe.log"
    mkdir -p "$(dirname "$log")"
    if ! $PY train --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                   --direction to_pivot $flags > "$log" 2>&1; then
      echo "[FAILED recipe train] $lang-$pivot/$name $flags"
      grep -E "Error|error:|Traceback" "$log" | tail -3
      continue
    fi
    # shellcheck disable=SC2086
    if ! $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                      --direction to_pivot $flags; then
      echo "[FAILED recipe eval] $lang-$pivot/$name $flags"
      continue
    fi
  done
}

# One run at an explicit set of flags. `recipe` above sweeps a fixed set of three; this is
# for blocks that vary one knob at a time and need to name it.
recipe_run () {
  local lang="$1" pivot="$2" name="$3" flags="$4"
  if [ ! -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ]; then
    echo "[skip] $lang-$pivot/$name not prepared"; return 0
  fi
  echo "=== $(date -u +%H:%M:%S) $lang-$pivot/$name $flags"
  DISPATCHED=$((DISPATCHED+1))
  local log="dist/data_value/runs/$lang-$pivot/$name/recipe_run.log"
  mkdir -p "$(dirname "$log")"
  # shellcheck disable=SC2086
  if ! $PY train --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                 --direction to_pivot $flags > "$log" 2>&1; then
    echo "[FAILED train] $lang-$pivot/$name $flags"
    grep -E "Error|error:|Traceback" "$log" | tail -3
    return 0
  fi
  # shellcheck disable=SC2086
  if ! $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                    --direction to_pivot $flags; then
    echo "[FAILED eval] $lang-$pivot/$name $flags"
    return 0
  fi
}

block_8 () {
  recipe glk en ours
  recipe bar en ours
  recipe glk en human
  recipe bar en lin_blind
}

# -------------------------------------------------------------------- 9. FineTranslations
#
# Lin et al. is the method-matched rival; FineTranslations is the one a practitioner will
# actually find, since it covers 500+ languages including these. English pivot only -- every
# FineTranslations pair is against English, so there is no glk-fa side to it.
#
# Only the cleaned form is run. The FineWeb2 paper discusses its Gilaki data not being clean
# and names GlotLID v4 and the GlotLID wordlists as the remedy, so filtering with GlotLID v4
# is how its authors would have it used, not a correction imposed from outside. Running the
# raw config alongside would test their language identification rather than their translations.
block_9 () {
  for name in finetrans_clean ours_matched_finetrans ours_plus_finetrans; do
    for d in to_pivot from_pivot; do
      arm glk en "$name" "$d"
      arm bar en "$name" "$d"
    done
  done
}

# ------------------------------------------------------------------------ 10. Training unit
#
# Every arm above trains on loose sentence pairs, which throws away the one thing this dataset
# has that its rivals do not -- 87,756 aligned documents and 441,836 paragraphs. The published
# evidence is split: paragraph-level fine-tuning of NLLB beat sentence-level by ~0.9 chrF++ on
# Karelian/Livvi/Ludian/Veps, while other work finds document-level worse and blames the
# scarcity of document-level parallel data. That objection is the one this dataset answers, so
# the question is worth settling rather than assuming.
#
# Four units. paragraph uses the article's own boundaries, read from the sep field rather than
# guessed. document is the whole article. mixed is sentences and paragraphs together, which is
# how the one documented non-convergence of pure document-level training was repaired. multi is
# every granularity at once: sliding merges of width 2..window inside each paragraph, plus
# paragraphs and documents, capped at four times the sentence count and filtered for merges
# whose two sides differ in length by more than 3x -- the signature of a one-to-many alignment
# gone wrong rather than a legitimate expansion.
#
# Run on ours and on the closest rival, so a unit effect can be told apart from a data effect:
# if paragraphs help ours and not lin_blind, that is about our documents. Note that a corpus
# with no document structure falls back to random windows, so for PARME and OPUS the paragraph
# and document units are the same experiment and are reported as one.
unit_sweep () {
  local lang="$1" pivot="$2" name="$3"
  for u in paragraph document mixed multi; do
    local tag="$lang-$pivot/$name/$MODEL/to_pivot/unit_$u"
    if [ -f "dist/data_value/runs/$tag/scores.json" ]; then
      echo "[skip] $tag already scored"; continue
    fi
    echo "=== $(date -u +%H:%M:%S) $tag"
    $PY train    --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                 --direction to_pivot --unit "$u" || continue
    $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
                 --direction to_pivot --unit "$u" || continue
  done
}

block_10 () {
  unit_sweep glk en ours
  unit_sweep glk en human
  unit_sweep bar en ours
  unit_sweep bar en lin_blind
}

# -------------------------------------------------------------------------- 11. Unit x paired
#
# The unit ablation on the one pair where nothing else differs. Our paragraphs average 2.48
# sentences where her documents run to 31.8, so concatenation changes the two corpora by very
# different amounts; this is the only cell where that can be measured cleanly.
block_11 () {
  unit_sweep bar en paired_ours
}

# ------------------------------------------------------------------------ 12. The model ladder
#
# A data claim that holds for one architecture is not a data claim -- the Esperanto work
# compared rule-based, compact encoder-decoder, large encoder-decoder and a fine-tuned LLM for
# exactly this reason. If "ours beats the rival" survives a 76.9M Marian, a 1.3B NLLB and a
# LoRA-tuned decoder-only LLM, it is a property of the data. If it only holds at 600M, it is a
# property of that checkpoint.
#
# Marian needs an English pivot: Helsinki publishes no Persian pair, and a German pivot would
# need a German-to-German model for bar->de. Those combinations skip themselves.
# ------------------------------------------------- 21. Learning rate, per model in the ladder
#
# The ladder used to train every model at the stock 3 epochs and lr 3e-5, which block 18
# showed costs NLLB-600M between 6 and 9 chrF++. There is no reason to think one rate suits a
# 600M seq2seq, a 1.3B seq2seq, a 76.9M OPUS-MT model and a 4B LoRA adapter; the literature
# expects the opposite -- bigger dense models generally want a lower rate, LoRA adapters a
# much higher one. Running the ladder at a single rate would therefore not answer "does the
# data advantage survive a change of architecture". It would answer "does the data advantage
# survive a rate tuned for a different model", and a shrinking margin would be read as the
# former.
#
# So each model gets its own rate, probed on the cheapest discriminative pair we have
# (glk-en, 9,645 pairs) and on our arm and the rival's alike, exactly as block 18 did. The
# probe is small by design: four rates spanning two orders of magnitude, enough to find which
# decade the optimum lives in rather than to locate it precisely.
# Order matters twice over: block 21 probes rates in this order and block 12 runs the ladder
# one model at a time in it. marian and llm_lora come first because they are the two that
# actually change the architecture -- a 76.9M OPUS-MT encoder-decoder and a 4B decoder-only
# LLM with an adapter -- while nllb1b3 is another size of the model every result already
# uses. If the queue runs out, having finished two genuinely different architectures beats
# having three half-done.
LADDER_MODELS="marian llm_lora nllb1b3"
# Five rates, roughly half-decade spaced. 5e-4 is in the grid because it is where the 600M
# reference model actually peaked (23.22 on glk-en/ours against 22.82 at 3e-4 and 22.99 at
# 1e-3): a grid that brackets the known optimum without containing it would report a
# neighbour as best and understate every ladder model by however much the curve falls off
# between grid points. 3e-5 is kept as the rate every earlier result used, so each ladder
# model's sweep also shows what the old default cost it.
LADDER_RATES="3e-5 1e-4 3e-4 5e-4 1e-3"

# Staged rather than a grid. Stage one sweeps the learning rate, which block 18 showed is
# worth 6-9 chrF++ and dominates everything else. Stage two then varies the one hyperparameter
# that is specific to each architecture, at the rate that won stage one on dev -- coordinate
# descent, not a full cross-product, because a 4x2x3 grid of 4B-parameter runs is not worth
# the GPU time and the interaction between rate and the second knob is second-order.
#
# The second knob is chosen per architecture because the architectures differ in what is
# tunable at all:
#
#   marian     dropout. 76.9M parameters on 3-9k pairs is the regime where regularisation
#              should matter most, and it is the only ladder model small enough to overfit
#              quickly.
#   llm_lora   adapter rank. The capacity knob of the method itself, and the one that
#              interacts with the rate; alpha follows at 2r so the update scale is fixed.
#   nllb1b3    dropout, the same knob as the 600M it is being compared against.
LADDER_KNOB_marian="--dropout 0.3"
LADDER_KNOB_llm_lora="--lora-rank 64"
LADDER_KNOB_nllb1b3="--dropout 0.1"

block_21 () {
  local model lr flag name var knob recipe
  local base="--select-on chrf --patience 5 --epochs 12"
  for model in $LADDER_MODELS; do
    # llm_lora takes its rate from --lora-learning-rate and ignores --learning-rate. Using
    # the wrong flag here would train four identical adapters and file them under four
    # different rate names, which reads as "LoRA is insensitive to its learning rate".
    # Matched on the _lora suffix rather than on one model name, so adding a second
    # adapter arm (gemma_lora) cannot silently inherit --learning-rate and sweep a rate
    # the adapter path never reads.
    case "$model" in
      *_lora) flag="--lora-learning-rate" ;;
      *)      flag="--learning-rate" ;;
    esac
    echo "########## probe $model stage 1: rate  $(date -u +%FT%TZ)"
    for lr in $LADDER_RATES; do
      for name in ours human; do
        arm glk en "$name" to_pivot "$model" "$base $flag $lr"
      done
    done
    # Stage two rides on stage one's winner, read from dev. If nothing won, this still
    # measures the knob against the stock rate, which is a usable answer rather than a gap.
    resolve_ladder_recipes "$model"
    var="LADDER_RECIPE_$model"; recipe="${!var:-}"
    var="LADDER_KNOB_$model";   knob="${!var:-}"
    if [ -n "$knob" ]; then
      echo "########## probe $model stage 2: $knob on top of ${recipe:-baseline}"
      for name in ours human; do
        arm glk en "$name" to_pivot "$model" "${recipe:-$base} $knob"
      done
    fi
  done
}

# Each ladder model's rate, chosen on its own dev curves. Same selector and same dev-only
# rule as block 15 -- the test set is not reachable from here.
# The comparison point is the ladder's own first rung, not the program defaults. A ladder
# model has no run at 3 epochs with loss selection, so asking the selector to compare against
# "the defaults" found no reference at all and answered "nothing beat the baseline" -- while
# marian's test chrF++ was in fact climbing 14.98 -> 19.81 across the sweep. Naming the first
# rung explicitly (same epochs, same patience, stock rate) gives every later rung something
# real to beat.
LADDER_FIRST_RUNG="$(echo "$LADDER_RATES" | awk '{print $1}')"

# Recipes measured on dev and then pinned, for models whose sweep runs no longer exist on
# disk. llm_lora is here because its whole column was deleted (it had trained with
# --max-steps ignored and no early stopping), and deleting the column also deleted the
# glk-en/ours and glk-en/human runs the selector ranks rungs against. With nothing to rank,
# best_recipe.py correctly said "nothing beat the baseline" and returned an empty recipe --
# so the next runs silently used --lora-learning-rate 2e-4 instead of the 5e-4 measured on
# dev, and --patience 0. Pinning is honest here only because the number was measured: 5e-4
# won the glk-en ladder on dev chrF++ before the column was dropped.
LADDER_PINNED_llm_lora="--epochs 12.0 --lora-learning-rate 0.0005 --patience 5 --select-on chrf"

resolve_ladder_recipes () {
  local model refs chosen point pinned
  for model in ${1:-$LADDER_MODELS}; do
    pinned="LADDER_PINNED_$model"
    if [ -n "${!pinned:-}" ]; then
      eval "LADDER_RECIPE_$model=\"\${!pinned}\""
      echo "ladder recipe[$model]: pinned (measured on dev): ${!pinned}"
      continue
    fi
    refs="glk-en/ours glk-en/human"
    point="--baseline-kv patience=5 --baseline-kv epochs=12"
    case "$model" in
      *_lora) point="$point --baseline-kv lora_learning_rate=$LADDER_FIRST_RUNG" ;;
      *)      point="$point --baseline-kv learning_rate=$LADDER_FIRST_RUNG" ;;
    esac
    chosen="$(python3 scripts/best_recipe.py --work dist/data_value --explain \
                --model "$model" --baseline-select-on chrf --reference $refs $point 2>&1 \
                | tee /dev/stderr | tail -1)"
    case "$chosen" in
      --*) echo "ladder recipe[$model]: chosen on dev: $chosen" ;;
      *)   chosen=""
           echo "ladder recipe[$model]: nothing beat the baseline on dev, using baseline" ;;
    esac
    eval "LADDER_RECIPE_$model=\"\$chosen\""
  done
}

ladder () {
  local lang="$1" pivot="$2" name="$3" model="$4"
  local var="LADDER_RECIPE_$model" recipe
  recipe="${!var:-}"
  local d
  for d in to_pivot from_pivot; do
    arm "$lang" "$pivot" "$name" "$d" "$model" "$recipe"
  done
}

# ------------------------------------------- 22/23. five languages on every architecture
#
# Blocks 1-21 established, on glk and bar, that the mined corpus beats the available human
# and public data, and chose a learning rate per architecture. These two blocks take that
# across every language and pivot that was prepared, on every model, in both directions:
#
#   22  separate -- one model per language-pivot pair, the "normal" condition
#   23  together -- the pooled corpora (multipivot, then multilingual) scored per pair
#
# One shared optimisation budget: 12 epochs or 6,000 updates, whichever comes first. The
# budget exists because the pairs span 9.6k to 257k pairs and three model sizes; at fixed
# epochs alone, als would cost 27 GPU-hours per Qwen run and the table would never finish.
# Fixing updates instead makes every cell of the table the same amount of optimisation, which
# is also the fairer comparison -- block 19 measured that going from 1k to 105k pairs at a
# fixed step budget moves chrF++ by +0.18, so the budget is not what the data claim rests on.
# It is recorded in the run path as ms6000, so a capped run can never be confused with an
# uncapped one.
LADDER_BUDGET_STEPS=6000
# Above this many pairs, 12 epochs costs more than LADDER_BUDGET_STEPS updates, so the cap
# bites. Below it the cap would *extend* training instead of truncating it, which is the
# opposite of a budget: HuggingFace's max_steps overrides num_train_epochs outright rather
# than capping it, so --max-steps 6000 on a 4,089-pair arm trains about 48 epochs, not 12.
# Measured on this setup: roughly 31 pairs per update, so 6,000 updates is 12 epochs at
# ~15,500 pairs.
LADDER_BUDGET_FLOOR=15500

# "12 epochs or 6,000 updates, whichever comes first", decided per arm. Returns the flag for
# an arm large enough to need it and nothing at all for one that is not, so a small arm's run
# path says plainly that it ran 12 epochs rather than carrying an ms6000 segment it did not
# honour.
budget_for () {
  if [ "$(arm_pairs "$1" "$2")" -gt "$LADDER_BUDGET_FLOOR" ]; then
    echo "--max-steps $LADDER_BUDGET_STEPS"
  fi
}

# The strongest baseline that exists for each pair. als and frr have almost no public prose
# (4-123 pairs), so their "baseline" is effectively a zero-shot model; the block says so
# rather than letting those margins read like the glk and bar ones.
RIVAL_glk_en="human"
RIVAL_glk_fa="human"
RIVAL_mzn_en="human"
RIVAL_mzn_fa="human"
RIVAL_bar_en="lin_blind"
RIVAL_bar_de="public_prose"
RIVAL_als_en="public_prose"
RIVAL_als_de="public_prose"
RIVAL_frr_en="public_prose"
RIVAL_frr_de="public_prose"

FIVE_PAIRS="glk-en glk-fa bar-en bar-de mzn-en mzn-fa frr-en frr-de als-en als-de"

five_language_sweep () {
  local arms="$1" label="$2"
  local model pair lang pivot var recipe rival name d
  for model in $LADDER_MODELS; do
    resolve_ladder_recipes "$model"
    var="LADDER_RECIPE_$model"; recipe="${!var:-}"
    echo "########## $label on $model  recipe:${recipe:-baseline} (max $LADDER_BUDGET_STEPS updates above $LADDER_BUDGET_FLOOR pairs)  $(date -u +%FT%TZ)"
    for pair in $FIVE_PAIRS; do
      lang="${pair%%-*}"; pivot="${pair##*-}"
      # Marian is bilingual per pair and Helsinki publishes no Persian model at all, so the
      # German and Persian pivots have no checkpoint to start from. Skipped here rather than
      # dispatched: the training script refuses them correctly, but that refusal is a
      # non-zero exit and would fill the log with twenty entries that read like failures.
      if [ "$model" = "marian" ] && [ "$pivot" != "en" ]; then
        echo "[skip] $pair/$model has no checkpoint for the $pivot pivot"
        continue
      fi
      var="RIVAL_${lang}_${pivot}"; rival="${!var}"
      for name in $arms; do
        [ "$name" = "RIVAL" ] && name="$rival"
        case "$name" in
          public_prose) echo "[weak baseline] $pair/$name is tiny; its margin is closer to "\
                             "zero-shot than to a trained baseline" ;;
        esac
        for d in to_pivot from_pivot; do
          arm "$lang" "$pivot" "$name" "$d" "$model" \
              "$recipe $(budget_for "$lang-$pivot" "$name")"
        done
      done
    done
  done
}

block_22 () { five_language_sweep "ours RIVAL" "five languages, separate"; }

block_23 () { five_language_sweep "ours_multipivot ours_multilingual" "five languages, pooled"; }

# ------------------------------------------ 24. against every gathered baseline, by corpus
#
# The published baseline release is not one baseline. For these five languages it is six
# corpora that behave nothing alike: 174k LLM translations (FineTranslations), 59k
# automatically mined pairs (WikiMatrix), 36k entity lists (XLEnt), 10k UI strings
# (translatewiki), 8k mined Wikipedia pairs (wikimedia) and 152 Tatoeba sentences. The
# existing `public` and `public_prose` arms average over them, which answers "better than
# what exists" but never names the rival. This block trains each corpus on its own, plus the
# union, plus ours sampled to each one's size -- so every claim is "better than X at X's
# size", with X named.
#
# Every arm here is scored at the same recipe and the same budget as block 22, because the
# comparison that matters is between corpora, not between decoding settings. That is not a
# hypothetical concern: the FineTranslations arm currently appears to beat ours on bar->en,
# 57.12 against 48.11, but those two numbers come from different variants (unit_mixed with a
# 0.8 length penalty against sentence units with none), so as printed they are not a
# comparison at all.
#
# Models in priority order. nllb600m first: every existing number in the study is nllb600m,
# so this is the row that makes the new arms comparable to the work already done.
BASELINE_MODELS="${BASELINE_MODELS:-nllb600m marian nllb1b3 llm_lora}"
BASELINE_MIN_PAIRS="${BASELINE_MIN_PAIRS:-1000}"

# Training pairs in one prepared arm, 0 if it does not exist.
arm_pairs () {
  python3 - "$1" "$2" <<'PYTHON'
import json, sys
from pathlib import Path
path = Path("dist/data_value/prepare_manifest.json")
arms = json.loads(path.read_text())["arms"] if path.exists() else {}
print((arms.get(f"{sys.argv[1]}/{sys.argv[2]}", {}).get("train") or 0))
PYTHON
}

BASELINE_ARMS="baseline_all baseline_finetranslations baseline_wikimatrix baseline_xlent \
               baseline_translatewiki baseline_wikimedia baseline_tatoeba"

block_24 () {
  local model pair lang pivot name var recipe d
  for model in $BASELINE_MODELS; do
    recipe=""
    case " $LADDER_MODELS " in
      *" $model "*) resolve_ladder_recipes "$model"
                    var="LADDER_RECIPE_$model"; recipe="${!var:-}" ;;
      *)            resolve_recipe; recipe="$BEST_RECIPE" ;;
    esac
    echo "########## gathered baselines on $model  recipe:${recipe:-baseline} (max $LADDER_BUDGET_STEPS updates above $LADDER_BUDGET_FLOOR pairs)  $(date -u +%FT%TZ)"
    for pair in $FIVE_PAIRS; do
      lang="${pair%%-*}"; pivot="${pair##*-}"
      if [ "$model" = "marian" ] && [ "$pivot" != "en" ]; then
        echo "[skip] $pair/$model has no checkpoint for the $pivot pivot"
        continue
      fi
      for name in $BASELINE_ARMS; do
        # A floor, because the gathered baseline is wildly uneven: als-de holds 32 pairs,
        # frr-de 123, glk-en's wikimedia share 82, Tatoeba 2 to 19 per pair. Training on 32
        # pairs measures the pretrained model, not the corpus, and at four models and two
        # directions those cells alone were 440 of 520 dispatched runs. They are reported as
        # "too small to train on", which is the honest finding, rather than trained.
        if [ "$(arm_pairs "$lang-$pivot" "$name")" -lt "$BASELINE_MIN_PAIRS" ]; then
          echo "[skip] $lang-$pivot/$name under $BASELINE_MIN_PAIRS pairs"
          continue
        fi
        for d in to_pivot from_pivot; do
          arm "$lang" "$pivot" "$name" "$d" "$model" \
              "$recipe $(budget_for "$lang-$pivot" "$name")"
          arm "$lang" "$pivot" "ours_matched_$name" "$d" "$model" \
              "$recipe $(budget_for "$lang-$pivot" "ours_matched_$name")"
        done
      done
    done
  done
}

# ------------------------------------------------------- 25. the paper table, one budget
#
# Everything the paper needs, and nothing else, inside a 2-3 day wall-clock budget.
#
# Scope, fixed by what the paper has to show -- that this data is useful and better:
#   * all ten language-pivot pairs
#   * all four models
#   * every baseline that has at least 1,000 pairs, trained complete
#   * ours trained complete, and ours sampled to each rival's size (the matched claim)
#   * three conditions and no others: one direction, one bidirectional model, multipivot
#
# Cut, deliberately:
#   * the cross-language pooled arm (one model holding every language at once). It answers
#     a different question and costs as much as everything else here.
#   * from_pivot as a separate per-arm run. The bidirectional condition covers that ground
#     with one model instead of two.
#   * the scale curves, the unit sweep and the rate sweeps. All already measured; re-running
#     them at a new budget would buy nothing the paper prints.
#
# PAPER_BUDGET is the whole reason this fits. Every run in every table gets the same number
# of optimiser updates, so no cell of the matrix is better trained than another, and the
# comparison between corpora is not a comparison of compute. At 3,000 updates a 7,750-pair
# arm sees its full 12 epochs; bar-en's 105k arms see 0.9 epochs and als's 255k arms 0.36.
# That is the trade the deadline buys: lower absolute scores than the 12-epoch runs already
# measured for nllb600m, in exchange for a complete and internally fair matrix.
#
# The fully-trained nllb600m numbers already on disk (block 15, 12 epochs, no cap) are kept
# as the paper's single "trained to convergence" reference table. They cost nothing more.
PAPER_BUDGET="--max-steps 3000"
# Per-model memory split, applied on top of the recipe. Effective batch stays 64
# everywhere (batch x accumulation), so these change what fits, not what is measured.
# 4x16 stopped the OOMs but cost 2.5x in wall clock: 16 micro-batches per update put a
# 1.3B run at 95 minutes instead of ~35, which projects the 1.3B pass alone at 50 hours.
# 8x8 measured 76 GB -> ~105 GB for three concurrent streams, so it keeps 38 GB of headroom
# on the 143.8 GB card while halving the micro-batch count. Effective batch is still 64.
PAPER_MEM_nllb1b3="--batch-size 8 --accumulation 8"
PAPER_MODELS="${PAPER_MODELS:-nllb600m marian nllb1b3 llm_lora}"
# Streams are split by language pair, not by model. Splitting by model put all 88 Qwen runs
# behind one stream: at a measured 88 minutes a run that stream alone was 129 hours, and
# since the streams run in parallel the slowest one sets the finish date -- 5.4 days, while
# the other two idled. Under a fixed update budget every run of a given model costs the same
# regardless of corpus size, so the work divides cleanly by pair.
PAPER_PAIRS="${PAPER_PAIRS:-$FIVE_PAIRS}"
# 900 rather than 1000: glk-en translatewiki survives contamination filtering at 982 pairs,
# and excluding a real competitor by eighteen pairs is a threshold artefact that would be
# fair to challenge in review. Nothing else in the corpus sits between 900 and 1,000, so
# this admits exactly that one arm; the next candidate down is frr-de public_prose at 123.
PAPER_MIN_PAIRS=900

RIVAL_MATCHED_human="ours_matched_human"
RIVAL_MATCHED_lin_blind="ours_matched_lin"
RIVAL_MATCHED_public_prose="ours_matched_public"

# Every arm in one pair's comparison: ours complete, the rival complete, ours at the rival's
# size, then the same for each gathered baseline corpus.
paper_arms () {
  local pair="$1" lang="${1%%-*}" pivot="${1##*-}" var rival matched out b
  out="ours"
  var="RIVAL_${lang}_${pivot}"; rival="${!var}"
  if [ "$(arm_pairs "$pair" "$rival")" -ge "$PAPER_MIN_PAIRS" ]; then
    var="RIVAL_MATCHED_$rival"; matched="${!var}"
    out="$out $rival $matched"
  fi
  for b in $BASELINE_ARMS; do
    [ "$b" = "baseline_tatoeba" ] && continue
    if [ "$(arm_pairs "$pair" "$b")" -ge "$PAPER_MIN_PAIRS" ]; then
      out="$out $b ours_matched_$b"
    fi
  done
  echo "$out"
}

block_25 () {
  local model pair lang pivot var recipe name arms
  for model in $PAPER_MODELS; do
    case " $LADDER_MODELS " in
      *" $model "*) resolve_ladder_recipes "$model"
                    var="LADDER_RECIPE_$model"; recipe="${!var:-}" ;;
      *)            resolve_recipe; recipe="$BEST_RECIPE" ;;
    esac
    # Three streams share one GPU. At the stock 16x4 the 1.3B model OOMs when all
    # three happen to be on it at once; 4x16 is the same effective batch of 64 on a
    # quarter of the activation memory, so the recipe is unchanged by this.
    var="PAPER_MEM_$model"; recipe="$recipe ${!var:-}"
    echo "########## paper table on $model  recipe:${recipe:-baseline} $PAPER_BUDGET  $(date -u +%FT%TZ)"
    for pair in $PAPER_PAIRS; do
      lang="${pair%%-*}"; pivot="${pair##*-}"
      if [ "$model" = "marian" ] && [ "$pivot" != "en" ]; then
        echo "[skip] $pair/$model has no checkpoint for the $pivot pivot"
        continue
      fi
      arms="$(paper_arms "$pair")"
      # 1. one direction, every arm
      for name in $arms; do
        arm "$lang" "$pivot" "$name" to_pivot "$model" "$recipe $PAPER_BUDGET"
      done
      # 2. one model trained both ways, for ours and the rival it is judged against
      var="RIVAL_${lang}_${pivot}"
      for name in ours "${!var}"; do
        [ "$(arm_pairs "$pair" "$name")" -ge "$PAPER_MIN_PAIRS" ] || continue
        arm "$lang" "$pivot" "$name" both "$model" "$recipe $PAPER_BUDGET"
      done
      # 3. ours pooled across this language's pivots, scored on this pair
      arm "$lang" "$pivot" ours_multipivot to_pivot "$model" "$recipe $PAPER_BUDGET"
    done
  done
}

block_12 () {
  local model name
  for model in $LADDER_MODELS; do
    # Resolved per model, immediately before its arms, rather than once for all three at
    # block start. The ladder spends about two hours per model, so a probe still finishing
    # when the block opens -- the rank-64 re-run at Qwen's winning rate, for instance -- is
    # measured in time to be used, instead of being read a moment too early and ignored.
    resolve_ladder_recipes "$model"
    echo "########## ladder model $model  $(date -u +%FT%TZ)"
    for name in human ours ours_matched_human ours_plus_human; do
      ladder glk en "$name" "$model"
    done
    for name in lin_blind ours ours_matched_lin public_prose; do
      ladder bar en "$name" "$model"
    done
  done
}

# ------------------------------------------------------------------- 13. Bavarian via German
#
# bar-de had 13 arms prepared and not one score. The cause was not the queue: stage_prepare
# reinitialised the manifest's arm map, so a later `--languages glk` prepare deleted every bar
# entry, and stage_train -- which validates --arm against that manifest -- then refused arms
# whose files were sitting on disk the whole time. The reindex below rebuilds those entries
# from the files rather than regenerating them, because 85 scored runs are tied to the exact
# bytes of the current train/dev/test splits.
#
# German is the more interesting pivot for Bavarian than English: it is the closest
# high-resource relative, so this is the case where a pivot is nearly the same language.
block_13 () {
  $PY prepare --languages bar --reindex || return 0
  for d in to_pivot from_pivot; do
    floor bar de "$d"
    arm bar de ours             "$d"
    arm bar de public           "$d"
    arm bar de public_prose     "$d"
    arm bar de ours_plus_public "$d"
  done
}

# ------------------------------------------------------------------- 16. Pooled training
#
# Three measurements say more aligned pairs are not the lever any more:
#
#   * the scale curve is flat -- bar->en is 38.75 at 5,000 pairs and 39.02 at 105,419, so a
#     21x increase bought +0.27 chrF++;
#   * tokenizer fertility is 2.03 tokens/word for bar and 2.32 for glk, 1.36x and 1.56x
#     English. Mild. A genuinely unsupported script runs 4-6x, so the vocabulary is not the
#     bottleneck and extending it would not pay;
#   * the gap is on the generation side: en->bar 29.02 against bar->en 39.10, en->glk 9.90
#     against glk->en 15.60.
#
# So the model needs more exposure to these languages, not more pairs of this kind. Pooling
# is the only form of that which requires no new data: the same rows, regrouped.
#
# It is also the one comparison this corpus can make and no rival can. PARME covers two
# languages but publishes no multilingual system; Lin et al. is Bavarian alone;
# FineTranslations has no document structure and is evaluated per language. We have five
# languages over two shared pivots.
#
# Each row carries its own language and pivot, and training sets NLLB's tags per example --
# without that the pooled rows would be fed under the run's default tag, which is worse than
# not pooling.
# Dispatched twice. The first pass builds the cross-pivot arms, which only need glk and bar
# and so are available immediately. The cross-language arms need mzn, als and frr, which
# block 14 prepares later -- so the second pass, after 14, is the one that can build them.
# Both passes are idempotent: the prepare only writes pooled arms, and arm() skips anything
# already scored.
block_16 () {
  if ! $PY prepare --pooled-only --languages glk bar mzn als frr; then
    echo "FATAL: pooled prepare failed" >&2
    return 1
  fi
  for d in to_pivot from_pivot; do
    for pair in "glk en" "glk fa" "bar en" "bar de" "mzn en" "mzn fa" \
                "als en" "als de" "frr en" "frr de"; do
      set -- $pair
      arm "$1" "$2" ours_multipivot   "$d"
      arm "$1" "$2" ours_multilingual "$d"
    done
  done
}

# ------------------------------------------------------------------ 17. Back-translation
#
# The one intervention aimed squarely at the measured weakness. Generating the low-resource
# language is where the gap is -- en->bar 29.02 against bar->en 39.10, en->glk 9.90 against
# glk->en 15.60 -- and more aligned pairs no longer move it: bar->en is 38.75 at 5,000 pairs
# and 39.02 at 105,419.
#
# It fits this setup unusually well. Back-translation needs a strong model in the OPPOSITE
# direction to manufacture the synthetic source, and into-pivot is exactly the direction we
# are good at. The target side is then real human Wikipedia text, which also answers the
# standing objection to the into-pivot arms, whose targets are model-written.
#
# Two arms per pair, because "the synthetic data helps" and "the synthetic data is any good"
# are different questions: bt_only is the diagnostic and is not expected to win; ours_plus_bt
# is what a practitioner would ship. from_pivot first -- that is the direction this exists
# for, and if it does not move there it will not move into the pivot either.
block_17 () {
  for pair in "glk en" "glk fa" "bar en" "bar de"; do
    set -- $pair
    local model_dir="dist/data_value/runs/$1-$2/ours/$MODEL/to_pivot/model"
    if [ ! -d "$model_dir" ]; then
      echo "[skip] $1-$2 back-translation: no trained to_pivot model to generate with"
      continue
    fi
    if [ ! -f "dist/data_value/arms/$1-$2/ours_plus_bt/train.jsonl" ]; then
      echo "=== $(date -u +%H:%M:%S) back-translating $1-$2"
      # Not `|| continue`: a failure here is a real problem worth seeing, and the stage
      # already refuses rather than writing a copying model's output.
      if ! $PY backtranslate --language "$1" --pivot "$2" --model "$MODEL" \
                             --bt-sentences 50000; then
        echo "FATAL: back-translation failed for $1-$2" >&2
        continue
      fi
    fi
    for d in from_pivot to_pivot; do
      arm "$1" "$2" bt_only      "$d"
      arm "$1" "$2" ours_plus_bt "$d"
    done
  done
}

# ------------------------------------------------------------------- 18. Learning rate
#
# Every run so far used 3e-5 with a 5% warmup ratio, on arms ranging from 1,000 pairs to
# 206,799 -- a 200x spread fine-tuned with one setting. Counting optimizer steps shows how
# uneven that is (effective batch 64, 3 epochs):
#
#     ours_scale_1000     1,000 pairs       48 steps, 2 warmup
#     glk-en/human        3,420 pairs      162 steps, 8 warmup
#     glk-en/ours         9,645 pairs      453 steps, 23 warmup
#     bar-en/ours       105,419 pairs    4,944 steps, 247 warmup
#
# 48 steps is barely a fine-tune, and 2 warmup steps is no warmup. Block 8 already showed
# what that costs: giving Gilaki 12 epochs instead of 3 was worth +0.88 chrF++ on both ours
# and PARME, which is the signature of a run that had not finished learning rather than of a
# better recipe.
#
# So the learning rate is swept where under-training bites hardest and runs are cheap --
# Gilaki, four rates -- and spot-checked on Bavarian at one higher rate to see whether the
# direction carries to an arm with 4,944 steps. All of it on top of the 12-epoch recipe, so
# this measures the rate rather than re-measuring the epoch count. The rival gets exactly
# the same treatment: a learning rate that suits our arm and not PARME's would otherwise be
# reported as better data.
#
# Extended once the first three rates came back monotone on glk-en/ours -- 15.33 at 1e-5,
# 17.34 at 3e-5, 19.69 at 1e-4, 22.82 at 3e-4. A curve that is still climbing at the edge of
# the swept range has not found its optimum, and 3e-4 being best is not a result, it is the
# boundary. So the range goes up to 1e-3, where a 256k-vocabulary seq2seq fine-tune should
# finally diverge, and the rival arms get the top rates too.
block_18 () {
  local recipe="--select-on chrf --patience 5 --epochs 12"
  for name in ours human; do
    for lr in 1e-5 1e-4 3e-4 5e-4 1e-3; do
      recipe_run glk en "$name" "$recipe --learning-rate $lr"
    done
    # A real warmup for a short run, at the rates most likely to need one: 48-453 steps
    # with a 5% ratio is 2-23 warmup steps, which at 3e-4 is essentially none.
    for lr in 3e-4 1e-3; do
      recipe_run glk en "$name" "$recipe --learning-rate $lr --warmup-steps 100"
    done
  done
  # Bavarian started with two points, on the reasoning that with 4,944 steps it was the arm
  # least likely to be under-trained, so the gain should shrink here. It did the opposite:
  # 39.27 at 3e-5, 42.43 at 1e-4, 47.88 at 3e-4, with BLEU 17.15 -> 24.22 and TER 68.61 ->
  # 59.86 moving with it and a length ratio of 1.031, so it is not degeneracy. The arm with
  # ten times the steps gains the most, which kills the premise, and 3e-4 was simply the
  # edge of its range. Extended to match Gilaki's.
  for name in ours lin_blind; do
    for lr in 1e-4 3e-4 5e-4 1e-3; do
      recipe_run bar en "$name" "$recipe --learning-rate $lr"
    done
  done
  # The size-matched arms, at the two rates that won. Without these the only comparison
  # available at the new rate is glk-en/ours (9,645 pairs) against glk-en/human (3,420),
  # which is a 2.8x data advantage reported as a margin. ours_matched_human and
  # ours_matched_lin hold volume fixed, and their rivals (human, lin_blind) already exist
  # at both rates, so these also unlock the paired significance test -- `ours` itself is
  # tested against public_prose, not against PARME, so an `ours` row can never produce the
  # size-matched verdict no matter how many rates it is run at.
  for lr in 3e-4 5e-4; do
    recipe_run glk en ours_matched_human "$recipe --learning-rate $lr"
    recipe_run glk fa ours_matched_human "$recipe --learning-rate $lr"
    recipe_run bar en ours_matched_lin   "$recipe --learning-rate $lr"
  done
}

# -------------------------------------------------------- 19. Scale, with steps held fixed
#
# The scale curve as run is confounded: bar->en reads 37.83 at 1,000 pairs and 39.02 at
# 105,419, but the first got 48 optimizer steps and the last 4,944. "More data stops paying"
# and "small arms were under-trained" both predict that shape, and the curve cannot tell
# them apart -- which matters, because the flat upper end was the evidence for saying more
# aligned data is no longer the lever.
#
# Fixing the step count separates them. Every point gets the same number of updates, so the
# only thing varying is how much distinct data those updates see.
block_19 () {
  for size in 1000 5000 20000 all; do
    for lang in glk bar; do
      recipe_run "$lang" en "ours_scale_$size" "--max-steps 1500 --select-on chrf --patience 5"
    done
  done
}

# --------------------------------------------------- 14. The three languages never yet run
#
# als (Alemannic, published as gsw), frr (North Frisian) and mzn (Mazanderani) are configured
# and have never been prepared. Two languages is an anecdote about two languages; the claim is
# about underserved languages as a class, and that needs the full set.
#
# mzn is the one that carries weight: it has PARME, so it is a second independent human-curated
# rival, and it shares Gilaki's Persian pivot. als and frr have no rival corpus at all, which
# makes them the honest test -- public OPUS data is the only thing to beat.
block_14 () {
  # Not `|| return 0`. A failed prepare here would silently skip sixty runs and three
  # languages, and the sweep would carry on to report completion -- the same swallowed
  # failure that has already produced two false SWEEP COMPLETEs in this project.
  if ! $PY prepare --languages als frr mzn; then
    echo "FATAL: prepare failed for als/frr/mzn; block 14 cannot run" >&2
    return 1
  fi
  for d in to_pivot from_pivot; do
    for pair in "mzn en" "mzn fa" "als en" "als de" "frr en" "frr de"; do
      set -- $pair
      floor "$1" "$2" "$d"
      arm "$1" "$2" ours               "$d"
      arm "$1" "$2" human              "$d"   # mzn only; the rest skip themselves
      arm "$1" "$2" ours_matched_human "$d"
      arm "$1" "$2" public             "$d"
      arm "$1" "$2" public_prose       "$d"
      arm "$1" "$2" ours_plus_public   "$d"
    done
  done
}

# --------------------------------------------------------------- 15. The best-policy pass
#
# One recipe over every language-pivot, so the headline table is a single consistent system
# rather than a per-language best-of. Only policies with a measured, significant win are in
# it, and each is applied to the rivals too -- a recipe gain handed to ours alone would be
# reported as a data gain.
#
#   --length-penalty 0.8   bar-en/ours: chrF++ 39.10 -> 39.15, TER 69.13 -> 67.20,
#                          BLEU 16.85 -> 17.26. Decoding only, so it costs nothing.
#   --unit mixed           glk-en/ours +0.25 chrF++ p=0.010; glk-en/human +0.35 p=0.002.
#                          Note it helps the rival slightly more, so it goes in as a
#                          training trick, not as evidence about our document structure.
#
# The recipe is resolved when this block starts, not when the sweep launches. Baking it in
# at launch would fix it to the empty string hours before block 8 has measured anything,
# and then eighty runs would use a recipe already known to be beaten.
#
# scripts/best_recipe.py chooses on the DEV curve and cannot read scores.json at all.
# Choosing a recipe by test chrF++ and then reporting test chrF++ is selection on the test
# set; it would inflate the headline number by the size of the search and leave no trace in
# the results table.
#
# Resolved PER LANGUAGE. One global recipe had to win on both glk-en/ours (9,645 pairs, 453
# optimizer steps) and bar-en/ours (105,419 pairs, 4,944 steps), and a learning rate is the
# one setting those two arms have no reason to agree on: block 18 reads glk-en/ours climbing
# monotonically to 22.82 at 3e-4, while a 10x longer schedule may well want less. With a
# single recipe and --min-arms 2, Gilaki preferring 3e-4 and Bavarian preferring 1e-4 means
# neither reaches two arms, nothing is adopted, and all eighty runs quietly use 3e-5 --
# discarding a 6.5 chrF++ effect without a word in the log. "Must win twice" is the right
# protection against noise; the language is the right unit to apply it at.
#
# What keeps this honest is not the choice of recipe but where it is applied: `best` passes
# the language's recipe to every arm of that language, ours and rivals alike. A rate tuned
# for our arm and withheld from PARME's would show up as better data.
# One recipe, for one model, applied to every arm of every language -- ours and every
# rival alike. An earlier version resolved it per language, on the reasoning that a
# 9,645-pair arm and a 105,419-pair arm have no reason to want the same learning rate. The
# measurements say otherwise, and they are worth recording because they are what justifies
# the simpler design:
#
#   condition                1e-5    3e-5    1e-4    3e-4    5e-4    1e-3
#   glk-en ours   (9.6k)    15.33   17.34   19.69   22.82   23.22   22.99
#   glk-en PARME  (3.4k)    14.67   16.11   16.65   19.46   19.67   19.31
#   bar-en ours   (105k)        -   39.27   42.43   47.88   48.11   45.17
#   bar-en Lin    (106k)        -   38.98   41.40   44.65   44.53   42.19
#
# 5e-4 has mean rank 1.25 and is within 0.5 chrF++ of the best rate on all four conditions;
# 3e-4 is within 0.5 on all four as well. Those conditions span a 31x range of corpus size
# and three separately built corpora, so there is no size or provenance interaction large
# enough to model. Choosing per language would be fitting four parameters where the data
# supports one, and -- worse for the argument the paper has to make -- it would mean our
# arms and the rivals' were trained under a rate selected from a narrower set of conditions.
#
# The reference set is therefore fixed and spans those conditions deliberately: the small
# and large ends of the corpus range, our data and two rivals built by other people. A rate
# that has to improve PARME's and Lin's dev curves as well as ours cannot be described as
# tuned for our data.
RECIPE_REFERENCES="glk-en/ours glk-en/human bar-en/ours bar-en/lin_blind"

resolve_recipe () {
  if [ -n "${BEST_RECIPE:-}" ]; then
    echo "recipe: fixed by the environment: $BEST_RECIPE"
    return 0
  fi
  echo "--- recipe references: $RECIPE_REFERENCES"
  # shellcheck disable=SC2086
  BEST_RECIPE="$(python3 scripts/best_recipe.py --work dist/data_value --explain \
                   --model "$MODEL" --baseline-select-on chrf --min-arms 3 \
                   --reference $RECIPE_REFERENCES 2>&1 | tee /dev/stderr | tail -1)"
  # tail -1 is the flags line; --explain wrote its ranking to stderr above it.
  # --min-arms 3 of 4: a rate adopted for every language in the paper should not rest on
  # two dev curves, and requiring all four would let one noisy arm veto a real effect.
  case "$BEST_RECIPE" in
    --*) echo "recipe: chosen on dev: $BEST_RECIPE" ;;
    *)   BEST_RECIPE=""
         echo "recipe: nothing beat the baseline on dev, using baseline" ;;
  esac
}
# ------------------------------------------- 20. Dev-chrF baselines for the recipe selector
#
# The comparison point for every recipe, measured in the currency the recipes are actually
# about. The default recipe selects checkpoints on dev loss and therefore never generates on
# dev, so it has no dev chrF++ -- which left the selector ranking chrF-selected recipes by
# their loss, the one quantity they are designed to stop minimising. It gave a wrong-signed
# answer immediately: the 12-epoch recipe read -0.015 dev loss on bar-en/lin_blind while that
# arm's test chrF++ rose 38.95 -> 38.98.
#
# `--select-on chrf` at the stock 3 epochs and patience 0 is the same training run as the
# default: same rate, same schedule, same trajectory. Only the final checkpoint choice and
# dev generation differ. So this is not a new recipe, it is the existing baseline measured on
# dev chrF++, and it is what lets block 15 adopt a recipe on the metric being reported.
# Exactly the four reference arms the recipe is chosen on -- not every arm in the project.
# An earlier version walked five languages and 28 arms, which was 24 runs of baseline nobody
# compares anything against. The comparison point only has to exist for the arms the
# selector actually reads.
block_20 () {
  local ref pair name
  for ref in $RECIPE_REFERENCES; do
    pair="${ref%%/*}"; name="${ref##*/}"
    recipe_run "${pair%%-*}" "${pair#*-}" "$name" "--select-on chrf"
  done
}

best () {
  local lang="$1" pivot="$2" name="$3" d="$4"
  local tag="$lang-$pivot/$name/$MODEL/$d/unit_mixed"
  local recipe="${BEST_RECIPE:-}"
  if [ ! -f "dist/data_value/arms/$lang-$pivot/$name/train.jsonl" ]; then
    echo "[skip] $lang-$pivot/$name not prepared"; return 0
  fi
  # With a recipe set the run lands in its own variant directory, so this check cannot see
  # it; train and evaluate each skip on their own completion markers instead, which is what
  # keeps the block restartable across the ~5 hours it takes.
  if [ -f "dist/data_value/runs/$tag/scores.json" ] && [ -z "$recipe" ]; then
    echo "[skip] $tag already scored"; return 0
  fi
  echo "=== $(date -u +%H:%M:%S) best $tag ${recipe:+recipe:$recipe}"
  DISPATCHED=$((DISPATCHED+1))
  # shellcheck disable=SC2086
  $PY train    --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
               --direction "$d" --unit mixed $recipe || return 0
  # shellcheck disable=SC2086
  $PY evaluate --language "$lang" --pivot "$pivot" --arm "$name" --model "$MODEL" \
               --direction "$d" --unit mixed --length-penalty 0.8 $recipe || return 0
}

# Narrowed from ten language-pivot pairs to the five that carry a head-to-head claim.
# als-en, als-de, frr-en and frr-de have 4, 32, 6 and 123 public sentence pairs to compare
# against: a margin there is arithmetic, not evidence, and those languages' real result --
# the gain over the untrained model -- does not need this recipe to be reportable. bar-de's
# rival is public_prose rather than a human corpus, and it is the one pair with no native
# dev split. Dropping the five of them takes this block from 86 runs to roughly 45 without
# losing a single claim the paper makes. They keep their stock-recipe numbers.
block_15 () {
  resolve_recipe
  for d in to_pivot from_pivot; do
    for pair in "glk en" "glk fa" "bar en" "mzn en" "mzn fa"; do
      set -- $pair
      for name in ours human ours_matched_human lin_blind ours_matched_lin \
                  public_prose ours_plus_public finetrans_clean; do
        best "$1" "$2" "$name" "$d"
      done
    done
  done
}

# -------------------------------------------------------------------------------- dispatch
#
# 12 sits after 13-15. The ladder asks whether a result survives a change of architecture,
# which is a narrower question than whether it holds in five languages instead of two, and it
# costs six hours against their one.
# Block 26: learning-rate sweep for a newly added adapter arm, by default gemma_lora.
#
# Separate from the block-12 ladder so it can run while block 25 is still working, and so a
# second adapter model does not re-run the rungs already measured for llm_lora. Same shape
# as the ladder's stage 1: both glk-en reference arms at every rung, selected on dev chrF++
# by scripts/best_recipe.py, which never opens scores.json.
#
# Rungs bracket what the WMT26 systems actually used on this checkpoint rather than reusing
# the ladder's range. Jon et al. (CUNI-AR, WMT26) fine-tuned Gemma-4-12B-it and -31B-it with
# (Q)LoRA over lr in {2e-5, 6.36e-5, 1e-4} and rank in {8, 32, 64, 128} with alpha = 2r --
# an order of magnitude below the 5e-4 that won our Qwen3-4B ladder, which is the expected
# direction for a model three times the size. Sweeping 3e-5..5e-4 would have put three of
# four rungs above everything reported for this model and likely returned a diverged run as
# the "best" rate. 1e-3 is dropped for the same reason; each rung costs about three hours.
SWEEP_MODEL="${SWEEP_MODEL:-gemma_lora}"
SWEEP_RATES="${SWEEP_RATES:-1e-5 3e-5 1e-4 3e-4}"
SWEEP_BUDGET="${SWEEP_BUDGET:---max-steps 3000}"

block_26 () {
  local lr name flag base
  # No --select-on chrf. The adapter trainer checkpoints on eval_loss -- chrF++ for a
  # decoder-only model needs a generation pass -- so asking for chrF here only put "sel-chrf"
  # in the run path and "chrf" in training_complete.json for a selection that never ran, and
  # then stopped the ranking command below from matching its own runs.
  #
  # --gradient-checkpointing is what makes three 12B streams fit. Measured on the card: a
  # bf16 Qwen3-4B process is 25.3 GB, and Gemma-4-12B is 23.9 GB of weights plus about twice
  # Qwen's activations (48 layers x 3840 hidden against 36 x 2560), so roughly 58 GB -- two
  # fit in 143.8 GB, three do not. Recomputing activations brings it near 35 GB. Gradients
  # are unchanged, so the arm stays comparable to the bf16 Qwen column; 4-bit quantisation
  # would have bought the same room at the cost of that comparability.
  #
  # --batch-size 32 --accumulation 2 and --group-by-length both come from
  # scripts/gemma_speed_probe.py, measured on this card against glk-en/ours:
  #
  #   sdpa ckpt mb=4  3.90 passes/s  27.5 GB  1.7 h per 3000-update run   <- what this was
  #   sdpa ckpt mb=8  2.93 passes/s  32.0 GB  1.1 h per 3000-update run
  #
  # The adapter path derives its micro-batch as --batch-size // 4 and its accumulation as
  # --accumulation * 2, so 32 and 2 give micro-batch 8 over 4 accumulation steps: the same
  # 32 examples per update in half as many passes, which is why no eb segment appears in the
  # path. Grouping adds the rest: at micro-batch 8 random order left only 54.3% of the
  # padded tokens as real content against 99.3% grouped, worth about 45% of the compute on
  # a median-72-token corpus with a 512-token tail.
  #
  # flex_attention was measured too and does not run on this GPU at all -- triton wants 263
  # KB of shared memory against a 232 KB hardware limit -- so sdpa, which is already the
  # default on transformers 5.14.1, is the only attention available. There is no win there.
  #
  # Grouping is used here and nowhere else on purpose. Block 26 only picks a learning rate,
  # so a change to batch composition cannot bias what it decides as long as every rung gets
  # it. A Gemma *paper* column is a different question -- the Qwen column trained in random
  # order, and grouping both would be the condition for comparing them -- and that decision
  # is deliberately not made here.
  base="--gradient-checkpointing --group-by-length --batch-size 32 --accumulation 2 \
        --patience 5 --epochs 12 $SWEEP_BUDGET"
  case "$SWEEP_MODEL" in
    *_lora) flag="--lora-learning-rate" ;;
    *)      flag="--learning-rate" ;;
  esac
  echo "########## block 26 rate sweep for $SWEEP_MODEL over $SWEEP_RATES  $(date -u +%FT%TZ)"
  for lr in $SWEEP_RATES; do
    for name in ours human; do
      arm glk en "$name" to_pivot "$SWEEP_MODEL" "$base $flag $lr"
    done
  done
  echo "########## block 26 done; rank the rungs with:"
  echo "  python3 scripts/best_recipe.py --work dist/data_value --explain --model $SWEEP_MODEL \\"
  echo "    --reference glk-en/ours glk-en/human \\"
  # learning_rate as well as lora_learning_rate. The adapter path records its rate under
  # both names, so a comparison point that overrides only the lora one still carries the
  # 3e-5 default in learning_rate, matches no run, and prints "comparison point has no
  # runs; falling back to the default baseline" followed by no ranking at all. That is what
  # happened on the first Gemma sweep: eight runs on disk and an empty ranking.txt.
  # max_steps is deliberately NOT overridden -- it is absent from training_complete.json,
  # so every run hashes with the baseline's 0 and naming it here breaks the match instead.
  echo "    --baseline-kv patience=5 --baseline-kv epochs=12 \\"
  echo "    --baseline-kv learning_rate=$(echo "$SWEEP_RATES" | awk '{print $1}') \\"
  echo "    --baseline-kv lora_learning_rate=$(echo "$SWEEP_RATES" | awk '{print $1}')"
}

# Block 27: what is FineTranslations' lead actually made of?
#
# It beats our corpus at matched size in all nine model-by-pair cells, with zero test
# contamination, so the lead is real. But it is LLM-translated web text and ours is mined
# Wikipedia, so "better translations" and "wider domain" are confounded in that comparison.
# Its crawl includes the languages' own Wikipedias -- bar.wikipedia.org runs right through the
# Bavarian half -- so the two can be separated rather than argued about:
#
#   finetrans_wiki     vs ours_matched_finetrans_wiki      same domain, same size
#   finetrans_nonwiki  vs ours_matched_finetrans_nonwiki   the domain-breadth half
#
# If it still wins on the Wikipedia half, the lead is translation quality and we should say so.
# If it wins only on the other half, the lead is domain and the Wikipedia half is the fair
# comparison. Either answer is publishable; the confounded number is not.
#
# English pivot only, because that is all FineTranslations covers.
FT_MODELS="${FT_MODELS:-nllb1b3}"
FT_PAIRS="${FT_PAIRS:-bar-en als-en glk-en}"
# Below the paper table's 900, on request: run all three pairs. glk-en's Wikipedia half is
# only 560 pairs -- its FineTranslations crawl is led by v6rg.com, not glk.wikipedia.org --
# and the paper floor exists to stop a baseline being excluded by a threshold artefact, which
# is not what is being decided here. The comparison stays internally fair because
# ours_matched_finetrans_wiki is cut to the same 560, so both sides are equally small; what
# suffers is precision, not fairness, and the glk-en row has to be read as indicative. 100
# rather than 0 so a genuinely empty or one-document arm is still skipped instead of training
# on nothing.
FT_MIN_PAIRS="${FT_MIN_PAIRS:-100}"

block_27 () {
  local model pair lang pivot recipe var name pairs
  echo "########## block 27 FineTranslations domain split: $FT_MODELS on $FT_PAIRS  $(date -u +%FT%TZ)"
  for model in $FT_MODELS; do
    case " $LADDER_MODELS " in
      *" $model "*) resolve_ladder_recipes "$model"
                    var="LADDER_RECIPE_$model"; recipe="${!var:-}" ;;
      *)            resolve_recipe; recipe="$BEST_RECIPE" ;;
    esac
    var="PAPER_MEM_$model"; recipe="$recipe ${!var:-}"
    for pair in $FT_PAIRS; do
      lang="${pair%%-*}"; pivot="${pair##*-}"
      for name in finetrans_wiki ours_matched_finetrans_wiki \
                  finetrans_nonwiki ours_matched_finetrans_nonwiki; do
        # Sizes are echoed for every arm, not only the skipped ones, because the glk-en
        # rows are built on 560 pairs against als-en's 37,168 and bar-en's 16,660 -- a reader
        # of the table needs that in front of them.
        pairs="$(arm_pairs "$pair" "$name")"
        if [ "$pairs" -lt "$FT_MIN_PAIRS" ]; then
          echo "[skip] $pair/$name has $pairs pairs, below FT_MIN_PAIRS=$FT_MIN_PAIRS"
          continue
        fi
        echo "[size] $pair/$name $pairs pairs"
        arm "$lang" "$pivot" "$name" to_pivot "$model" "$recipe $PAPER_BUDGET"
      done
    done
  done
}

# Block 28: how much of the adapter arm's deficit is the effective batch?
#
# The paper budget is 3,000 updates for every model, but the adapter path quarters the
# micro-batch and doubles accumulation for memory, so "the same budget" is 64 examples per
# update on a seq2seq arm and 32 on the adapter -- 192,000 against 96,000 examples seen. The
# adapter column currently sits 4.4 to 5.1 chrF++ below NLLB-1.3B, which is reported as a
# result about the model class, and half the training data is a perfectly good alternative
# explanation for a gap that size.
#
# --batch-size 16 --accumulation 8 gives (16//4) x (8*2) = 64 on the adapter path: the same
# product as the seq2seq arms with the micro-batch unchanged, so memory is unchanged and only
# the number of micro-steps per update doubles. Runs therefore take about twice as long.
# run_label appends eb64, so these land beside the eb32 controls rather than overwriting them.
#
# Two pairs is enough to decide. The controls to read against are glk-en/ours 19.85 and
# bar-en/ours 47.24, against NLLB-1.3B's 24.92 and 51.61. If eb64 closes most of that, the
# column has to be redone at a matched product and the model-class claim is withdrawn; if it
# closes under a point, the claim stands and this is the evidence for it.
BATCH_PROBE_PAIRS="${BATCH_PROBE_PAIRS:-glk-en bar-en}"
BATCH_PROBE_MODEL="${BATCH_PROBE_MODEL:-llm_lora}"

block_28 () {
  local pair lang pivot recipe var
  var="LADDER_PINNED_$BATCH_PROBE_MODEL"; recipe="${!var:-}"
  echo "########## block 28 effective-batch probe for $BATCH_PROBE_MODEL  $(date -u +%FT%TZ)"
  echo "########## recipe:${recipe:-baseline} plus --batch-size 16 --accumulation 8 (product 64)"
  for pair in $BATCH_PROBE_PAIRS; do
    lang="${pair%%-*}"; pivot="${pair##*-}"
    arm "$lang" "$pivot" ours to_pivot "$BATCH_PROBE_MODEL" \
        "$recipe $PAPER_BUDGET --batch-size 16 --accumulation 8"
  done
}

# Block 29: FineTranslations cut to our *word* budget, not our pair count.
#
# Every "size-matched" FineTranslations cell in the paper so far is wrong, and the error runs
# the same direction in all twelve of them. A FineTranslations record is a machine-translated
# FineWeb2 document; ours is a sentence. Measured on the English side, which is the side both
# share: bar-en is 12.9 words per pair in our corpus against 178.9 in theirs. Matching on
# record count therefore handed FineTranslations about fourteen times the text, and at
# --max-length 512 a 179-word record is not truncated, so all of it became training signal.
# "FineTranslations beats us at matched size" was a statement about a size we never matched.
#
# These arms fix the one thing that was wrong and change nothing else: same documents, same
# seed, same contamination screen, same pivot, same model -- only the cut is now by pivot-side
# word count. The budget is reconstructed from the ours-side slice with the same sampler and
# seed, so finetrans_wordmatched_wiki and ours_matched_finetrans_wiki hold the same number of
# English words to within one document.
#
# The three unmatched arms (finetrans_wiki, finetrans_nonwiki, finetrans_clean) are kept and
# still reported. They answer a real question -- which resource is more useful as it actually
# exists, all 8.2x of it -- and deleting them to show only the comparison that flatters us
# would be the same selection error in the other direction. Both go in the paper, each
# labelled for what it controls.
#
# Nine runs: three pairs x three splits, on NLLB-1.3B, reusing block 27's env. The ours side
# needs no new runs -- ours_matched_finetrans* are already scored or already queued.
block_29 () {
  local model pair lang pivot recipe var name pairs
  echo "########## block 29 FineTranslations word-matched: $FT_MODELS on $FT_PAIRS  $(date -u +%FT%TZ)"
  for model in $FT_MODELS; do
    case " $LADDER_MODELS " in
      *" $model "*) resolve_ladder_recipes "$model"
                    var="LADDER_RECIPE_$model"; recipe="${!var:-}" ;;
      *)            resolve_recipe; recipe="$BEST_RECIPE" ;;
    esac
    var="PAPER_MEM_$model"; recipe="$recipe ${!var:-}"
    for pair in $FT_PAIRS; do
      lang="${pair%%-*}"; pivot="${pair##*-}"
      for name in finetrans_wordmatched finetrans_wordmatched_wiki \
                  finetrans_wordmatched_nonwiki; do
        # A word-matched arm is deliberately tiny in pairs -- bar-en wiki is about 1,200
        # records against the 16,660 it is matched to -- so the pair count alone looks like a
        # failed build. It is printed next to the budget it was cut to for exactly that reason.
        pairs="$(arm_pairs "$pair" "$name")"
        if [ "$pairs" -lt 1 ]; then
          echo "[skip] $pair/$name is absent or empty; run prepare --finetrans-wordmatched-only"
          continue
        fi
        echo "[size] $pair/$name $pairs pairs (cut by pivot-side words, not pairs)"
        arm "$lang" "$pivot" "$name" to_pivot "$model" "$recipe $PAPER_BUDGET"
      done
    done
  done
}

# 27 before 26 on purpose: the FineTranslations domain split answers a question about
# the paper table and costs twelve NLLB-1.3B runs, while block 26 is an eight-run rate
# sweep for a model column that has not started. Sequence comes from this list, not from
# ONLY -- the loop walks these numbers and skips the ones ONLY does not name -- so
# ONLY="27 26" would have run 26 first while the list read 25 26 27.
# Block 30: Wikipedia against non-Wikipedia inside FineTranslations, at equal text.
#
# The comparison that survived the audit. Every other FineTranslations cell sets the corpus
# against ours, and there segmentation (our sentences against their paragraphs), source domain
# and human-against-machine provenance all differ at once -- matching on words removes one of
# the three and leaves two, so no size knob makes that comparison clean. Within
# FineTranslations it is one corpus, one filtering pipeline, one translation system and the
# same 149-199-word paragraph records on both sides, so with the volume equalised the only
# free variable left is which pages were crawled.
#
# Why it needs the cut at all: uncut, non-Wikipedia holds 3.3x the English words of the
# Wikipedia half on bar-en, 1.9x on als-en and 5.9x on glk-en. Block 27 already scored bar-en
# at non-wiki 56.87 against wiki 51.97, and a +4.90 gap next to 3.3x the text is not a result
# about domain. finetrans_nonwiki_matched_wiki is that same half at the Wikipedia half's word
# budget; read it against block 27's finetrans_wiki cell, which is why Wikipedia is the budget
# rather than the thing cut -- that side keeps its bytes and its scores.
#
# Three runs, one per pair. The other side of the comparison is already in block 27.
block_30 () {
  local model pair lang pivot recipe var pairs name="finetrans_nonwiki_matched_wiki"
  echo "########## block 30 FineTranslations domain at equal words: $FT_MODELS on $FT_PAIRS  $(date -u +%FT%TZ)"
  for model in $FT_MODELS; do
    case " $LADDER_MODELS " in
      *" $model "*) resolve_ladder_recipes "$model"
                    var="LADDER_RECIPE_$model"; recipe="${!var:-}" ;;
      *)            resolve_recipe; recipe="$BEST_RECIPE" ;;
    esac
    var="PAPER_MEM_$model"; recipe="$recipe ${!var:-}"
    for pair in $FT_PAIRS; do
      lang="${pair%%-*}"; pivot="${pair##*-}"
      # Printed, not gated on FT_MIN_PAIRS: glk-en's Wikipedia half is only 83,758 English
      # words, so the matched non-wiki arm comes out around 450 records. That is small by
      # construction and is the cell, not a failed build.
      pairs="$(arm_pairs "$pair" "$name")"
      if [ "$pairs" -lt 1 ]; then
        echo "[skip] $pair/$name is absent; run prepare --finetrans-domain-matched-only"
        continue
      fi
      echo "[size] $pair/$name $pairs pairs (cut to finetrans_wiki's pivot-side words)"
      arm "$lang" "$pivot" "$name" to_pivot "$model" "$recipe $PAPER_BUDGET"
    done
  done
}

# 29 straight after 27: it is the corrected half of the same comparison, and a stream that
# has 27 and 29 both named should finish the unmatched split before starting the matched one
# so the two tables are never reported with only one of them present.
# 30 directly after 27, ahead of 29: it reads against block 27's finetrans_wiki cell and is
# the comparison with one free variable, so it is the one worth the card first. 29 stays on
# the list and is deliberately not dispatched by default -- see queue_wordmatched.sh.
for block in 1 2 3 4 5 6 7 8 18 19 9 10 11 13 16 17 14 16 20 15 21 12 25 28 27 30 29 26; do
  if [ -n "$ONLY" ] && ! printf '%s\n' $ONLY | grep -qx "$block"; then
    continue
  fi
  if ! declare -F "block_$block" > /dev/null; then
    echo "FATAL: block_$block is not defined"; exit 1
  fi
  echo "########## block $block  $(date -u +%FT%TZ)"
  before=$DISPATCHED
  "block_$block"
  echo "########## block $block dispatched $((DISPATCHED - before)) runs"
done

echo "SWEEP COMPLETE${ONLY:+ (blocks $ONLY)} $(date -u +%FT%TZ)"
echo DONE > "$FLAG"
