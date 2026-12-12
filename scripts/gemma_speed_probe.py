"""Measure what actually makes a Gemma-4-12B LoRA step fast, before block 26 spends a day on it.

Block 26 is eight runs of 3,000 updates on a 12B checkpoint. Three settings decide how long
that takes, and none of them had been measured on this card:

  * micro-batch shape -- the adapter path derives per_device_train_batch_size from
    --batch-size // 4 and gradient_accumulation_steps from --accumulation * 2, so our
    defaults do eight forward/backward passes of 4 examples to make one update of 32.
    --batch-size 32 --accumulation 2 is the same effective batch in four passes of 8.
  * gradient checkpointing -- buys memory (and therefore stream count) by recomputing
    activations. Whether three checkpointed streams beat two unimpeded ones is arithmetic
    over two numbers nobody had measured for this model.
  * attention implementation -- already sdpa by default on this transformers (5.14.1);
    flash_attention_2 needs the flash_attn package, which is not installed. flex_attention
    is torch-native and free to try, so it is tried.

Padding waste is measured too, on the CPU, because it costs nothing to measure and decides
whether group_by_length is worth adding: the collator pads to the longest item in each batch,
and batches are drawn at random, so one long sentence inflates every short one beside it.

Runs on the GPU this project normally leaves alone, which is why both guards below exist: it
refuses unless PROBE_ALLOW_GPU0=1 says that was deliberate, and it refuses if anyone else is
already on the card. Time-boxed with --budget-minutes and checked between configurations, so
it cannot squat on a shared card if a configuration turns out to be far slower than expected.

    PROBE_ALLOW_GPU0=1 CUDA_VISIBLE_DEVICES=0 python scripts/gemma_speed_probe.py
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

CARD_MIB = 143771          # measured on this node; both cards are the same


def load_sources(path: pathlib.Path, language: str, pivot: str, direction: str, limit: int):
    """Prompt/answer pairs exactly as train_causal_lora builds them, so lengths are real."""
    import data_value_experiment as dve

    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            # The arm files are keyed low/pivot, not src/trg, and which one is the source
            # depends on the direction -- exactly as train_causal_lora's encode() reads them.
            # Getting this wrong does not crash, it silently measures the other direction's
            # length distribution, and Gilaki sentences are not the same length as English
            # ones.
            source = row.get("low") if direction == "to_pivot" else row.get("pivot")
            target = row.get("pivot") if direction == "to_pivot" else row.get("low")
            if not source or not target:
                continue
            # Per-row tags when the arm is pooled, matching the fix in the training path:
            # a pooled arm's rows do not all share the run's pivot.
            prompt = dve.lora_prompt(row.get("tag_language") or language,
                                     row.get("tag_pivot") or pivot,
                                     direction, source)
            rows.append((prompt, target))
            if len(rows) >= limit:
                break
    return rows


def padding_waste(lengths: list[int], micro_batch: int) -> dict[str, float]:
    """How much of each padded batch is real content, batching at random vs by length.

    ``saving`` is the speedup group_by_length would buy on its own: compute scales with the
    padded width, so cutting the padding in half cuts the wasted compute in half. Sorting
    cannot widen a batch, so it is never negative -- zero on a uniform distribution, where
    group_by_length would buy nothing and should not be added.

    Returned as numbers rather than prose because the tests check the arithmetic, and a test
    that has to parse a formatted line breaks when the formatting changes.
    """
    import random

    shuffled = lengths[:]
    random.Random(0).shuffle(shuffled)
    chunks = [shuffled[i:i + micro_batch]
              for i in range(0, len(shuffled) - micro_batch + 1, micro_batch)]
    random_pad = sum(max(c) * len(c) for c in chunks)
    real = sum(sum(c) for c in chunks)

    ordered = sorted(lengths)
    chunks = [ordered[i:i + micro_batch]
              for i in range(0, len(ordered) - micro_batch + 1, micro_batch)]
    grouped_pad = sum(max(c) * len(c) for c in chunks)

    return {"useful_random": real / random_pad if random_pad else 0.0,
            "useful_grouped": real / grouped_pad if grouped_pad else 0.0,
            "saving": 1 - grouped_pad / random_pad if random_pad else 0.0}


def padding_report(lengths: list[int], micro_batches: tuple[int, ...]) -> list[str]:
    """padding_waste, formatted for the log."""
    ordered = sorted(lengths)
    out = [f"  sequence length: n={len(lengths)} median={statistics.median(lengths):.0f} "
           f"mean={statistics.mean(lengths):.0f} "
           f"p95={ordered[int(0.95 * (len(ordered) - 1))]} max={ordered[-1]}"]
    for mb in micro_batches:
        waste = padding_waste(lengths, mb)
        out.append(f"  micro-batch {mb:2d}: random batching "
                   f"{waste['useful_random']:5.1%} useful, length-grouped "
                   f"{waste['useful_grouped']:5.1%} useful -> group_by_length saves "
                   f"{waste['saving']:5.1%} of compute")
    return out


def guard_gpu() -> None:
    """Refuse to take the shared card by accident, or to share it with someone else."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != "0":
        raise SystemExit(
            f"CUDA_VISIBLE_DEVICES={visible!r}; this probe is written for the card this "
            "project normally leaves free. Export CUDA_VISIBLE_DEVICES=0.")
    if os.environ.get("PROBE_ALLOW_GPU0") != "1":
        raise SystemExit(
            "GPU 0 is the card the rest of the group uses and this project keeps free. "
            "Set PROBE_ALLOW_GPU0=1 to say that taking it is deliberate and time-boxed.")
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--id=0", "--query-compute-apps=pid,used_memory",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:                      # nvidia-smi absent or hung: say so, stop
        raise SystemExit(f"cannot confirm GPU 0 is free ({exc}); refusing to load onto it")
    if out:
        raise SystemExit(
            "GPU 0 is not free -- someone else is on it:\n  "
            + "\n  ".join(out.splitlines())
            + "\nNot joining them. Re-run when the card is empty.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl",
                        default="dist/data_value/arms/glk-en/ours/train.jsonl")
    parser.add_argument("--language", default="glk")
    parser.add_argument("--pivot", default="en")
    parser.add_argument("--direction", default="to_pivot")
    parser.add_argument("--base", default="google/gemma-4-12B-it")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--rows", type=int, default=4000,
                        help="rows read for the length distribution and the timed batches")
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--passes", type=int, default=40)
    parser.add_argument("--micro-batches", type=int, nargs="+", default=[4, 8])
    parser.add_argument("--attn", nargs="+", default=["sdpa", "flex_attention"])
    parser.add_argument("--budget-minutes", type=float, default=45.0)
    parser.add_argument("--updates", type=int, default=3000,
                        help="budget a block-26 run uses, for the projected wall clock")
    parser.add_argument("--effective-batch", type=int, default=32)
    args = parser.parse_args()

    guard_gpu()
    deadline = time.monotonic() + args.budget_minutes * 60

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    import data_value_experiment as dve

    path = pathlib.Path(args.train_jsonl)
    if not path.exists():
        raise SystemExit(f"no training data at {path}")
    rows = load_sources(path, args.language, args.pivot, args.direction, args.rows)
    if not rows:
        raise SystemExit(f"{path} yielded no usable src/trg pairs")

    tokenizer = AutoTokenizer.from_pretrained(args.base)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Encoded the way the training path encodes: prompt tokens masked out of the loss, the
    # whole thing truncated to --max-length.
    encoded = []
    for prompt, answer in rows:
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        answer_ids = tokenizer(" " + answer, add_special_tokens=False)["input_ids"]
        answer_ids = answer_ids + [tokenizer.eos_token_id]
        ids = (prompt_ids + answer_ids)[:args.max_length]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:args.max_length]
        encoded.append((ids, labels))

    print(f"=== {args.base} speed probe  {time.strftime('%FT%TZ', time.gmtime())}")
    print(f"data: {path} ({len(encoded)} rows encoded)")
    print("padding waste (CPU only, decides whether group_by_length is worth adding):")
    for line in padding_report([len(i) for i, _ in encoded], tuple(args.micro_batches)):
        print(line)
    sys.stdout.flush()

    def batch_at(index: int, mb: int):
        items = [encoded[(index * mb + k) % len(encoded)] for k in range(mb)]
        width = max(len(i) for i, _ in items)
        pad = tokenizer.pad_token_id
        return {
            "input_ids": torch.tensor([i + [pad] * (width - len(i)) for i, _ in items]),
            "attention_mask": torch.tensor([[1] * len(i) + [0] * (width - len(i))
                                            for i, _ in items]),
            "labels": torch.tensor([l + [-100] * (width - len(l)) for _, l in items]),
        }

    results = []
    for attn in args.attn:
        if time.monotonic() > deadline:
            print(f"[budget] {args.budget_minutes} min spent; skipping attn={attn}")
            continue
        print(f"\n--- loading with attn_implementation={attn}")
        sys.stdout.flush()
        started = time.monotonic()
        try:
            spec = dve.MODELS.get("gemma_lora", {})
            import transformers
            loader = getattr(transformers, dve.CAUSAL_LOADERS[spec["loader"]])
            model = loader.from_pretrained(args.base, dtype=torch.bfloat16,
                                           attn_implementation=attn)
        except Exception as exc:
            print(f"    cannot load with {attn}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        model = get_peft_model(model, LoraConfig(
            r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.05,
            bias="none", task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        model = model.to("cuda")
        print(f"    loaded in {(time.monotonic() - started) / 60:.1f} min")

        # Off for every configuration, not only the checkpointed one. A KV cache is dead
        # weight during training -- Trainer disables it -- and leaving it on for the
        # unimpeded runs would charge them memory nothing reads, which is the exact
        # comparison this probe exists to make.
        model.config.use_cache = False

        for checkpointing in (False, True):
            if checkpointing:
                model.enable_input_require_grads()
                model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            else:
                model.gradient_checkpointing_disable()
            model.train()

            for mb in args.micro_batches:
                if time.monotonic() > deadline:
                    print(f"[budget] {args.budget_minutes} min spent; stopping early")
                    break
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                label = f"{attn:15s} ckpt={str(checkpointing):5s} mb={mb:2d}"
                try:
                    for step in range(args.warmup):
                        out = model(**{k: v.to("cuda") for k, v in batch_at(step, mb).items()})
                        out.loss.backward()
                        # Checkpointing with reentrant autograd silently delivers no gradient
                        # to the adapter. A probe that measured that would report a backward
                        # pass cheaper than the real one, and recommend the wrong setting.
                        if step == 0:
                            moved = [p for p in model.parameters()
                                     if p.requires_grad and p.grad is not None
                                     and float(p.grad.abs().sum()) > 0]
                            if not moved:
                                raise RuntimeError(
                                    "no gradient reached the adapter; this configuration "
                                    "would train nothing, so its timing is meaningless")
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    clock = time.monotonic()
                    for step in range(args.passes):
                        out = model(**{k: v.to("cuda") for k, v in
                                       batch_at(args.warmup + step, mb).items()})
                        out.loss.backward()
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - clock
                except torch.cuda.OutOfMemoryError:
                    print(f"  {label}  OUT OF MEMORY")
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue
                except RuntimeError as exc:
                    print(f"  {label}  FAILS: {str(exc)[:160]}")
                    model.zero_grad(set_to_none=True)
                    torch.cuda.empty_cache()
                    continue

                per_second = args.passes / elapsed
                peak = torch.cuda.max_memory_allocated() / 2**20
                # One update is effective_batch/mb passes, so a faster pass at a smaller
                # micro-batch is not automatically a faster run.
                passes_per_update = max(args.effective_batch // mb, 1)
                hours = args.updates * passes_per_update / per_second / 3600
                streams = max(int(CARD_MIB // peak), 0) if peak else 0
                results.append((attn, checkpointing, mb, per_second, peak, hours, streams))
                print(f"  {label}  {per_second:5.2f} passes/s  peak {peak:7.0f} MiB  "
                      f"{streams} stream(s) fit  ~{hours:4.1f} h per {args.updates}-update run"
                      f"  ({hours / max(streams, 1):4.1f} h effective at {streams} streams)")
                sys.stdout.flush()

        del model
        torch.cuda.empty_cache()

    if not results:
        print("\nno configuration completed; nothing measured")
        return 1

    print("\n=== ranked by wall clock for all 8 block-26 runs")
    for attn, ckpt, mb, per_second, peak, hours, streams in sorted(
            results, key=lambda r: r[5] / max(r[6], 1)):
        total = 8 * hours / max(streams, 1)
        print(f"  {attn:15s} ckpt={str(ckpt):5s} mb={mb:2d}  "
              f"{streams} stream(s)  {total:5.1f} h for 8 runs")
    best = min(results, key=lambda r: r[5] / max(r[6], 1))
    print(f"\nfastest: attn={best[0]} checkpointing={best[1]} micro-batch={best[2]} "
          f"-> --batch-size {best[2] * 4} --accumulation "
          f"{max(args.effective_batch // best[2], 1) // 2} keeps effective batch "
          f"{args.effective_batch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
