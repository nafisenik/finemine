#!/usr/bin/env python3
"""Detached, single-GPU training→evaluation coordinator inside the own container."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from translation_common import save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_dir
    status_path = root / "pipeline_status.json"

    def status(stage, **extra):
        save_json(status_path, {"stage": stage, "at": datetime.now(timezone.utc).isoformat(),
                                "pipeline_pid": os.getpid(), "gpu_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
                                **extra})

    try:
        if not (root / "model_source.json").exists():
            raise ValueError("Pretrained download has not successfully completed")
        shared = ["--data-dir", str(root / "inputs"), "--config", str(root / "code/translation_nllb600m.json"),
                  "--run-dir", str(root)]
        stages = [("training", "train_translation.py", "training_complete.json",
                   ["--model-source", str(root / "model_source.json")]),
                  ("evaluating", "evaluate_translation.py", "evaluation_complete.json", [])]
        for stage, script, complete, extra in stages:
            if (root / complete).exists():
                continue
            command = [sys.executable, str(root / "code" / script), *shared, *extra]
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL)
            status(stage, child_pid=process.pid, command=command)
            result = process.wait()
            if result:
                raise subprocess.CalledProcessError(result, command)
        status("complete", model_path=str(root / "model"), metrics_path=str(root / "results/metrics.json"))
    except Exception:
        status("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
