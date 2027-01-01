"""Run from the repository root. All arms use the same data, effective batch and schedule."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from workflow import ROOT, check, check_matrices, load, sha


def training_args(arm, model, out):
    init = ROOT / "versions/v0.3.0/adapter_model.safetensors"

    assert load(ROOT / "ablation/audit.json")["sha256"] == sha(
        ROOT / "ablation/train.jsonl"
    )

    args = [
        sys.executable,
        "-u",
        "train.py",
        "--model-path",
        str(model),
        "--train-file",
        "ablation/train.jsonl",
        "--validation-file",
        "ablation/validation.jsonl",
        "--output-dir",
        str(out),
        "--lr",
        "0.0001",
        "--epochs",
        "1",
        "--batch-size",
        "4",
        "--gradient-accumulation-steps",
        "2",
        "--eval-batch-size",
        "4",
        "--save-steps",
        "15",
        "--eval-steps",
        "15",
        "--save-total-limit",
        "0",
        "--seed",
        "42",
        "--record-selection",
    ]
    if arm == "B":
        args += ["--initial-adapter", str(init)]
    return args


def run(arm, model, out):
    if arm == "B":
        check("v0.3.0", ROOT / "versions/v0.3.0/adapter_model.safetensors")
    args = training_args(arm, model, out)
    out.mkdir(parents=True, exist_ok=False)
    print(time.ctime(), arm, "start", flush=True)
    with (out / "train.log").open("wb") as f:
        subprocess.run(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    info = load(out / "train_summary.json")
    sel = load(out / "selection.json")
    assert (
        info["global_step"] == 125
        and info["epoch"] == 1
        and set(map(int, sel["losses"])) == set(range(15, 121, 15)) | {125}
    )
    assert all(
        not v["truncated"] and not v["dropped"] for v in info["data_stats"].values()
    )
    weight = (
        out if sel["best"] == 125 else out / f"checkpoint-{sel['best']}"
    ) / "adapter_model.safetensors"
    check_matrices(weight)
    print(time.ctime(), arm, sel, sha(weight), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--arm", choices=["A", "B", "both"], default="both")
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    a = p.parse_args()
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for arm in "AB" if a.arm == "both" else a.arm:
        run(arm, a.model.resolve(), a.out.resolve() / ("v0.4.0-" + arm))
