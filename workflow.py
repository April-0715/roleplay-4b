"""Offline versioned training and strict adapter inspection."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSIONS = sorted(p.name for p in (ROOT / "versions").glob("v*") if p.is_dir())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_matrices(path):
    """Check tensor namespace, completeness and storage, without loading weights."""
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size <= 0 or size > 2**20:
            raise ValueError("invalid header length")
        head = json.loads(f.read(size))
    if head.pop("__metadata__", {}) not in ({}, {"format": "pt"}):
        raise ValueError("unexpected metadata")
    wanted = set()
    for layer in range(36):
        for module in ["q", "k", "v", "o", "up", "gate", "down"]:
            family = "self_attn" if module in ("q", "k", "v", "o") else "mlp"
            for side in "AB":
                wanted.add(
                    f"base_model.model.model.layers.{layer}.{family}.{module}_proj.lora_{side}.weight"
                )
    if set(head) != wanted:
        raise ValueError("expected only the 252 A/B pairs")
    offset = 0
    for name, t in sorted(head.items(), key=lambda item: item[1]["data_offsets"][0]):
        m, n = t["shape"]
        width = {"F32": 4, "BF16": 2}[t["dtype"]]
        if min(m, n) <= 0 or (m if ".lora_A." in name else n) != 8:
            raise ValueError(name)
        if t["data_offsets"] != [offset, offset + m * n * width]:
            raise ValueError(name)
        offset += m * n * width
    if offset + size + 8 != path.stat().st_size:
        raise ValueError("trailing data")
    return len(head)


def check(version, weights=None):
    folder = ROOT / "versions" / version
    spec = load(folder / "manifest.json")
    for name, expected in spec["files"].items():
        if sha(ROOT / name) != expected:
            raise ValueError(name)
    rows = [
        json.loads(s)
        for s in (ROOT / spec["train"]).read_text(encoding="utf8").splitlines()
    ]
    if len(rows) != spec["samples"]:
        raise ValueError("count")
    for i, r in enumerate(rows):
        p, a = r["prompt"], r["completion"]
        if len(p) < 2 or len(p) % 2 or len(a) != 1:
            raise ValueError(i)
        for j, m in enumerate(p + a):
            if (
                m["role"] != ("system" if j == 0 else "user" if j % 2 else "assistant")
                or not m["content"].strip()
            ):
                raise ValueError(i)
    if weights:
        check_matrices(weights)
        if sha(weights) != spec["adapter_sha256"]:
            raise ValueError("SHA256 mismatch")
    print(version, len(rows), "OK")
    return spec


def commands(version, model, out):
    spec = check(version)
    recipe = spec["recipe"]
    if "arm" in recipe:
        from experiment import training_args

        yield training_args(recipe["arm"], model, out)
        return
    for epoch in recipe["epochs"]:
        args = [
            sys.executable,
            "-u",
            "train.py",
            "--model-path",
            str(model),
            "--train-file",
            spec["train"],
            "--validation-file",
            "data/validation.jsonl",
            "--output-dir",
            str(out),
            "--lr",
            str(recipe["lr"]),
            "--epochs",
            str(epoch),
            "--save-steps",
            str(recipe["interval"]),
            "--eval-steps",
            str(recipe["interval"]),
            "--save-total-limit",
            "0",
            "--seed",
            "42",
        ]
        if epoch > 1:
            args += ["--resume-from-checkpoint", "true"]
        yield args


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["verify", "train", "plan"])
    ap.add_argument("version", choices=VERSIONS)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.action == "verify":
        check(args.version, args.weights)
    else:
        if not args.model:
            ap.error("specify --model")
        out = (args.out or ROOT / "runs" / args.version).resolve()
        if args.action == "train" and (out.exists() or not args.model.is_dir()):
            ap.error("choose a new output directory and an existing model")
        if args.action == "train" and args.version == "v0.4.0-B":
            check("v0.3.0", ROOT / "versions/v0.3.0/adapter_model.safetensors")
        for cmd in commands(args.version, args.model.resolve(), out):
            print(subprocess.list2cmdline(cmd), flush=True)
            if args.action == "train":
                subprocess.run(cmd, cwd=ROOT, check=True)
