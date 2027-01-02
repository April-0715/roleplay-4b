"""Stage only selected LoRA matrices. Use --archive to populate version folders."""

import argparse
import json
import shutil
from pathlib import Path

from workflow import ROOT, check, check_matrices, load, sha


def dump(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2) + "\n").encode())


def require_bf16(path):
    check_matrices(path)
    with path.open("rb") as f:
        header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
    header.pop("__metadata__", None)
    if {t["dtype"] for t in header.values()} != {"BF16"}:
        raise ValueError(f"Expected BF16 LoRA matrices for v0.4.0 at {path}")


def selected(folder):
    info = load(folder / "train_summary.json")
    s = load(folder / "selection.json")
    losses = {int(k): v for k, v in s["losses"].items()}
    if (
        set(losses) != set(range(15, 121, 15)) | {125}
        or info["global_step"] != 125
        or info["epoch"] != 1
    ):
        raise ValueError("Incomplete run")
    if any(v["truncated"] or v["dropped"] for v in info["data_stats"].values()):
        raise ValueError("Data loss")
    best = min(losses, key=lambda k: (losses[k], k))
    if best != s["best"] or not all(0 < x < 100 for x in losses.values()):
        raise ValueError("Invalid selection")
    run = folder
    folder = folder if best == 125 else folder / f"checkpoint-{best}"
    matrix = folder / "adapter_model.safetensors"
    require_bf16(matrix)
    for step in losses:
        require_bf16(run / f"checkpoint-{step}" / "adapter_model.safetensors")
    cfg = load(folder / "adapter_config.json")
    if (cfg["r"], cfg["lora_alpha"], cfg["lora_dropout"], cfg["modules_to_save"]) != (
        8,
        16,
        0.05,
        None,
    ):
        raise ValueError("Unexpected adapter config")
    cfg.update(
        base_model_name_or_path="Qwen/Qwen3-4B-Instruct-2507",
        revision=None,
        target_modules=sorted(cfg["target_modules"]),
    )
    stats = {k: info[k] for k in ["global_step", "epoch", "elapsed_sec", "vram_peak"]}
    stats["matrix_dtype"] = "BF16"
    return matrix, cfg, dict(**stats, **s)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument(
        "--archive",
        action="store_true",
        help="Regenerate public manifests and training report in this checkout",
    )
    a = p.parse_args()
    report = {}
    arms = {tag: selected(a.runs / tag) for tag in ("v0.4.0-A", "v0.4.0-B")}
    for tag, (matrix, cfg, stats) in arms.items():
        arm = tag[-1]
        report[tag] = stats
        dest = a.runs / "release" / f"adapter-{tag}.safetensors"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha(dest) != sha(matrix):
            raise FileExistsError(dest)
        shutil.copyfile(matrix, dest)
        if sha(matrix) != sha(dest):
            raise OSError(dest)
        print(tag, stats["best"], sha(dest))
        if not a.archive:
            continue
        folder = ROOT / "versions" / tag
        path = folder / "adapter_config.json"
        dump(path, cfg)
        files = [
            ROOT / "ablation" / n
            for n in [
                "train.jsonl",
                "index.jsonl",
                "prompt.txt",
                "validation.jsonl",
                "test.txt",
            ]
        ] + [path]
        spec = {
            "version": tag,
            "train": "ablation/train.jsonl",
            "samples": 1000,
            "recipe": {
                "arm": arm,
                "initial_adapter": "v0.3.0" if arm == "B" else None,
                "epochs": [1],
                "interval": 15,
                "lr": 1e-4,
                "chosen_step": stats["best"],
            },
            "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in files},
            "adapter_sha256": sha(dest),
            "matrices": check_matrices(dest),
        }
        dump(folder / "manifest.json", spec)
        local = folder / "adapter_model.safetensors"
        shutil.copyfile(dest, local)
        check(tag, local)
    if a.archive:
        dump(ROOT / "reports/v0.4.0/training.json", report)


if __name__ == "__main__":
    main()
