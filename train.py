#!/usr/bin/env python
"""QLoRA fine-tuning script for Qwen3-4B-Instruct-2507 on a single 8GB GPU.

Stack: Transformers + PEFT (LoRA) + bitsandbytes (NF4) + TRL (SFTTrainer).
Only completion (assistant) tokens are supervised; prompt tokens are masked
with -100. Supports conversational JSONL data where each line has
`prompt` / `completion` (string or list of {role, content}) or `messages`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Reduce fragmentation on 8GB cards. Must be set before torch initialises CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
# transformers>=5.27 auto-fetches hub kernels (liger-kernels etc.) which need
# triton; triton has no Windows wheel, so disable hub kernels entirely.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainerCallback,
)
from trl import SFTConfig, SFTTrainer

DEFAULT_MODEL_PATH = os.environ.get("BASE_MODEL", "")
DEFAULT_TRAIN_FILE = "data/train.jsonl"
DEFAULT_VALIDATION_FILE = "data/validation.jsonl"


# --------------------------------------------------------------------------
# Data parsing / tokenisation
# --------------------------------------------------------------------------
class CompletionCollator:
    """Right-pad input_ids/attention_mask and labels without touching -100 masks.

    (transformers' DataCollatorForLanguageModeling overwrites `labels` from
    input_ids, which would break prompt masking, so we pad manually.)
    """

    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        batch_ids, batch_mask, batch_labels = [], [], []
        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch_ids.append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def to_chat_messages(rec: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    """Return (messages, format_kind). Raises ValueError for bad records."""
    if "messages" in rec and isinstance(rec["messages"], list) and rec["messages"]:
        msgs = [dict(m) for m in rec["messages"]]
        return msgs, "messages"

    prompt, completion = rec.get("prompt"), rec.get("completion")
    if prompt is None or completion is None:
        raise ValueError("record must contain messages or prompt/completion")

    if isinstance(prompt, str) and "<|im_start|>" in prompt:
        comp = completion if isinstance(completion, str) else str(completion)
        return [{"role": "__rendered__", "content": prompt, "completion": comp}], "rendered_string"

    def as_msgs(value: Any, default_role: str) -> list[dict[str, str]]:
        if isinstance(value, str):
            return [{"role": default_role, "content": value}]
        if isinstance(value, list):
            out: list[dict[str, str]] = []
            for m in value:
                if isinstance(m, str):
                    out.append({"role": default_role, "content": m})
                elif isinstance(m, dict) and "content" in m:
                    out.append({"role": m.get("role", default_role), "content": m["content"]})
                else:
                    raise ValueError(f"unsupported message entry: {m!r}")
            return out
        raise ValueError(f"unsupported field type: {type(value).__name__}")

    msgs = as_msgs(prompt, "user") + as_msgs(completion, "assistant")
    if msgs[-1]["role"] != "assistant":
        raise ValueError("completion must end with an assistant message")
    return msgs, "prompt_completion"


def tokenize_example(
    rec: dict[str, Any],
    tokenizer: Any,
    max_length: int,
) -> tuple[dict[str, list[int]] | None, dict[str, Any]]:
    """Tokenize one record. Returns (example_or_None, stats)."""
    info: dict[str, Any] = {"format": None, "prompt_len": 0, "completion_len": 0, "truncated": False, "dropped": False}
    try:
        msgs, kind = to_chat_messages(rec)
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"parse: {exc}"
        return None, info
    info["format"] = kind

    try:
        if kind == "rendered_string":
            prompt_text = msgs[0]["content"]
            completion_text = msgs[0]["completion"]
            full_text = prompt_text + completion_text
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
        else:
            # Keep everything up to (but excluding) the final assistant turn as prompt.
            last_asst = len(msgs) - 1
            while last_asst >= 0 and msgs[last_asst].get("role") != "assistant":
                last_asst -= 1
            if last_asst < 0:
                raise ValueError("no assistant message in completion")
            prompt_msgs = msgs[:last_asst]
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            full_text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            full_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]
    except Exception as exc:  # noqa: BLE001
        info["error"] = f"tokenize: {exc}"
        return None, info

    # Prompt must be a token prefix of the full sequence.
    if full_ids[: len(prompt_ids)] != prompt_ids:
        # Fallback: longest common prefix.
        lcp = 0
        for a, b in zip(prompt_ids, full_ids):
            if a != b:
                break
            lcp += 1
        prompt_ids = full_ids[:lcp]

    prompt_len = len(prompt_ids)
    full_len = len(full_ids)
    info["prompt_len"] = prompt_len
    info["completion_len"] = max(full_len - prompt_len, 0)

    if full_len > max_length:
        info["truncated"] = True
        if prompt_len >= max_length:
            info["dropped"] = True
            info["error"] = "prompt exceeds max_length, completion fully truncated"
            return None, info
        full_ids = full_ids[:max_length]
        info["completion_len"] = max_length - prompt_len

    if len(full_ids) <= prompt_len:
        info["dropped"] = True
        info["error"] = "empty completion after truncation"
        return None, info

    eos_id = tokenizer.eos_token_id
    # Rendered/raw strings may omit the end-of-turn token: append it so the
    # model learns to stop (never on truncated examples).
    if not info["truncated"] and eos_id is not None and full_ids[-1] != eos_id:
        full_ids = full_ids + [eos_id]

    labels = [-100] * prompt_len + full_ids[prompt_len:]
    # Mask anything after the first EOS (i.e. <|im_end|>) in the completion.
    if eos_id is not None:
        for i in range(prompt_len, len(labels)):
            if labels[i] == eos_id:
                for j in range(i + 1, len(labels)):
                    labels[j] = -100
                break

    info["completion_len"] = sum(1 for x in labels if x != -100)
    example = {
        "input_ids": full_ids,
        "attention_mask": [1] * len(full_ids),
        "labels": labels,
    }
    return example, info


def load_dataset_file(
    path: str,
    tokenizer: Any,
    max_length: int,
    tag: str,
) -> tuple[Dataset, dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{tag} dataset not found: {path}")
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"[DATA][{tag}] WARN line {lineno}: invalid JSON ({exc}), skipped", flush=True)

    examples: list[dict[str, list[int]]] = []
    prompt_lens: list[int] = []
    completion_lens: list[int] = []
    formats: dict[str, int] = {}
    truncated = 0
    dropped = 0
    parse_errors = 0
    for rec in records:
        ex, info = tokenize_example(rec, tokenizer, max_length)
        if info.get("format"):
            formats[info["format"]] = formats.get(info["format"], 0) + 1
        if ex is None:
            if "parse" in str(info.get("error", "")) or "tokenize" in str(info.get("error", "")) or "no assistant" in str(info.get("error", "")):
                parse_errors += 1
            if info.get("dropped"):
                dropped += 1
            if info.get("error") and parse_errors < 5:
                print(f"[DATA][{tag}] WARN skipped example: {info['error']}", flush=True)
            continue
        if info["truncated"]:
            truncated += 1
        prompt_lens.append(info["prompt_len"])
        completion_lens.append(info["completion_len"])
        examples.append(ex)

    def pct(vals: list[int], q: float) -> int:
        if not vals:
            return 0
        s = sorted(vals)
        return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]

    stats: dict[str, Any] = {
        "tag": tag,
        "file": str(p),
        "total_lines": len(records),
        "kept": len(examples),
        "dropped": dropped,
        "parse_errors": parse_errors,
        "truncated": truncated,
        "truncated_pct": round(100.0 * truncated / max(len(records), 1), 2),
        "max_length": max_length,
        "formats": formats,
        "prompt_tokens": {
            "min": min(prompt_lens) if prompt_lens else 0,
            "p50": pct(prompt_lens, 0.5),
            "p95": pct(prompt_lens, 0.95),
            "max": max(prompt_lens) if prompt_lens else 0,
        },
        "supervised_completion_tokens": {
            "min": min(completion_lens) if completion_lens else 0,
            "p50": pct(completion_lens, 0.5),
            "p95": pct(completion_lens, 0.95),
            "max": max(completion_lens) if completion_lens else 0,
            "total": sum(completion_lens),
        },
    }
    print(
        f"[DATA][{tag}] lines={stats['total_lines']} kept={stats['kept']} dropped={stats['dropped']} "
        f"parse_errors={stats['parse_errors']} formats={formats}",
        flush=True,
    )
    print(
        f"[DATA][{tag}] TRUNCATION CONFIRM max_length={max_length}: truncated={truncated}/{len(records)} "
        f"({stats['truncated_pct']}%), dropped(fully-cut/empty completion)={dropped}; "
        f"prompt tokens p50={stats['prompt_tokens']['p50']} p95={stats['prompt_tokens']['p95']} max={stats['prompt_tokens']['max']}; "
        f"completion tokens p50={stats['supervised_completion_tokens']['p50']} p95={stats['supervised_completion_tokens']['p95']} "
        f"max={stats['supervised_completion_tokens']['max']}",
        flush=True,
    )

    ds = Dataset.from_list(examples) if examples else Dataset.from_dict(
        {"input_ids": [], "attention_mask": [], "labels": []}
    )
    return ds, stats


# --------------------------------------------------------------------------
# Logging callbacks
# --------------------------------------------------------------------------
def log_vram(prefix: str, device: int = 0) -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    torch.cuda.synchronize(device)
    alloc = torch.cuda.memory_allocated(device) / 1024**3
    reserved = torch.cuda.memory_reserved(device) / 1024**3
    peak_alloc = torch.cuda.max_memory_allocated(device) / 1024**3
    peak_reserved = torch.cuda.max_memory_reserved(device) / 1024**3
    print(
        f"[VRAM][{prefix}] allocated={alloc:.2f}GB reserved={reserved:.2f}GB "
        f"peak_allocated={peak_alloc:.2f}GB peak_reserved={peak_reserved:.2f}GB",
        flush=True,
    )
    return {
        "allocated_gb": round(alloc, 3),
        "reserved_gb": round(reserved, 3),
        "peak_allocated_gb": round(peak_alloc, 3),
        "peak_reserved_gb": round(peak_reserved, 3),
    }


class VRAMLoggingCallback(TrainerCallback):
    def __init__(self) -> None:
        self.peak_alloc_gb = 0.0
        self.peak_reserved_gb = 0.0
        self._last_log = 0.0

    def _refresh(self) -> None:
        if torch.cuda.is_available():
            self.peak_alloc_gb = max(self.peak_alloc_gb, torch.cuda.max_memory_allocated() / 1024**3)
            self.peak_reserved_gb = max(self.peak_reserved_gb, torch.cuda.max_memory_reserved() / 1024**3)

    def on_train_begin(self, args, state, control, **kwargs):
        log_vram("train_begin")
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        self._refresh()
        if logs is not None:
            # Append VRAM numbers to trainer logs so they reach the console.
            logs["vram_peak_alloc_gb"] = round(self.peak_alloc_gb, 3)
            logs["vram_peak_reserved_gb"] = round(self.peak_reserved_gb, 3)
        now = time.time()
        if now - self._last_log >= 5.0:
            self._last_log = now
            log_vram(f"step={state.global_step}")
        return control

    def on_evaluate(self, args, state, control, **kwargs):
        log_vram(f"eval step={state.global_step}")
        return control

    def on_save(self, args, state, control, **kwargs):
        print(f"[CKPT] saved checkpoint at step {state.global_step}", flush=True)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        log_vram("train_end")
        return control


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QLoRA fine-tune Qwen3-4B-Instruct-2507 (single 8GB GPU)")
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Local base model directory")
    p.add_argument("--train-file", default=DEFAULT_TRAIN_FILE, help="Training JSONL path")
    p.add_argument("--validation-file", default=DEFAULT_VALIDATION_FILE, help="Validation JSONL path ('' to disable)")
    p.add_argument("--output-dir", default="outputs/qlora-qwen3-4b", help="Output directory for checkpoints and final adapter")

    # Training shape
    p.add_argument("--max-length", type=int, default=512, help="Max sequence length in tokens (default 512)")
    p.add_argument("--max-steps", type=int, default=-1, help="Override total optimizer steps (>0 overrides --epochs)")
    p.add_argument("--epochs", type=float, default=1.0, help="Number of epochs (default 1.0)")
    p.add_argument("--batch-size", type=int, default=1, help="Per-device train batch size (default 1)")
    p.add_argument("--eval-batch-size", type=int, default=1, help="Per-device eval batch size (default 1)")
    p.add_argument("--gradient-accumulation-steps", type=int, default=8, help="Gradient accumulation steps (default 8)")
    p.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default 1e-4)")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--lr-scheduler-type", default="cosine")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)

    # LoRA
    p.add_argument("--lora-r", type=int, default=8, help="LoRA rank (default 8)")
    p.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha (default 16)")
    p.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout (default 0.05)")

    # Logging / checkpoints
    p.add_argument("--logging-steps", type=int, default=1, help="Log every N optimizer steps (default 1)")
    p.add_argument("--save-steps", type=int, default=50, help="Save checkpoint every N optimizer steps (default 50)")
    p.add_argument("--eval-steps", type=int, default=50, help="Eval every N optimizer steps (default 50; 0 disables eval)")
    p.add_argument("--save-total-limit", type=int, default=3, help="Max checkpoints to keep (default 3; <=0 keeps all)")
    p.add_argument("--initial-adapter", help="Warm-start from rank-8 LoRA tensors only, with fresh optimizer")
    p.add_argument("--record-selection", action="store_true", help="Include final validation and save best step")
    p.add_argument("--resume-from-checkpoint", default=None,
                   help="Checkpoint dir to resume from, or 'true' to resume the latest checkpoint in --output-dir")
    return p.parse_args()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available; this script targets a single NVIDIA GPU.", flush=True)
        return 2
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    print(
        f"[ENV] cuda_device={torch.cuda.get_device_name(0)} total_vram={torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB "
        f"torch={torch.__version__}",
        flush=True,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ---- Data (tokenize + mask prompt tokens) ----
    train_ds, train_stats = load_dataset_file(args.train_file, tokenizer, args.max_length, "train")
    if len(train_ds) == 0:
        print("[ERROR] No usable training examples after tokenization/filtering.", flush=True)
        return 2
    eval_ds = None
    val_stats = None
    if args.validation_file:
        val_path = Path(args.validation_file)
        if val_path.exists():
            eval_ds, val_stats = load_dataset_file(args.validation_file, tokenizer, args.max_length, "validation")
            if len(eval_ds) == 0:
                print("[DATA][validation] WARN no usable validation examples, eval disabled", flush=True)
                eval_ds = None
        else:
            print(f"[DATA][validation] WARN file not found: {args.validation_file}, eval disabled", flush=True)

    data_report = {"train": train_stats, "validation": val_stats}
    with (output_dir / "data_stats.json").open("w", encoding="utf-8") as f:
        json.dump(data_report, f, ensure_ascii=False, indent=2)

    # Sanity check: confirm prompt tokens are masked and completion tokens are supervised.
    sample = train_ds[0]
    masked = sum(1 for x in sample["labels"] if x == -100)
    supervised = len(sample["labels"]) - masked
    decoded_sup = tokenizer.decode([t for t, l in zip(sample["input_ids"], sample["labels"]) if l != -100])
    print(
        f"[DATA][check] example0 len={len(sample['input_ids'])} masked={masked} supervised={supervised} "
        f"supervised_text={decoded_sup[:120]!r}",
        flush=True,
    )

    # ---- Model: 4-bit NF4 double quant, bf16 compute ----
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_storage=torch.bfloat16,
    )
    import transformers as _tf

    tf_major = int(_tf.__version__.split(".")[0])
    dtype_kw = {"dtype": torch.bfloat16} if tf_major >= 5 else {"torch_dtype": torch.bfloat16}
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map="auto",
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
        **dtype_kw,
    )
    model.config.use_cache = False
    log_vram("after_model_load")

    # Gradient checkpointing is enabled through TrainingArguments below.
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_config)
    if args.initial_adapter:
        if args.resume_from_checkpoint:
            raise ValueError("Cannot combine adapter initialization and resume")
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict, get_peft_model_state_dict
        from workflow import check_matrices, sha

        initial = Path(args.initial_adapter)
        check_matrices(initial)
        original = load_file(str(initial), device="cpu")
        set_peft_model_state_dict(model, original)
        loaded = get_peft_model_state_dict(model)
        if set(original) != set(loaded) or any(
            not torch.equal(loaded[k].detach().cpu().float(), t.float())
            for k, t in original.items()
        ):
            raise ValueError("LoRA initialization mismatch")
        print(f"[INIT] verified {len(loaded)} tensors from {sha(initial)}", flush=True)
        del original, loaded
    trainable, total = model.get_nb_trainable_parameters()
    print(
        f"[MODEL] LoRA r={args.lora_r} alpha={args.lora_alpha} dropout={args.lora_dropout} "
        f"trainable={trainable:,}/{total:,} ({100.0 * trainable / max(total, 1):.2f}%)",
        flush=True,
    )

    # ---- Train config ----
    eval_enabled = eval_ds is not None and args.eval_steps > 0
    if eval_enabled:
        eval_steps = args.eval_steps
    elif eval_ds is not None:
        # Eval only at the end when periodic eval is disabled.
        eval_steps = None

    # transformers>=5.x removed `warmup_ratio`: `warmup_steps` also accepts a
    # float ratio in [0, 1). Detect which one SFTConfig accepts.
    import dataclasses as _dc
    _sft_fields = {f.name for f in _dc.fields(SFTConfig)}
    if "warmup_ratio" in _sft_fields:
        _warmup_kw = {"warmup_ratio": args.warmup_ratio}
    else:
        _warmup_kw = {"warmup_steps": args.warmup_ratio}

    sft_kwargs: dict[str, Any] = dict(
        output_dir=str(output_dir),
        max_length=args.max_length,
        packing=False,
        completion_only_loss=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        **_warmup_kw,
        lr_scheduler_type=args.lr_scheduler_type,
        max_grad_norm=args.max_grad_norm,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=(None if args.save_total_limit <= 0 else args.save_total_limit),
        eval_strategy="steps" if eval_enabled else "no",
        eval_steps=eval_steps if eval_enabled else None,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=0,
        dataloader_pin_memory=True,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        logging_first_step=True,
    )
    # Drop None-valued keys that some TrainingArguments versions reject.
    sft_kwargs = {k: v for k, v in sft_kwargs.items() if v is not None}
    training_args = SFTConfig(**sft_kwargs)
    # Ensure periodic checkpoints don't keep an eval-triggering mismatch.
    print(
        f"[TRAIN] epochs={args.epochs} max_steps={args.max_steps} max_length={args.max_length} "
        f"bs={args.batch_size} grad_accum={args.gradient_accumulation_steps} "
        f"effective_batch={args.batch_size * args.gradient_accumulation_steps} lr={args.lr} "
        f"save_steps={args.save_steps} eval={'on' if eval_enabled else 'off'}",
        flush=True,
    )

    collator = CompletionCollator(tokenizer.pad_token_id)
    vram_cb = VRAMLoggingCallback()
    trainer_common = dict(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        callbacks=[vram_cb],
    )
    try:
        trainer = SFTTrainer(processing_class=tokenizer, **trainer_common)
    except TypeError:
        trainer = SFTTrainer(tokenizer=tokenizer, **trainer_common)

    resume_arg: Any = None
    if args.resume_from_checkpoint:
        resume_arg = True if args.resume_from_checkpoint.lower() == "true" else args.resume_from_checkpoint
        print(f"[RESUME] resume_from_checkpoint={resume_arg}", flush=True)

    t0 = time.time()
    trainer.train(resume_from_checkpoint=resume_arg)
    if args.record_selection:
        if not eval_enabled:
            raise ValueError("Selection needs validation")
        if trainer.state.global_step % args.eval_steps:
            trainer.evaluate()
        losses = {int(x["step"]): float(x["eval_loss"]) for x in trainer.state.log_history
                  if "eval_loss" in x}
        best = min(losses, key=lambda k: (losses[k], k))
        with (output_dir / "selection.json").open("w", encoding="utf8") as f:
            json.dump(dict(losses=losses, best=best), f, indent=2)
    elapsed = time.time() - t0

    # ---- Final adapter ----
    final_dir = output_dir
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    vram_summary = log_vram("final")

    adapter_files = sorted(
        str(p.relative_to(output_dir)) for p in output_dir.glob("*") if p.is_file()
    )
    ckpts = sorted(str(p) for p in output_dir.glob("checkpoint-*") if p.is_dir())
    summary = {
        "elapsed_sec": round(elapsed, 2),
        "global_step": trainer.state.global_step,
        "epoch": trainer.state.epoch,
        "output_dir": str(output_dir),
        "adapter_files": adapter_files,
        "checkpoints": ckpts,
        "vram_peak": {
            "callback_peak_allocated_gb": round(vram_cb.peak_alloc_gb, 3),
            "callback_peak_reserved_gb": round(vram_cb.peak_reserved_gb, 3),
            **vram_summary,
        },
        "data_stats": data_report,
    }
    with (output_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(
        f"[DONE] steps={trainer.state.global_step} elapsed={elapsed:.1f}s "
        f"peak_allocated={vram_cb.peak_alloc_gb:.2f}GB peak_reserved={vram_cb.peak_reserved_gb:.2f}GB "
        f"adapter_dir={final_dir} checkpoints={len(ckpts)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
