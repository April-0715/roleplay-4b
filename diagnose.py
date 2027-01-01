"""Matched preference and open-ended role tests. Run from project root."""

import argparse, json, os, time
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false"
)
from inference import load_base_model, _eos_ids

HINT = (
    "\n请只用角色本人的口吻回复一到三句。先核对已知经历、关系、时间限制和对方的意愿。"
    "遇到与经历冲突的前提直接纠正，不确定时坦白，不要编造共同记忆。只输出回复。"
)


def probes():
    rows = []
    for file in ["fresh.json", "regression.json"]:
        rows.extend(json.loads(Path(file).read_text(encoding="utf-8-sig"))[:18])
    for line in Path("probe.txt").read_text(encoding="utf-8-sig").splitlines():
        cat, card, rel, q, ha, a, hb, b = line.split("|")
        for i, (h, x) in enumerate(((ha, a), (hb, b))):
            context = f"【角色卡】{card}\n【与用户的关系】{rel.split('~')[i if '~' in rel else 0]}\n【相关经历】{h}"
            rows.append(
                dict(
                    category=cat,
                    prompt=[
                        dict(role="system", content=context),
                        dict(role="user", content=q),
                    ],
                    completion=[dict(role="assistant", content=x)],
                )
            )
    assert len(rows) == 54
    for i in range(0, len(rows), 2):
        assert rows[i]["prompt"][-1] == rows[i + 1]["prompt"][-1]
        assert rows[i]["completion"] != rows[i + 1]["completion"]
    return rows


def test(model, tok, hint):
    import torch

    rows = probes()
    if hint:
        for row in rows:
            row["prompt"][0]["content"] += HINT
    prompts = [
        tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
        for r in rows
    ]
    pairs = []
    for i, p in enumerate(prompts):
        prefix = tok(p, add_special_tokens=False)["input_ids"]
        for idx in [i, i ^ 1]:
            full = tok.apply_chat_template(
                rows[i]["prompt"] + rows[idx]["completion"], tokenize=False
            )
            ids = tok(full, add_special_tokens=False)["input_ids"]
            assert ids[: len(prefix)] == prefix
            end = ids.index(tok.eos_token_id, len(prefix)) + 1
            pairs.append((ids[:end], len(prefix)))
    loss = []
    with torch.inference_mode():
        for j in range(0, len(pairs), 8):
            batch = pairs[j : j + 8]
            width = max(len(x) for x, n in batch)
            t = lambda a: torch.tensor(a, device="cuda")
            ids = t([x + [tok.pad_token_id] * (width - len(x)) for x, n in batch])
            mask = t([[1] * len(x) + [0] * (width - len(x)) for x, n in batch])
            y = t([[-100] * n + x[n:] + [-100] * (width - len(x)) for x, n in batch])[
                :, 1:
            ]
            logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[
                :, :-1
            ]
            active = y != -100
            vals = torch.nn.functional.cross_entropy(
                logits[active].float(), y[active], reduction="none"
            )
            loss.extend(z.mean().item() for z in vals.split(active.sum(1).tolist()))
            del logits
        margins = [round(loss[i + 1] - loss[i], 5) for i in range(0, len(loss), 2)]
        eos = _eos_ids(model, tok)
        replies = []
        for j in range(36, 54, 6):
            enc = tok(
                prompts[j : j + 6],
                padding=True,
                return_tensors="pt",
                add_special_tokens=False,
            ).to("cuda")
            seq = model.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=96,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos,
            )
            for ids in seq[:, enc.input_ids.shape[1] :].tolist():
                replies.append(
                    dict(
                        text=tok.decode(ids, skip_special_tokens=True).strip(),
                        stop=any(x in eos for x in ids),
                    )
                )
    return dict(
        margins=margins,
        correct=sum(x > 0 for x in margins),
        both=sum(min(margins[i : i + 2]) > 0 for i in range(0, len(margins), 2)),
        interaction=sum(sum(margins[i : i + 2]) > 0 for i in range(0, len(margins), 2)),
        replies=replies,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument(
        "--adapter", action="append", default=[], help="name=path, repeatable"
    )
    p.add_argument("--hint", nargs="*", default=["base", "v3"])
    p.add_argument("--out", default="run-results.json")
    args = p.parse_args()
    import torch
    from peft import PeftModel

    torch.manual_seed(42)
    model, tok, _ = load_base_model(args.model)
    results = {}
    for k, spec in enumerate(["base="] + args.adapter):
        name, path = spec.split("=", 1)
        if k == 1:
            model = PeftModel.from_pretrained(
                model, path, adapter_name=name, is_trainable=False
            )
        elif k > 1:
            model.load_adapter(path, adapter_name=name, is_trainable=False)
        if k:
            model.set_adapter(name)
            assert model.active_adapter == name
        model.eval()
        for h in [False, True] if name in args.hint else [False]:
            label = name + ("_hint" if h else "")
            print(time.ctime(), label, flush=True)
            result = test(model, tok, h)
            results[label] = result
            print(
                label,
                result["correct"],
                result["both"],
                result["interaction"],
                flush=True,
            )
            Path(args.out).write_text(
                json.dumps(results, ensure_ascii=False, indent=2), encoding="utf8"
            )
