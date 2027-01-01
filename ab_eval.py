"""Paired preference and free generation for three baselines and two treatment arms."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import inference as ev
from ablation.build import hinted, pairs
from compare import repeat_stats
from workflow import ROOT, check, sha

TAGS = ["v0.1.0", "v0.2.0", "v0.3.0", "v0.4.0-A", "v0.4.0-B"]
MODES = ["plain", "guided"]


def dump(p, x):
    p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2) + "\n").encode())


def encode(tok, rows):
    ids = []
    for i, r in enumerate(rows):
        prefix = tok.apply_chat_template(
            r["prompt"], tokenize=False, add_generation_prompt=True
        )
        p = tok(prefix, add_special_tokens=False)["input_ids"]
        for n in [i, i ^ 1]:
            full = tok.apply_chat_template(
                r["prompt"] + rows[n]["completion"], tokenize=False
            )
            tokens = tok(full, add_special_tokens=False)["input_ids"]
            assert tokens[: len(p)] == p
            end = tokens.index(tok.eos_token_id, len(p)) + 1
            assert end <= 512
            ids.append((tokens[:end], len(p)))
    return ids


def score(model, tok, rows):
    import torch

    loss = []
    count = []
    enc = encode(tok, rows)
    for start in range(0, len(enc), 6):
        chunk = enc[start : start + 6]
        w = max(len(x) for x, n in chunk)

        def gpu(x):
            return torch.tensor(x, dtype=torch.long, device="cuda")

        ids = gpu([x + [tok.pad_token_id] * (w - len(x)) for x, n in chunk])
        mask = gpu([[1] * len(x) + [0] * (w - len(x)) for x, n in chunk])
        y = gpu([[-100] * n + x[n:] + [-100] * (w - len(x)) for x, n in chunk])[:, 1:]
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[
            :, :-1
        ]
        keep = y != -100
        values = torch.nn.functional.cross_entropy(
            logits[keep].float(), y[keep], reduction="none"
        )
        for s in values.split(keep.sum(dim=1).tolist()):
            loss.append(s.mean().item())
            count.append(s.numel())
        del logits
    margins = [round(loss[i + 1] - loss[i], 6) for i in range(0, len(loss), 2)]
    return {
        "nll": round(
            sum(l * n for l, n in zip(loss[::2], count[::2])) / sum(count[::2]), 6
        ),
        "margins": margins,
        "correct": sum(z > 0 for z in margins),
        "both": sum(min(margins[i : i + 2]) > 0 for i in range(0, len(margins), 2)),
    }


def generate(model, tok, rows):
    eos = ev._eos_ids(model, tok)
    res = []
    for i in range(0, len(rows), 6):
        prompts = [
            tok.apply_chat_template(
                r["prompt"], tokenize=False, add_generation_prompt=True
            )
            for r in rows[i : i + 6]
        ]
        enc = tok(
            prompts, padding=True, return_tensors="pt", add_special_tokens=False
        ).to("cuda")
        seq = model.generate(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            max_new_tokens=96,
            do_sample=False,
            top_p=None,
            temperature=None,
            top_k=None,
            repetition_penalty=1.0,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos,
        )
        for tokens in seq[:, enc.input_ids.shape[1] :].tolist():
            stop = next((j for j, t in enumerate(tokens) if t in eos), len(tokens))
            ans = ev.clean_reply(tok.decode(tokens[:stop], skip_special_tokens=True))
            ratio, mc, _ = repeat_stats(ans)
            res.append(
                {
                    "reply": ans,
                    "stopped": stop < len(tokens),
                    "loop": mc >= 4 or ratio < 0.8,
                    "tokens": stop,
                }
            )
    return res


def blind(results, out):
    rnd = random.Random(40407)
    keys = []
    text = []
    for i, r in enumerate(pairs("test")):
        order = rnd.sample(TAGS, len(TAGS))
        keys.append(order)
        text.append(
            str(i + 1)
            + " "
            + r["prompt"][0]["content"].replace("\n", " ")
            + " "
            + r["prompt"][1]["content"]
        )
        for letter, tag in zip("ABCDE", order):
            text.append(
                letter
                + " "
                + results[tag]["guided"]["replies"][i]["reply"].replace("\n", " ")
            )
    dump(out / "key.json", keys)
    (out / "blind.txt").write_bytes(("\n".join(text) + "\n").encode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs/ab-eval")
    a = p.parse_args()
    folders = [ROOT / "versions" / tag for tag in TAGS]
    for tag, d in zip(TAGS, folders):
        check(tag, d / "adapter_model.safetensors")
    a.out.mkdir(parents=True, exist_ok=False)
    import torch
    from peft import PeftModel

    torch.manual_seed(42)
    base, tok, _meta = ev.load_base_model(a.model)
    model = PeftModel.from_pretrained(
        base, str(folders[0]), adapter_name="ver0", is_trainable=False
    )
    results = {}
    for j, (tag, d) in enumerate(zip(TAGS, folders)):
        name = f"ver{j}"
        if j:
            model.load_adapter(str(d), adapter_name=name, is_trainable=False)
        model.set_adapter(name)
        model.eval()
        assert model.active_adapter == name
        results[tag] = {"sha256": sha(d / "adapter_model.safetensors")}
        for mode in MODES:
            rows = pairs("test")
            if mode == "guided":
                rows = list(map(hinted, rows))
            print(time.ctime(), tag, mode, flush=True)
            with torch.inference_mode():
                s = score(model, tok, rows)
                replies = generate(model, tok, rows)
            s.update(
                mean_chars=round(statistics.mean(len(x["reply"]) for x in replies), 2),
                stops=sum(x["stopped"] for x in replies),
                loops=sum(x["loop"] for x in replies),
                empty=sum(not x["reply"] for x in replies),
                replies=replies,
            )
            results[tag][mode] = s
            dump(a.out / "outputs.json", results)
    blind(results, a.out)
    print("Complete", time.ctime(), flush=True)


if __name__ == "__main__":
    main()
