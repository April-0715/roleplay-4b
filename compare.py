from pathlib import Path
import os, json, random, time, hashlib, statistics

os.environ.update(
    HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO", TOKENIZERS_PARALLELISM="false"
)
from workflow import check, ROOT


def read(f):
    return [
        json.loads(x)
        for x in Path(f).read_text(encoding="utf8").splitlines()
        if x.strip()
    ]


def prep():
    return [
        json.loads((ROOT / name).read_text(encoding="utf8"))
        for name in ("fresh.json", "regression.json")
    ]


def repeat_stats(text, n=8):
    from collections import Counter

    grams = Counter(text[i : i + n] for i in range(len(text) - n + 1))
    return (
        len(grams) / sum(grams.values()) if grams else 1,
        max(grams.values(), default=1),
        len(grams),
    )


def save(f, x):
    Path(f).write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf8")


def stats(res):
    return dict(
        mean=round(statistics.mean(x["chars"] for x in res), 2),
        median=statistics.median(x["chars"] for x in res),
        short10=sum(x["chars"] <= 10 for x in res),
        stops=sum(x["stopped"] for x in res),
        loops=sum(x["loop"] for x in res),
        empty=sum(not x["reply"] for x in res),
        identical_pairs=[
            i + 1 for i in range(0, 18, 2) if res[i]["reply"] == res[i + 1]["reply"]
        ],
    )


def compare():
    fresh, reg = prep()
    data = fresh + reg
    import inference as ev, torch
    from peft import PeftModel
    from train import tokenize_example
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "comparison")
    args = ap.parse_args()
    args.model = str(Path(args.model).resolve())
    args.out.mkdir(parents=True, exist_ok=False)
    os.chdir(args.out)
    torch.manual_seed(42)
    base, tok, meta = ev.load_base_model(args.model)
    adapters = dict(
        first=ROOT / "versions/v0.1.0",
        second=ROOT / "versions/v0.2.0",
        third=ROOT / "versions/v0.3.0",
    )
    for folder in adapters.values():
        check(folder.name, folder / "adapter_model.safetensors")
    model = PeftModel.from_pretrained(
        base, str(adapters["first"]), adapter_name="first", is_trainable=False
    )
    for tag in ["second", "third"]:
        model.load_adapter(str(adapters[tag]), adapter_name=tag, is_trainable=False)
    eos = ev._eos_ids(model, tok)

    @torch.inference_mode()
    def score(dataset):
        loss = correct = count = 0
        for start in range(0, len(dataset), 6):
            batch = [
                tokenize_example(x, tok, 512)[0] for x in dataset[start : start + 6]
            ]
            size = max(len(x["input_ids"]) for x in batch)

            def pad(key, v):
                return torch.tensor(
                    [x[key] + [v] * (size - len(x[key])) for x in batch], device="cuda"
                )

            logits = model(
                input_ids=pad("input_ids", tok.pad_token_id),
                attention_mask=pad("attention_mask", 0),
                use_cache=False,
            ).logits
            y = pad("labels", -100)[:, 1:]
            mask = y != -100
            z = logits[:, :-1][mask].float()
            y = y[mask]
            loss += torch.nn.functional.cross_entropy(z, y, reduction="sum").item()
            count += y.numel()
            correct += (z.argmax(-1) == y).sum().item()
        return dict(
            tokens=count, nll=round(loss / count, 5), accuracy=round(correct / count, 5)
        )

    results = {}
    summary = {}
    for tag in adapters:
        model.set_adapter(tag)
        model.eval()
        assert model.active_adapter == tag
        t = time.time()
        metrics = dict(
            validation=score(read(ROOT / "data/validation.jsonl")),
            referenceFresh=score(fresh),
            referenceRegression=score(reg),
        )
        print(tag, "loss complete", time.ctime(), flush=True)
        res = []
        for start in range(0, len(data), 6):
            prompts = [
                tok.apply_chat_template(
                    d["prompt"], tokenize=False, add_generation_prompt=True
                )
                for d in data[start : start + 6]
            ]
            enc = tok(
                prompts, padding=True, add_special_tokens=False, return_tensors="pt"
            ).to("cuda")
            with torch.inference_mode():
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
                stop = next(
                    (i for i, tokid in enumerate(tokens) if tokid in eos), len(tokens)
                )
                answer = ev.clean_reply(
                    tok.decode(tokens[:stop], skip_special_tokens=True)
                )
                ratio, mc, _ = repeat_stats(answer)
                res.append(
                    dict(
                        id=len(res) + 1,
                        reply=answer,
                        stopped=stop < len(tokens),
                        chars=len(answer),
                        loop=bool(mc >= 4 or ratio < 0.80),
                        tokens=stop,
                    )
                )
            print(tag, len(res), time.ctime(), flush=True)
            save(tag + ".json", res)
        results[tag] = res
        metrics.update(
            sha256=hashlib.sha256(
                (adapters[tag] / "adapter_model.safetensors").read_bytes()
            ).hexdigest(),
            elapsed=round(time.time() - t, 1),
            fresh=stats(res[:36]),
            regression=stats(res[36:]),
        )
        summary[tag] = metrics
        save("metrics.json", dict(meta=meta, results=summary))
    key = {}
    r = random.Random(88113)
    lines = [
        "# 三版匿名评测",
        "第 1–36 题为新题，第 37–72 题为旧题。每题独立随机排列。",
    ]
    for i, d in enumerate(data):
        order = r.sample(list(adapters), 3)
        key[str(i + 1)] = dict(zip("ABC", order))
        lines.extend(
            [
                f"## {i + 1} · " + d["category"],
                "  \n".join(x["content"].replace("\n", "  \n") for x in d["prompt"]),
                "目标　" + d["criterion"],
            ]
        )
        for label, tag in key[str(i + 1)].items():
            lines.append(f"**{label}**　" + results[tag][i]["reply"])
    save("key.json", key)
    Path("blind.md").write_text("\n\n".join(lines), encoding="utf8")


if __name__ == "__main__":
    compare()
