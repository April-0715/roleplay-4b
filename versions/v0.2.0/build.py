import json, random, statistics, hashlib
from pathlib import Path
from collections import Counter

out = Path(__file__).resolve().parent
src = out


def load(f):
    return [
        json.loads(l)
        for l in f.read_text(encoding="utf-8-sig").splitlines()
        if l.strip()
    ]


def lines(f):
    return [
        l.split("|")
        for l in (out / f).read_text(encoding="utf-8-sig").splitlines()
        if l.strip()
    ]


def message(r, t):
    return {"role": r, "content": t}


def emit(cat, n, t, p, q, a):
    rows.append(
        (
            dict(category=cat, group=n, turn=t),
            dict(prompt=p + [message("user", q)], completion=[message("assistant", a)]),
        )
    )


rows = []
lit = load(src / "corpus.jsonl")
for n, l in enumerate(lines("extensions.txt"), 1):
    a, b = lit[n * 2 - 2 : n * 2]
    for k, record in enumerate([a, b]):
        rows.append((dict(category="literature", group=n, turn="AB"[k]), record))
    for i, r in enumerate((a, b, a)):
        emit(
            "literature",
            n,
            "ABA"[i] + str(i + 1),
            r["prompt"] + r["completion"],
            *l[i * 2 : i * 2 + 2],
        )
for cat in ("daily", "memory"):
    for n, (card, rel, scene, *turns) in enumerate(lines(cat + ".txt"), 1):
        assert len(turns) == 10
        system = (
            f"【角色卡】{card}。\n【场景】手机私聊。\n【与用户的关系】{rel}。\n【"
            + ("相关经历" if cat == "memory" else "当前情况")
            + "】"
            + scene
            + "。"
        )
        p = [message("system", system)]
        for i, (q, a) in enumerate(zip(turns[::2], turns[1::2]), 1):
            emit(cat, n, i, p, q, a)
            p = p + [message("user", q), message("assistant", a)]
random.Random(42).shuffle(rows)
cats = Counter(m["category"] for m, r in rows)
assert cats == dict(literature=150, daily=250, memory=100)
answers = [r["completion"][0]["content"] for m, r in rows]
print(cats, statistics.mean(map(len, answers)), Counter(answers).most_common(3))
assert (
    len(set(answers))
    == len(set(json.dumps(r["prompt"], ensure_ascii=False) for m, r in rows))
    == 500
)
for m, r in rows:
    msgs = r["prompt"] + r["completion"]
    assert all(
        x["content"].strip()
        and x["role"] == ("system" if i == 0 else "user" if i % 2 else "assistant")
        for i, x in enumerate(msgs)
    )
for f, idx in [("train", 1), ("index", 0)]:
    (out / (f + ".jsonl")).write_text(
        "".join(json.dumps(pair[idx], ensure_ascii=False) + "\n" for pair in rows),
        encoding="utf8",
        newline="\n",
    )
print(hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest())
