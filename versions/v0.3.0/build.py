import json, random, statistics, hashlib
from collections import Counter
from pathlib import Path

root = Path(__file__).resolve().parent
old = root.parents[1]
prev = root.parent / "v0.2.0"


def read(f):
    return [
        json.loads(l)
        for l in f.read_text(encoding="utf-8-sig").splitlines()
        if l.strip()
    ]


def msg(r, s):
    return dict(role=r, content=s)


def answer(r):
    return r["completion"][0]["content"]


rows = []


def build():
    prior = list(zip(read(prev / "index.jsonl"), read(prev / "train.jsonl")))
    for cat, num in [("literature", 30), ("daily", 50), ("memory", 20)]:
        for g in range(1, num + 1):
            group = [
                (i, r)
                for i, (m, r) in enumerate(prior, 1)
                if m["category"] == cat and m["group"] == g
            ]
            assert len(group) == 5
            if cat != "literature":
                group = sorted(group, key=lambda x: len(answer(x[1])), reverse=True)
                group = [group[0], group[1 + (g % 4)]]
            for line, r in group:
                rows.append(
                    (dict(category=cat, source="v0.2.0", group=g, line=line), r)
                )
    for cat, k in [("daily", 3), ("memory", 2)]:
        for n, line in enumerate(
            (root / (cat + ".txt")).read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            axis, card, scene, rel, q, q2, *rest = line.split("|")
            history = rest.pop(0) if len(rest) % 2 else ""
            assert (
                len(rest) == 2 * k
                and {"关系": rel, "人格": card, "经历": history}[axis].count("~")
                == k - 1
            ), (n, line)
            for j in range(k):

                def pick(s):
                    return s.split("~")[j] if "~" in s else s

                system = f"【角色卡】{pick(card)}。\n【场景】手机私聊。{scene}。\n【与用户的关系】{pick(rel)}。"
                if history:
                    system += "\n【相关经历】" + pick(history) + "。"
                p = [msg("system", system)]
                for t, question in enumerate([q, q2]):
                    a = rest[2 * j + t]
                    record = dict(
                        prompt=p + [msg("user", question)],
                        completion=[msg("assistant", a)],
                    )
                    rows.append(
                        (
                            dict(
                                category=cat,
                                source="v0.3.0",
                                axis=axis,
                                group=n,
                                branch=j + 1,
                                turn=t + 1,
                            ),
                            record,
                        )
                    )
                    p = record["prompt"] + record["completion"]
    random.Random(42).shuffle(rows)
    assert Counter(m["category"] for m, r in rows) == dict(
        literature=150, daily=250, memory=100
    )
    assert (
        len(set(answer(r) for m, r in rows))
        == len(set(str(r["prompt"]) for m, r in rows))
        == 500
    )
    test = read(old / "data/validation.jsonl") + json.loads(
        (old / "regression.json").read_text(encoding="utf8")
    )
    for fn in (
        answer,
        lambda r: r["prompt"][-1]["content"],
        lambda r: str(r["prompt"]),
    ):
        common = {fn(r) for m, r in rows} & {fn(r) for r in test}
        assert not common, common
    for i, f in enumerate(["index", "train"]):
        (root / (f + ".jsonl")).write_text(
            "".join(json.dumps(pair[i], ensure_ascii=False) + "\n" for pair in rows),
            encoding="utf8",
            newline="\n",
        )
    lengths = [len(answer(r)) for m, r in rows]
    info = dict(
        rows=len(rows),
        origin=Counter(m["source"] for m, r in rows),
        category=Counter(m["category"] for m, r in rows),
        axis=Counter(m["axis"] for m, r in rows if "axis" in m),
        mean=statistics.mean(lengths),
        median=statistics.median(lengths),
        short10=sum(x <= 10 for x in lengths),
        history=sum(len(r["prompt"]) > 2 for _, r in rows),
        sha256=hashlib.sha256((root / "train.jsonl").read_bytes()).hexdigest(),
    )
    print(info)


if __name__ == "__main__":
    build()
