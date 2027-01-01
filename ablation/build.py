from pathlib import Path
import json, hashlib, random, statistics
from collections import Counter

D = Path(__file__).resolve().parent
R = D.parent


def read(p):
    return [
        json.loads(l) for l in p.read_text(encoding="utf8").splitlines() if l.strip()
    ]


def fields(name):
    for n, l in enumerate(
        (D / (name + ".txt")).read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        yield n, l.split("|")


def msg(role, content):
    return dict(role=role, content=content)


def sysmsg(card, rel, scene):
    return msg(
        "system",
        f"【角色卡】{card}。\n【与用户的关系】{rel}。\n【当前情况与已知经历】{scene}。",
    )


def record(p, q, a):
    return dict(prompt=p + [msg("user", q)], completion=[msg("assistant", a)])


def hinted(r):
    ins = (D / "prompt.txt").read_text(encoding="utf-8-sig").strip()
    return {
        **r,
        "prompt": [msg("system", ins + "\n" + r["prompt"][0]["content"])]
        + r["prompt"][1:],
    }


def save(file, items):
    (D / file).write_bytes(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items).encode()
    )


def pairs(name):
    out = []
    for n, (card, rel, h, q, a, b) in fields(name):
        assert (card + rel + h).count("~") == 1
        for j, ans in enumerate([a, b]):
            sel = lambda x: x.split("~")[j] if "~" in x else x
            out.append(record([sysmsg(sel(card), sel(rel), sel(h))], q, ans))
    return out


def build():
    allrows = []
    books = Counter()

    def add(r, cat, src, n, **extra):
        allrows.append((r, dict(category=cat, source=src, line=n, **extra)))

    vs = R / "versions"
    tr = [read(vs / f"v0.{i}.0/train.jsonl") for i in (1, 2, 3)]
    for j, r in enumerate(tr[0]):
        if j % 16 in (0, 1, 2, 3, 11):
            add(r, "通用", "v0.1.0", j + 1)
        if j % 16 in (4, 5, 9, 12, 13):
            add(r, "人格", "v0.1.0", j + 1)
    sources = read(vs / "v0.2.0/sources.jsonl")
    for n, (r, m) in enumerate(zip(tr[1], read(vs / "v0.2.0/index.jsonl")), 1):
        if m["category"] == "literature":
            if m["group"] not in [
                1,
                2,
                3,
                4,
                5,
                6,
                7,
                16,
                17,
                18,
                19,
                20,
                21,
                22,
                23,
                24,
                25,
                26,
                30,
            ]:
                continue
            name = sources[m["group"] - 1]["book"]
            books[name] += 1
            add(r, "文学", "v0.2.0", n, book=name, group=m["group"])
        else:
            add(r, {"memory": "认知", "daily": "日常"}[m["category"]], "v0.2.0", n)
    for n, (r, m) in enumerate(zip(tr[2], read(vs / "v0.3.0/index.jsonl")), 1):
        if m["source"] == "v0.3.0" and m["category"] == "daily":
            add(r, "人格", "v0.3.0", n)
    for file, cat in [("stories", "文学"), ("care", "陪伴"), ("facts", "认知")]:
        for n, l in fields(file):
            extra = {}
            if file == "stories":
                book, loc, *l = l
                books[book] += 5
                extra = dict(book=book, location=loc)
            assert len(l) == 13, (file, n)
            card, rel, h, *turns = l
            p = [sysmsg(card, rel, h)]
            for i, (q, a) in enumerate(zip(turns[::2], turns[1::2]), 1):
                if file == "facts":
                    r = record([sysmsg(card, rel, q)], h, a)
                else:
                    r = record(p, q, a)
                    p = r["prompt"] + r["completion"]
                add(r, cat, file, n, turn=i, **extra)
    random.Random(42).shuffle(allrows)
    rows, idx = zip(*allrows)
    cats = Counter(m["category"] for m in idx)
    print(cats, books)
    assert cats == {
        "文学": 200,
        "认知": 150,
        "陪伴": 150,
        "日常": 250,
        "通用": 50,
        "人格": 200,
    }
    val = pairs("validation")
    reserve = (
        json.loads((R / "fresh.json").read_text(encoding="utf8"))
        + json.loads((R / "regression.json").read_text(encoding="utf8"))
        + read(R / "data/validation.jsonl")
    )
    answer = lambda x: x["completion"][0]["content"]
    question = lambda x: x["prompt"][-1]["content"]
    for fn in (answer, lambda x: str(x["prompt"])):
        dup = [k for k, v in Counter(map(fn, rows)).items() if v > 1]
        assert not dup, dup
    for fn in (answer, question):
        overlap = set(map(fn, rows)) & set(map(fn, val + reserve))
        assert not overlap, overlap
    save("train.jsonl", map(hinted, rows))
    save("index.jsonl", idx)
    save("validation.jsonl", map(hinted, val))
    summary = dict(
        roles=cats,
        books=books,
        mean_chars=statistics.mean(len(answer(r)) for r in rows),
        history=sum(len(r["prompt"]) > 2 for r in rows),
        overlap_before_prompt=[len(set(map(str, rows)) & set(map(str, t))) for t in tr],
        sha256=hashlib.sha256((D / "train.jsonl").read_bytes()).hexdigest(),
    )
    (D / "audit.json").write_bytes(
        (json.dumps(summary, ensure_ascii=False, indent=2) + "\n").encode()
    )
    print(summary)


if __name__ == "__main__":
    build()
