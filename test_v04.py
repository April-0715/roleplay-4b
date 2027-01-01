"""Checks for the v0.4.0 paired training data and held-out probes."""

import unittest
from ablation.build import read, D, R, pairs, hinted
from workflow import sha, load
from diagnose import probes


class DataTests(unittest.TestCase):
    def test_data(self):
        train = read(D / "train.jsonl")
        self.assertEqual(1000, len(train))
        self.assertEqual(len(set(r["completion"][0]["content"] for r in train)), 1000)
        self.assertEqual(load(D / "audit.json")["sha256"], sha(D / "train.jsonl"))
        self.assertEqual(
            read(D / "validation.jsonl"), list(map(hinted, pairs("validation")))
        )
        self.assertEqual(len(pairs("validation")), 30)
        for row in train + read(D / "validation.jsonl"):
            self.assertTrue(
                row["prompt"][0]["content"].startswith(
                    (D / "prompt.txt").read_text(encoding="utf-8-sig").strip()
                )
            )
            self.assertEqual(
                [x["role"] for x in row["prompt"] + row["completion"]],
                ["system"] + ["user", "assistant"] * (len(row["prompt"]) // 2),
            )

    def test_split(self):
        previous = [
            r for i in (1, 2, 3) for r in read(R / f"versions/v0.{i}.0/train.jsonl")
        ]
        past = (
            previous
            + read(R / "data/validation.jsonl")
            + load(R / "fresh.json")
            + load(R / "regression.json")
            + probes()
        )
        held = pairs("test")
        self.assertEqual(len(held), 36)
        for i in range(0, 36, 2):
            a, b = held[i : i + 2]
            self.assertEqual(a["prompt"][-1], b["prompt"][-1])
            self.assertNotEqual(a["completion"], b["completion"])
            self.assertEqual(
                sum(
                    x != y
                    for x, y in zip(
                        a["prompt"][0]["content"].splitlines(),
                        b["prompt"][0]["content"].splitlines(),
                        strict=True,
                    )
                ),
                1,
            )
        for key in (
            lambda r: r["prompt"][-1]["content"],
            lambda r: r["completion"][0]["content"],
        ):
            used = set(map(key, past + read(D / "train.jsonl")))
            for group in [pairs("validation"), held]:
                self.assertFalse(used & set(map(key, group)))
                used.update(map(key, group))


if __name__ == "__main__":
    unittest.main()
