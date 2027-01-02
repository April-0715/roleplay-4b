"""Verify the v0.4.0 archives without a GPU or downloaded weights."""

import unittest

from ab_eval import MODES, TAGS
from ab_report import render
from compare import repeat_stats
from workflow import ROOT, commands, load

REPORT = ROOT / "reports/v0.4.0"


class ReleaseTests(unittest.TestCase):
    def test_selection(self):
        training = load(REPORT / "training.json")
        plans = []
        for tag in TAGS[-2:]:
            data = training[tag]
            recipe = load(ROOT / "versions" / tag / "manifest.json")["recipe"]
            self.assertEqual(data["global_step"], 125)
            self.assertEqual(data["epoch"], 1)
            self.assertEqual(
                set(map(int, data["losses"])), set(range(15, 121, 15)) | {125}
            )
            best = min((x, int(i)) for i, x in data["losses"].items())[1]
            self.assertEqual(best, recipe["chosen_step"])
            self.assertEqual(best, data["best"])
            plans.append(next(commands(tag, ROOT / "base", ROOT / "out")))
        self.assertEqual(plans[0], plans[1][:-2])
        self.assertEqual(
            plans[1][-2:],
            [
                "--initial-adapter",
                str(ROOT / "versions/v0.3.0/adapter_model.safetensors"),
            ],
        )

    def test_tables(self):
        self.assertEqual(
            render(REPORT), (REPORT / "comparison.md").read_text(encoding="utf8")
        )
        outputs = load(REPORT / "outputs.json")
        for tag in TAGS:
            digest = load(ROOT / "versions" / tag / "manifest.json")["adapter_sha256"]
            self.assertEqual(outputs[tag]["sha256"], digest)
            for mode in MODES:
                x = outputs[tag][mode]
                margins = x["margins"]
                self.assertEqual(len(margins), 36)
                self.assertEqual(x["correct"], sum(z > 0 for z in margins))
                self.assertEqual(
                    x["both"], sum(min(margins[i : i + 2]) > 0 for i in range(0, 36, 2))
                )
                rows = x["replies"]
                self.assertEqual(len(rows), 36)
                for row in rows:
                    ratio, mc, _ = repeat_stats(row["reply"])
                    self.assertEqual(row["loop"], mc >= 4 or ratio < 0.8)
                    self.assertEqual(row["stopped"], row["tokens"] < 96)
                self.assertEqual(x["stops"], sum(r["stopped"] for r in rows))
                self.assertEqual(x["loops"], sum(r["loop"] for r in rows))
                self.assertEqual(x["empty"], sum(not r["reply"] for r in rows))
                self.assertEqual(
                    x["mean_chars"], round(sum(len(r["reply"]) for r in rows) / 36, 2)
                )
