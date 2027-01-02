import json
import unittest
from pathlib import Path

from compare import prep
from diagnose import probes
from workflow import ROOT, check, commands, load


class ArchiveTests(unittest.TestCase):
    def test_manifests(self):
        for ver in ["v0.1.0", "v0.2.0", "v0.3.0", "v0.4.0-A", "v0.4.0-B"]:
            matrix = ROOT / "versions" / ver / "adapter_model.safetensors"
            manifest = check(ver, matrix if matrix.exists() else None)
            plan = list(commands(ver, Path("base"), Path("output")))
            self.assertEqual(len(plan), len(manifest["recipe"]["epochs"]))
            self.assertEqual(manifest["matrices"], 504)
            cfg = load(matrix.with_name("adapter_config.json"))
            self.assertEqual(cfg["r"], 8)
            self.assertEqual(
                cfg["base_model_name_or_path"], "Qwen/Qwen3-4B-Instruct-2507"
            )
            self.assertIsNone(cfg["modules_to_save"])

    def test_holdout(self):
        fresh, reg = prep()
        self.assertEqual((len(fresh), len(reg), len(probes())), (36, 36, 54))
        questions = {r["prompt"][-1]["content"] for r in fresh + reg + probes()}
        for file in (ROOT / "versions").glob("*/train.jsonl"):
            train = {
                json.loads(line)["prompt"][-1]["content"]
                for line in file.read_text(encoding="utf8").splitlines()
            }
            self.assertFalse(questions & train, file)

    def test_metrics(self):
        runs = load(ROOT / "results.json")
        for x in runs.values():
            m = x["margins"]
            self.assertEqual(len(m), 54)
            self.assertEqual(len(x["replies"]), 18)
            self.assertEqual(x["correct"], sum(z > 0 for z in m))
            self.assertEqual(
                x["both"], sum(min(m[i : i + 2]) > 0 for i in range(0, 54, 2))
            )


if __name__ == "__main__":
    unittest.main()
