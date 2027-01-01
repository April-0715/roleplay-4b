"""Summarize diagnostic runs without importing the training stack."""

import json, sys
from pathlib import Path

runs = json.loads(
    Path(sys.argv[1] if len(sys.argv) > 1 else "results.json").read_text(
        encoding="utf8"
    )
)
for key, row in runs.items():
    m = row["margins"]
    assert len(m) == 54
    both = sum(min(m[i : i + 2]) > 0 for i in range(0, 54, 2))
    flip = sum(m[i] + m[i + 1] > 0 for i in range(0, 54, 2))
    assert both == row["both"] and flip == row["interaction"]
    print(
        key,
        dict(
            prefer=sum(x > 0 for x in m),
            both=both,
            shift=flip,
            blocks=[sum(x > 0 for x in m[i : i + 18]) for i in (0, 18, 36)],
            stopped=sum(r["stop"] for r in row["replies"]),
        ),
    )
