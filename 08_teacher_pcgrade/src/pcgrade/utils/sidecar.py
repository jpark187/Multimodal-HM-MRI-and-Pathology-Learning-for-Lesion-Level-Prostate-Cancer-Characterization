"""Write the JSON sidecar every stage leaves next to its output (config, inputs, seed, time)."""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path


def write_sidecar(output: Path, config: dict, inputs: list, seed: int | None = None) -> None:
    info = {"output": str(output), "script": Path(sys.argv[0]).name, "argv": sys.argv[1:],
            "time": datetime.now().isoformat(timespec="seconds"), "seed": seed,
            "inputs": sorted(str(i) for i in inputs), "config": config}
    Path(str(output) + ".json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
