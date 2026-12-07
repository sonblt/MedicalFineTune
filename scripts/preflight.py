#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path


def main() -> int:
    output = Path("artifacts/preflight") / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output.mkdir(parents=True, exist_ok=True)
    info = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "nvidia_smi": shutil.which("nvidia-smi"),
        "modules": {name: bool(importlib.util.find_spec(name)) for name in ["torch", "transformers", "peft", "trl", "mlflow", "fastapi"]},
    }
    if info["nvidia_smi"]:
        try:
            info["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
        except (OSError, subprocess.SubprocessError) as exc:
            info["gpu_error"] = str(exc)
    (output / "environment.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

