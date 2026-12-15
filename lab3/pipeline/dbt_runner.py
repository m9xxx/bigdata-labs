from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from .config import ROOT
from .io_utils import log_event

DBT_DIR = ROOT / "dbt"
PROFILES_DIR = ROOT / "dbt"


def run_dbt(command: str = "run") -> dict:
    dbt_bin = Path(sys.executable).parent / "dbt"
    cmd = [
        str(dbt_bin if dbt_bin.exists() else "dbt"), command,
        "--project-dir", str(DBT_DIR),
        "--profiles-dir", str(PROFILES_DIR),
    ]
    log_event("dbt_start", command=command)
    proc = subprocess.run(cmd, cwd=str(DBT_DIR), capture_output=True, text=True)
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    log_event("dbt_done", command=command, returncode=proc.returncode)
    if proc.returncode != 0:
        raise RuntimeError(f"dbt {command} failed:\n{out[-4000:]}")
    return {"command": command, "returncode": proc.returncode, "output": out}
