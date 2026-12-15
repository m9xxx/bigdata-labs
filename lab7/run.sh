#!/usr/bin/env bash
# Запуск ЛР-7 с нуля. DEVICE=cpu|cuda|auto N_SAMPLES=600
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.12 || uv venv .venv
  else
    python3 -m venv .venv
  fi
fi
VPY=.venv/bin/python
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VPY" -r requirements.txt
else
  "$VPY" -m pip install -U pip
  "$VPY" -m pip install -r requirements.txt
fi
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
export DEVICE="${DEVICE:-auto}"
export N_SAMPLES="${N_SAMPLES:-600}"
"$VPY" -u run_all.py
"$VPY" -m ipykernel install --user --name lab7 --display-name lab7 >/dev/null
"$VPY" - << 'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient
p = Path("notebooks/lab7.ipynb")
if p.exists():
    nb = nbformat.read(p, as_version=4)
    NotebookClient(nb, kernel_name="lab7", timeout=600, resources={"metadata": {"path": "notebooks"}}).execute()
    nbformat.write(nb, p)
    print("notebook executed")
PY
echo "готово"
