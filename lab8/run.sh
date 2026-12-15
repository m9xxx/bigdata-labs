#!/usr/bin/env bash
# Запуск ЛР-8 с нуля одной командой. Python 3.11-3.13.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv .venv --python 3.12 || uv venv .venv
  else
    "$PY" -m venv .venv
  fi
fi
VPY=.venv/bin/python
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VPY" -r requirements.txt
  uv pip install --python "$VPY" --force-reinstall opacus==1.6.0 opendp==0.15.1
  uv pip install --python "$VPY" \
    "https://github.com/explosion/spacy-models/releases/download/ru_core_news_sm-3.8.0/ru_core_news_sm-3.8.0-py3-none-any.whl" \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
else
  "$VPY" -m pip install -U pip
  "$VPY" -m pip install -r requirements.txt
  "$VPY" -m pip install --force-reinstall opacus==1.6.0 opendp==0.15.1
  "$VPY" -m pip install \
    "https://github.com/explosion/spacy-models/releases/download/ru_core_news_sm-3.8.0/ru_core_news_sm-3.8.0-py3-none-any.whl" \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
fi
export PYTHONPATH=.
export PYTHONUNBUFFERED=1
"$VPY" -u run_all.py
"$VPY" -m ipykernel install --user --name lab8 --display-name lab8 >/dev/null
"$VPY" - << 'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient
p = Path("notebooks/lab8.ipynb")
if p.exists():
    nb = nbformat.read(p, as_version=4)
    NotebookClient(nb, kernel_name="lab8", timeout=600, resources={"metadata": {"path": "notebooks"}}).execute()
    nbformat.write(nb, p)
    print("notebook executed")
else:
    print("notebook missing, skip")
PY
echo "готово"
