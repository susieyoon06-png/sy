#!/bin/bash
set -e
unset PYTHONPATH
cd "$(dirname "$0")"
if ! cmp -s requirements.txt .venv/.installed; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r requirements.txt
  cp requirements.txt .venv/.installed
fi
exec .venv/bin/python mirror.py "$@"
