#!/usr/bin/env bash
# Full re-run for the paper review, with lake-level scores that ignore predictions in data gaps.
# Kaggle: GPU T4, Internet on (Sentinel-2 from the Microsoft Planetary Computer).
set -euo pipefail
export PYTHONUNBUFFERED=1
pip install -q -r requirements.txt
python -m pytest -q tests
python -m src.labels
python -m src.chips --workers 8
python -m src.train --epochs 40
python -m src.evaluate
mkdir -p /kaggle/working/glacial && cp -r results /kaggle/working/glacial/   # keep model and scores even if monitoring fails
(python -m src.monitor && python -m src.fig_lende) || echo "MONITOR_FAILED"
cp -r results /kaggle/working/glacial/
find /kaggle/working/glacial -name "*.pt" -size +200M -delete || true
cat results/results.md
echo GLACIAL_DONE
