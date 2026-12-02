#!/usr/bin/env bash
# Full re-run for the paper review, with lake-level scores that ignore predictions in data gaps.
# Kaggle: GPU T4, Internet on (Sentinel-2 from the Microsoft Planetary Computer).
set -euo pipefail
pip install -q -r requirements.txt
python -m pytest -q tests
python -m src.labels
python -m src.chips --workers 8
python -m src.train --epochs 40
python -m src.evaluate
python -m src.monitor
mkdir -p /kaggle/working/glacial && cp -r results /kaggle/working/glacial/
find /kaggle/working/glacial -name "*.pt" -size +20M -delete || true
cat results/results.md
echo GLACIAL_DONE
