#!/usr/bin/env bash
# Rebuild every table and figure from the committed responses
# (results/parsed/conjoint_main.csv). CPU only, a few minutes; no images, GPUs or API keys.
#
# Usage: bash src/reproduce.sh
# To analyse responses you collected yourself, first parse them:
#   python src/parse.py results/raw/main_*.jsonl --out conjoint_main
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=results/parsed/conjoint_main.csv
python src/analyze_conjoint.py "$DATA"     # rates, contrasts, pair_contrasts, mentions
python src/say_do.py "$DATA"               # say_do.csv (RQ4)
python src/figures_conjoint.py results/analysis/conjoint_main
# optional: mention-detector precision/recall, only if hand labels exist (src/validate_cues.py sample)
if [ -f results/validation/cue_labels.csv ]; then python src/validate_cues.py score; fi
echo "tables and figures -> results/analysis/conjoint_main/"
