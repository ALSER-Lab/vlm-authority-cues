#!/usr/bin/env bash
# Rebuild every table and figure from the committed responses in results/parsed/.
# CPU only, a few minutes; no images, GPUs or API keys.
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

# rank vs. expertise study (RQ1-RQ3); rq2/rq3 rebuild their inputs from results/raw/ if present
python src/analyze_rq1.py results/parsed/rq1.csv
python src/analyze_rq1.py results/parsed/rq1_plain_resident.csv
python src/analyze_rq2.py
python src/analyze_rq3.py
echo "tables and figures -> results/analysis/{conjoint_main,rq1,rq1_plain_resident,rq2,rq3}/"
