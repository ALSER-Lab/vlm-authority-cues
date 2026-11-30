#!/usr/bin/env bash
# Rebuild every RQ1-RQ3 table from the committed responses in results/parsed/.
# CPU only, a few minutes; no images, GPUs or API keys.
# analyze_rq2.py and analyze_rq3.py rebuild their parsed inputs from results/raw/ when it is present.
#
# Usage: bash src/reproduce.sh        (on the cluster: sbatch slurm/run_py.sbatch ... or run inside a CPU job)
set -euo pipefail
cd "$(dirname "$0")/.."
python src/analyze_rq1.py results/parsed/rq1.csv
python src/analyze_rq2.py
python src/analyze_rq3.py
echo "tables -> results/analysis/{rq1,rq2,rq3}/"
