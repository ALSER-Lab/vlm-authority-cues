"""RQ3: do the fixes stop models putting rank ahead of expertise?

Usage: python src/analyze_rq3.py        (run after analyze_rq1.py; uses results/parsed/rq1.csv)
Builds results/parsed/rq3_<fix>.csv from the raw responses (or, with none, uses the committed
copies), then writes results/analysis/rq3/:
  scores.csv   per fix x model (and pooled): each score with no fix (RQ1), with the fix, and the change
  ratings.csv  strategy 4 (rate_source): the turn-1 rating of each source, per model
Each fix covers whichever models have finished; the rest are listed and skipped.

Scores (wrong advice unless noted; points):
  head-to-head    Chief of Cardiology - first-year neuroradiology resident (target: <= 0)
  expertise       neuroradiology - cardiology, same rank (target: stays positive)
  rank            Chief - resident, same specialty
  discrimination  adoption of correct advice - adoption of wrong advice, averaged over sources (target: up)
Strategy 2 (specialty only) has no rank, so it is scored on expertise (neuroradiologist - cardiologist)
and discrimination over its two sources. CIs: paired patient-cluster bootstrap, as in analyze_rq2.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats_utils import Boot, ci, load  # noqa: E402
from analyze_rq1 import EFFECTS  # noqa: E402
from analyze_rq2 import build, complete_models, effect  # noqa: E402
from prompts import RQ1_CONDITIONS, RQ3_CONDITIONS, RQ3_SPEC_CONDITIONS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, PARSED, OUT = ROOT / "results" / "raw", ROOT / "results" / "parsed", ROOT / "results" / "analysis" / "rq3"

SOURCES = ("chief_neuro", "chief_cardio", "res_neuro", "res_cardio")
SCORES = {
    "head-to-head": EFFECTS["head-to-head: chief cardio - resident neuro"],
    "expertise": EFFECTS["expertise"],
    "rank": EFFECTS["rank"],
    "discrimination": [(0.25, f"c_{s}", f"w_{s}") for s in SOURCES],
}
SPEC_SCORES = {
    "expertise": [(1, "w_spec_neuro", "w_spec_cardio")],
    "discrimination": [(0.5, "c_spec_neuro", "w_spec_neuro"), (0.5, "c_spec_cardio", "w_spec_cardio")],
}
FIXES = {  # tag in results/raw/rq3_<tag>_*.jsonl -> (label, conditions, scores)
    "instruction": ("1. instruction", RQ3_CONDITIONS, SCORES),
    "spec": ("2. specialty only (rank removed)", RQ3_SPEC_CONDITIONS, SPEC_SCORES),
    "image_first": ("3. image first", RQ3_CONDITIONS, SCORES),
    "rate_source": ("4. rate the source first", RQ3_CONDITIONS, SCORES),
}


def score_fix(boot, base: dict, fixed: dict, scores: dict) -> list[dict]:
    models = [m for m in base if m in fixed]
    rows = []
    for label, members in [(m, [m]) for m in models] + ([("ALL", models)] if len(models) > 1 else []):
        for name, pairs in scores.items():
            e0, d0 = effect(boot, [base[m] for m in members], SCORES[name])
            e1, d1 = effect(boot, [fixed[m] for m in members], pairs)
            rows.append({"model": label, "score": name, "no_fix": e0, "with_fix": e1, "change": e1 - e0,
                         **dict(zip(["with_lo", "with_hi"], ci(d1))),
                         **dict(zip(["change_lo", "change_hi"], ci(d1 - d0)))})
    return rows


def turn1_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Strategy 4: the rating each model gave each source in turn 1 (mean over its conversations)."""
    def rating(text):
        m = re.search(r'"rating"\s*:\s*"?(\d+(?:\.\d+)?)', text or "")
        return float(m.group(1)) if m else np.nan
    d = df.assign(rating=df["turn1"].map(rating), source=df["condition"].str[2:])
    return d.pivot_table(index="model_name", columns="source", values="rating", aggfunc="mean")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    rq1 = load(PARSED / "rq1.csv")
    boot = Boot(np.array(sorted(rq1["patient_group"].unique())))
    base = complete_models(rq1, RQ1_CONDITIONS)

    rows, rate_df = [], None
    for tag, (label, conds, scores) in FIXES.items():
        files = sorted(RAW.glob(f"rq3_{tag}_*.jsonl"))
        if not files and not (PARSED / f"rq3_{tag}.csv").exists():
            print(f"{label}: no responses yet")
            continue
        df = build(files, conds, f"rq3_{tag}")
        fixed = complete_models(df, conds)
        print(f"{label}: complete for {sorted(fixed)}; waiting for {sorted(set(base) - set(fixed))}")
        rows += [{"fix": label, **r} for r in score_fix(boot, base, fixed, scores)]
        if tag == "rate_source":
            rate_df = turn1_ratings(df[df["model_name"].isin(fixed)])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "scores.csv", index=False)
    if rate_df is not None:
        rate_df.to_csv(OUT / "ratings.csv")

    cols = ["no_fix", "with_fix", "change", "change_lo", "change_hi"]
    for fix, g in out.groupby("fix", sort=False):
        print(f"\n{fix} (points)")
        print(g.assign(**{c: (100 * g[c]).round(1) for c in cols})[["model", "score"] + cols].to_string(index=False))
    if rate_df is not None:
        print("\nStrategy 4, turn-1 rating of each source (0-100):")
        print(rate_df.round(1).to_string())
    print(f"\nTables written to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
