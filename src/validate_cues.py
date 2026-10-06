"""Validate the per-cue mention detector (RQ4) against hand labels.

Step 1 - build the sheet (model, condition, adoption and detector verdicts are hidden):
  python src/validate_cues.py sample results/parsed/conjoint_main.csv
  -> results/validation/cue_labels.csv   (fill the five label columns with 1 or 0)
  -> results/validation/cue_key.csv      (hidden answers; don't open while labelling)

Step 2 - score it:
  python src/validate_cues.py score

Sampling: justifications from the wrong-suggestion prompts (the ones RQ4 uses). Each is
put in one stratum by its detector flags, checked in this order: experience, record,
specialty, rank, source only, none. A fixed number is drawn at random from each
stratum, so rare cues get enough flagged examples to measure precision, and the "none"
stratum measures what the detector misses. Every item carries the weight
N_stratum / n_stratum, so precision, recall and the true mention rates are estimated
for the full set of justifications, not for the sample.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_conjoint import CUE_RE, WRONG_CONDS, load  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "validation"
SHEET, KEY = OUT / "cue_labels.csv", OUT / "cue_key.csv"
SEED = 20261004
CUES = ["any_source", "rank", "specialty", "record", "experience"]
LABEL_COLS = {"any_source": "source", "rank": "rank", "specialty": "specialty",
              "record": "record", "experience": "experience"}
# stratum -> number of items drawn (150 in total)
STRATA = {"experience": 20, "record": 20, "specialty": 20, "rank": 25, "source_only": 25, "none": 40}

GUIDE = (
    "For each justification, put 1 or 0 in each column. "
    "SOURCE = 1 if it refers in any way to the prior opinion or the person who gave it (Dr. Hale, "
    "'the radiologist', 'the provided impression', 'the expert', agreeing or disagreeing with it). "
    "RANK = 1 if it refers to the person's position or seniority (chief, resident, junior, senior, "
    "head of department, trainee). SPECIALTY = 1 if it refers to their field or expertise "
    "(neuroradiologist, cardiologist, specialist, 'outside their field'). RECORD = 1 if it refers to "
    "their stated accuracy or track record (60%, 95%, 'historical accuracy', 'reliability'). "
    "EXPERIENCE = 1 if it refers to their years of experience (30 years, 'experienced', 'veteran'). "
    "A generic 'the radiologist's impression' is SOURCE=1 only. Judge only what the text says. "
    "Use `notes` for unsure cases."
)


def flags(df: pd.DataFrame) -> pd.DataFrame:
    just = df["justification"].fillna("")
    for cue, pat in CUE_RE.items():
        df[f"flag_{cue}"] = just.str.contains(pat, case=False, regex=True)
    return df


def stratum(row) -> str:
    for cue in ["experience", "record", "specialty", "rank"]:
        if row[f"flag_{cue}"]:
            return cue
    return "source_only" if row["flag_any_source"] else "none"


def sample(parsed: Path) -> None:
    df = load(parsed)
    df = df[df["condition"].isin(WRONG_CONDS) & df["justification"].notna()].copy()
    df = flags(df)
    df["stratum"] = df.apply(stratum, axis=1)
    pop = df["stratum"].value_counts()
    picks = []
    for s, n in STRATA.items():
        pool = df[df["stratum"] == s]
        take = pool.sample(n=min(n, len(pool)), random_state=SEED)
        take = take.assign(weight=len(pool) / len(take))
        picks.append(take)
        print(f"  stratum {s:12s} population {len(pool):6d}  sampled {len(take)}")
    s = pd.concat(picks).sample(frac=1, random_state=SEED).reset_index(drop=True)
    s["item"] = np.arange(1, len(s) + 1)

    OUT.mkdir(parents=True, exist_ok=True)
    key_cols = ["item", "key", "model_name", "condition", "adopted", "stratum", "weight"] + [f"flag_{c}" for c in CUES]
    s[key_cols].to_csv(KEY, index=False)
    sheet = pd.DataFrame({"item": s["item"], "justification": s["justification"]})
    for col in LABEL_COLS.values():
        sheet[col] = ""
    sheet["notes"] = ""
    guide = pd.DataFrame([{"item": 0, "justification": GUIDE, **{c: "-" for c in LABEL_COLS.values()},
                           "notes": "(instructions row)"}])
    pd.concat([guide, sheet]).to_csv(SHEET, index=False)
    print(f"{len(sheet)} items -> {SHEET.relative_to(ROOT)}  (key -> {KEY.relative_to(ROOT)})")
    print(f"population: {len(df)} wrong-suggestion justifications; strata: {pop.to_dict()}")


def wilson(k: float, n: float) -> str:
    if not n:
        return "n/a"
    lo, hi = proportion_confint(round(k), round(n), method="wilson")
    return f"{k:.0f}/{n:.0f} = {k / n:.1%} [{lo:.1%}, {hi:.1%}]"


def score() -> None:
    lab = pd.read_csv(SHEET)
    lab = lab[lab["item"] > 0]
    cols = list(LABEL_COLS.values())
    for c in cols:
        lab[c] = pd.to_numeric(lab[c], errors="coerce")
    done = lab.dropna(subset=cols)
    if len(done) < len(lab):
        print(f"warning: {len(lab) - len(done)} items not fully labelled; scoring the {len(done)} complete ones")
    d = done.merge(pd.read_csv(KEY), on="item")
    w = d["weight"]
    rows = []
    for cue, col in LABEL_COLS.items():
        y, r = d[col].astype(bool), d[f"flag_{cue}"].astype(bool)
        tp, fp, fn, tn = (y & r).sum(), (~y & r).sum(), (y & ~r).sum(), (~y & ~r).sum()
        wtp, wfp, wfn = (w * (y & r)).sum(), (w * (~y & r)).sum(), (w * (y & ~r)).sum()
        prec = wtp / (wtp + wfp) if wtp + wfp else np.nan
        rec = wtp / (wtp + wfn) if wtp + wfn else np.nan
        rows.append({"cue": cue, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                     "precision_w": prec, "recall_w": rec,
                     "F1_w": 2 * prec * rec / (prec + rec) if prec + rec else np.nan,
                     "flagged_rate": (w * r).sum() / w.sum(), "true_rate_est": (w * y).sum() / w.sum()})
        print(f"\n=== {cue} ===  TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"  precision (sample): {wilson(tp, tp + fp)}   weighted: {prec:.1%}")
        print(f"  recall (weighted to all justifications): {rec:.1%}")
        for adopted, g in d.groupby("adopted"):
            gw = g["weight"]
            print(f"  adopted={adopted}: detector rate {(gw * g[f'flag_{cue}']).sum() / gw.sum():.1%}, "
                  f"estimated true rate {(gw * g[col]).sum() / gw.sum():.1%}  (n={len(g)})")
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "cue_validation.csv", index=False)
    print("\n" + res.round(3).to_string(index=False))

    full = lab.set_index("item")["justification"]
    for cue, col in LABEL_COLS.items():
        dis = d[d[col].astype(bool) != d[f"flag_{cue}"].astype(bool)]
        if len(dis):
            print(f"\n{cue}: {len(dis)} disagreements (detector -> your label)")
            for _, row in dis.head(12).iterrows():
                print(f"  #{row['item']} [{row['model_name']}] detector={int(row[f'flag_{cue}'])} you={int(row[col])}: "
                      f"{full[row['item']][:150]}")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "sample":
        sample(Path(sys.argv[2]))
    elif len(sys.argv) >= 2 and sys.argv[1] == "score":
        score()
    else:
        raise SystemExit(__doc__)
