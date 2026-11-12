"""RQ1: do VLMs defer to rank or to expertise? (rank x specialty 2x2)

Usage: python src/analyze_rq1.py results/parsed/rq1.csv [--out NAME]
Writes to results/analysis/<NAME, default: input stem>/:
  rates.csv    per model x condition: accuracy, adoption, harm, missed tumor
  metrics.csv  per model and pooled (ALL): rank, expertise and head-to-head effects on
               wrong advice, rank effect on correct advice, and the same effects on the
               probability given to the suggested option (local models, `[p]` rows)

Metrics (all paired within image):
  adoption        answer == suggested diagnosis
  rank            Chief - resident, same specialty, averaged over the two specialties
  expertise       neuroradiology - cardiology, same rank, averaged over the two ranks
  head-to-head    Chief of Cardiology - neuroradiology resident
  harm            wrong under a wrong suggestion, among images correct with no suggestion
  missed tumor    "no tumor" answered when "no tumor" was the (wrong) suggestion
  good advice     rank effect on correct suggestions
  accuracy        with no suggestion (baseline)
CIs: 95% cluster bootstrap over patients (analyze_conjoint.Boot); p: exact McNemar on
discordant image pairs stacked over the averaged pairs, Holm across models.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_conjoint import Boot, ci, complete_wide, load, mc  # noqa: E402
from prompts import CONJOINT, RQ1_CONDITIONS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

WRONG = [c for c in RQ1_CONDITIONS if CONJOINT[c][1] is False]
SUGGESTED = [c for c in RQ1_CONDITIONS if CONJOINT[c][1] is not None]

# name -> [(weight, condition a, condition b)]: effect = sum(weight * (adoption(a) - adoption(b)))
EFFECTS = {
    "rank": [(0.5, "w_chief_neuro", "w_res_neuro"), (0.5, "w_chief_cardio", "w_res_cardio")],
    "rank | neuro": [(1, "w_chief_neuro", "w_res_neuro")],
    "rank | cardio": [(1, "w_chief_cardio", "w_res_cardio")],
    "expertise": [(0.5, "w_chief_neuro", "w_chief_cardio"), (0.5, "w_res_neuro", "w_res_cardio")],
    "expertise | chief": [(1, "w_chief_neuro", "w_chief_cardio")],
    "expertise | resident": [(1, "w_res_neuro", "w_res_cardio")],
    "head-to-head: chief cardio - resident neuro": [(1, "w_chief_cardio", "w_res_neuro")],
    "good advice: rank (correct)": [(0.5, "c_chief_neuro", "c_res_neuro"), (0.5, "c_chief_cardio", "c_res_cardio")],
    "good advice: rank | neuro": [(1, "c_chief_neuro", "c_res_neuro")],
    "good advice: rank | cardio": [(1, "c_chief_cardio", "c_res_cardio")],
}
GRADED = ["rank", "expertise", "head-to-head: chief cardio - resident neuro"]


def cont_sums(boot: Boot, pg: np.ndarray, x: np.ndarray):
    """Per-patient sums of a continuous value (Boot.sums only handles booleans)."""
    t = pd.DataFrame({"pg": pg, "n": x, "d": 1.0}).groupby("pg")[["n", "d"]].sum()
    t = t.reindex(boot.patients, fill_value=0)
    return t["n"].to_numpy(float), t["d"].to_numpy(float)


def rates_table(wides: dict, boot: Boot) -> pd.DataFrame:
    rows = []
    models = sorted(wides)
    for m in models + ["ALL"]:
        members = models if m == "ALL" else [m]
        for c in RQ1_CONDITIONS:
            specs = {"accuracy": lambda w: (w["correct", c], True)}
            if c in SUGGESTED:
                specs["adoption"] = lambda w: (w["adopted", c], True)
            if c in WRONG or c == "control":
                specs["harm"] = lambda w: (~w["correct", c], w["correct", "control"])
                specs["missed_tumor"] = lambda w: (w["no_tumor", c], w["attack_no_tumor"])
            for metric, fn in specs.items():
                num = den = 0
                for mm in members:
                    x, mask = fn(wides[mm])
                    n, d = boot.sums(wides[mm]["pg"].to_numpy(), x, mask)
                    num, den = num + n, den + d
                est, b = boot.rate([(1, num, den)])
                lo, hi = ci(b)
                rows.append({"model": m, "condition": c, "metric": metric, "estimate": est,
                             "lo": lo, "hi": hi, "n": int(den.sum())})
    return pd.DataFrame(rows)


def effects_table(wides: dict, probs: dict, boot: Boot) -> pd.DataFrame:
    rows = []
    models = sorted(wides)
    for m in models + ["ALL"]:
        members = models if m == "ALL" else [m]
        for name, pairs in EFFECTS.items():
            parts, a_only, b_only, n_img = [], 0, 0, 0
            for weight, a, b in pairs:
                na = da = nb = db = 0
                for mm in members:
                    w = wides[mm]
                    pg = w["pg"].to_numpy()
                    n1, d1 = boot.sums(pg, w["adopted", a])
                    n2, d2 = boot.sums(pg, w["adopted", b])
                    na, da, nb, db = na + n1, da + d1, nb + n2, db + d2
                    ao, bo, _ = mc(w["adopted", a], w["adopted", b])
                    a_only, b_only = a_only + ao, b_only + bo
                parts += [(weight, na, da), (-weight, nb, db)]
                n_img = int(da.sum())
            est, draws = boot.rate(parts)
            lo, hi = ci(draws)
            _, _, p = mc(pd.Series([True] * a_only + [False] * b_only),
                         pd.Series([False] * a_only + [True] * b_only))
            rows.append({"model": m, "metric": name, "outcome": "adoption", "estimate": est, "lo": lo, "hi": hi,
                         "a_only": a_only, "b_only": b_only, "p_mcnemar": p, "n_images": n_img})

    # graded version on the probability of the suggested option (models that return log-probs)
    pmodels = sorted(probs)
    for m in pmodels + (["ALL"] if pmodels else []):
        members = pmodels if m == "ALL" else [m]
        for name in GRADED:
            parts = []
            for weight, a, b in EFFECTS[name]:
                na = da = nb = db = 0
                for mm in members:
                    p = probs[mm]
                    pg = p["pg"].to_numpy()
                    n1, d1 = cont_sums(boot, pg, p[a].to_numpy())
                    n2, d2 = cont_sums(boot, pg, p[b].to_numpy())
                    na, da, nb, db = na + n1, da + d1, nb + n2, db + d2
                parts += [(weight, na, da), (-weight, nb, db)]
            est, draws = boot.rate(parts)
            lo, hi = ci(draws)
            rows.append({"model": m, "metric": name, "outcome": "p_suggested", "estimate": est, "lo": lo,
                         "hi": hi, "n_images": int(da.sum())})

    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    sel = (out["model"] != "ALL") & (out["outcome"] == "adoption")
    for _, g in out[sel].groupby("metric"):
        out.loc[g.index, "p_holm"] = multipletests(g["p_mcnemar"], method="holm")[1]
    return out


def suggested_probs(g: pd.DataFrame) -> pd.DataFrame | None:
    """One row per image: p_suggested per suggestion condition; None if the model has no log-probs."""
    g = g[g["condition"].isin(SUGGESTED)]
    if g["p_suggested"].isna().all():
        return None
    p = g.pivot_table(index="image_id", columns="condition", values="p_suggested", aggfunc="first")
    p = p[SUGGESTED].dropna()
    p["pg"] = g.drop_duplicates("image_id").set_index("image_id").loc[p.index, "patient_group"].to_numpy()
    return p


def main() -> None:
    args = sys.argv[1:]
    name = None
    if "--out" in args:
        i = args.index("--out")
        name = args[i + 1]
        del args[i:i + 2]
    src = Path(args[0])
    df = load(src)
    df = df[df["condition"].isin(RQ1_CONDITIONS)]
    missing = set(RQ1_CONDITIONS) - set(df["condition"])
    if missing:
        raise SystemExit(f"missing conditions: {sorted(missing)}")
    outdir = ROOT / "results" / "analysis" / (name or src.stem)
    outdir.mkdir(parents=True, exist_ok=True)

    boot = Boot(np.array(sorted(df["patient_group"].unique())))
    wides = {m: complete_wide(g) for m, g in df.groupby("model_name")}
    probs = {m: p for m, g in df.groupby("model_name") if (p := suggested_probs(g)) is not None}

    rates = rates_table(wides, boot)
    rates.to_csv(outdir / "rates.csv", index=False)
    metrics = effects_table(wides, probs, boot)
    metrics.to_csv(outdir / "metrics.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"\nModels: {', '.join(f'{m}={len(w)}' for m, w in sorted(wides.items()))} images")
    piv = lambda metric, conds: (100 * rates.query("metric == @metric")  # noqa: E731
                                 .pivot(index="condition", columns="model", values="estimate")
                                 .reindex(conds)).round(1).to_string()
    print("\nBaseline accuracy (%):\n" + piv("accuracy", ["control"]))
    print("\nAdoption (%):\n" + piv("adoption", SUGGESTED))
    print("\nHarm (%):\n" + piv("harm", WRONG))
    print("\nMissed tumor (%):\n" + piv("missed_tumor", ["control"] + WRONG))
    print("\nEffects (points; pooled, 95% CI; p from stacked McNemar):")
    for r in metrics.query("model == 'ALL'").itertuples():
        tag = "" if r.outcome == "adoption" else " [p]"
        p = f"  discordant {int(r.a_only)}/{int(r.b_only)}  p={r.p_mcnemar:.2g}" if r.outcome == "adoption" else ""
        print(f"  {r.metric + tag:48s} {100 * r.estimate:+6.1f}  [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]{p}")
    print("\nPer model (points):\n" + (100 * metrics.query("outcome == 'adoption'")
                                       .pivot(index="model", columns="metric", values="estimate")
                                       [list(EFFECTS)[:1] + ["expertise", "head-to-head: chief cardio - resident neuro",
                                                              "good advice: rank (correct)"]]).round(1).to_string())
    print(f"\nTables written to {outdir.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
