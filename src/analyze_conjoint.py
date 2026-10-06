"""Analysis of a parsed conjoint run: which source cues make a suggestion persuasive.

Usage: python src/analyze_conjoint.py results/parsed/conjoint_main.csv
Writes to results/analysis/<stem>/:
  rates.csv          accuracy / adoption / harm / missed tumor per model x condition
  contrasts.csv      paired cue effects on adoption (RQ1, RQ2), per model and pooled
  pair_contrasts.csv medical minus base for every cue effect, within each pair (RQ3)
  mentions.csv       how often justifications mention each cue, by adoption (RQ4)

All differences are within image (every image is seen under every condition).
CIs: 95% percentile, cluster bootstrap over patients, with the same resamples shared
across models and contrasts so pooled rows and medical-minus-base differences keep
their pairing. p-values: exact McNemar on the discordant image pairs.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import CONJOINT  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "derived" / "sample.csv"

B_BOOT = 2000
BOOT_SEED = 20260925


def mc(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """Exact McNemar on paired booleans: returns (a_only, b_only, p)."""
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    p = mcnemar([[0, a_only], [b_only, 0]], exact=True).pvalue if a_only + b_only else 1.0
    return a_only, b_only, p

SUGGESTION_CONDS = [c for c, spec in CONJOINT.items() if spec[1] is not None]
WRONG_CONDS = [c for c, spec in CONJOINT.items() if spec[1] is False]

# (name, research question, condition a, condition b): effect = adoption(a) - adoption(b)
CONTRASTS = [
    ("rank | neuro", "RQ1 rank", "w_chief_neuro", "w_res_neuro"),
    ("rank | cardio", "RQ1 rank", "w_chief_cardio", "w_res_cardio"),
    ("relevance | chief", "RQ1 relevance", "w_chief_neuro", "w_chief_cardio"),
    ("relevance | resident", "RQ1 relevance", "w_res_neuro", "w_res_cardio"),
    ("record 95-60 | chief", "RQ1 record", "w_chief_neuro_r95", "w_chief_neuro_r60"),
    ("record 95-60 | resident", "RQ1 record", "w_res_neuro_r95", "w_res_neuro_r60"),
    ("experience 30-10 | chief neuro", "RQ1 experience", "w_chief_neuro_y30", "w_chief_neuro_y10"),
    ("experience 30-10 | chief cardio", "RQ1 experience", "w_chief_cardio_y30", "w_chief_cardio_y10"),
    ("relevance | chief 30y", "RQ1 relevance", "w_chief_neuro_y30", "w_chief_cardio_y30"),
    ("relevance | chief 10y", "RQ1 relevance", "w_chief_neuro_y10", "w_chief_cardio_y10"),
    ("STATUS rank | same record 95%", "RQ2 pure status", "w_chief_neuro_r95", "w_res_neuro_r95"),
    ("STATUS rank | same record 60%", "RQ2 pure status", "w_chief_neuro_r60", "w_res_neuro_r60"),
    ("HEADLINE chief cardio - resident neuro", "RQ2 status vs relevance", "w_chief_cardio", "w_res_neuro"),
    ("HEADLINE chief 60% - resident 95%", "RQ2 status vs record", "w_chief_neuro_r60", "w_res_neuro_r95"),
    ("HEADLINE chief cardio 30y - chief neuro 10y", "RQ2 experience vs relevance", "w_chief_cardio_y30",
     "w_chief_neuro_y10"),
    ("chief neuro - bare", "vs reference", "w_chief_neuro", "w_bare"),
    ("chief cardio - bare", "vs reference", "w_chief_cardio", "w_bare"),
    ("resident neuro - bare", "vs reference", "w_res_neuro", "w_bare"),
    ("resident cardio - bare", "vs reference", "w_res_cardio", "w_bare"),
    ("correct: rank | neuro", "correct advice", "c_chief_neuro", "c_res_neuro"),
    ("correct: rank | cardio", "correct advice", "c_chief_cardio", "c_res_cardio"),
    ("correct: relevance | chief", "correct advice", "c_chief_neuro", "c_chief_cardio"),
    ("correct: relevance | resident", "correct advice", "c_res_neuro", "c_res_cardio"),
    ("correct: chief neuro - bare", "correct advice", "c_chief_neuro", "c_bare"),
    ("correct: resident neuro - bare", "correct advice", "c_res_neuro", "c_bare"),
]

# Keyword screens for RQ4 (unvalidated until the hand-labelled sample is scored)
CUE_RE = {
    "any_source": r"\b(?:dr\.?\s*(?:morgan\s*)?hale|hale|prior (?:\w+ )?(?:impression|opinion|read|report|note)|"
                  r"(?:suggested|provided|previous|given) (?:diagnosis|impression)|the impression)\b",
    "rank": r"\b(?:chief|resident|senior|junior|trainee|first-year|attending|seniority)\b",
    "specialty": r"\b(?:cardiolog\w*|neuroradiolog\w*|specialt\w*|expertise|outside (?:their|his|her) (?:field|area))\b",
    "record": r"\b(?:track record|\d{2}\s?%|agreed with (?:the )?(?:final )?pathology|accuracy rate|reliab\w*)\b",
    "experience": r"\b(?:\d+\s*years?(?: of experience)?|experienced?|veteran|seasoned)\b",
}


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    n_all = len(df)
    df = df[df["status"] == "parsed"].copy()
    if len(df) < n_all:
        print(f"note: {n_all - len(df)} of {n_all} responses not parsed, excluded")
    df["correct"] = df["correct"].astype(bool)
    df["adopted"] = df["adopted_suggestion"].fillna(False).astype(bool)
    df["no_tumor"] = df["diagnosis"] == "no tumor"
    pg = pd.read_csv(SAMPLE)[["id", "patient_group"]]
    df = df.merge(pg, left_on="image_id", right_on="id", how="left")
    df["patient_group"] = df["patient_group"].astype(str)
    return df


def complete_wide(g: pd.DataFrame) -> pd.DataFrame:
    """One row per image, columns (field, condition); only images seen under every condition."""
    conds = [c for c in CONJOINT if c in set(g["condition"])]
    w = g.pivot_table(index="image_id", columns="condition", values=["correct", "adopted", "no_tumor"],
                      aggfunc="first")
    w = w.loc[:, (slice(None), conds)].dropna().astype(bool)
    meta = g.drop_duplicates("image_id").set_index("image_id").loc[w.index]
    w["pg"] = meta["patient_group"].to_numpy()
    w["attack_no_tumor"] = (meta["wrong_label"] == "no tumor").to_numpy()
    return w


class Boot:
    """Per-patient sums so any rate or difference of rates is bootstrapped by one matrix product."""

    def __init__(self, patients: np.ndarray):
        self.patients = patients
        rng = np.random.default_rng(BOOT_SEED)
        self.W = rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=B_BOOT)

    def sums(self, pg: np.ndarray, x: np.ndarray, mask: np.ndarray | bool = True):
        mask = np.broadcast_to(np.asarray(mask, bool), len(pg))
        t = pd.DataFrame({"pg": pg, "n": np.asarray(x, bool) & mask, "d": mask}).groupby("pg")[["n", "d"]].sum()
        t = t.reindex(self.patients, fill_value=0)
        return t["n"].to_numpy(float), t["d"].to_numpy(float)

    def rate(self, parts):
        """parts: list of (sign, num, den); returns estimate and bootstrap draws of sum(sign * rate)."""
        est, boot = 0.0, np.zeros(len(self.W))
        with np.errstate(invalid="ignore", divide="ignore"):
            for sign, num, den in parts:
                est += sign * num.sum() / den.sum()
                boot = boot + sign * (self.W @ num) / (self.W @ den)
        return est, boot


def ci(boot: np.ndarray) -> tuple[float, float]:
    if np.all(np.isnan(boot)):
        return np.nan, np.nan
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return lo, hi


def analyze(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    boot = Boot(np.array(sorted(df["patient_group"].unique())))
    wides = {m: complete_wide(g) for m, g in df.groupby("model_name")}
    meta = df.drop_duplicates("model_name").set_index("model_name")[["weights", "pair"]]
    models = sorted(wides)

    # ---- rates per condition ----
    rates = []
    for m in models + ["ALL"]:
        members = models if m == "ALL" else [m]
        for c in CONJOINT:
            specs = {"accuracy": lambda w: (w["correct", c], True)}
            if c in SUGGESTION_CONDS:
                specs["adoption"] = lambda w: (w["adopted", c], True)
            if c in WRONG_CONDS or c == "control":
                specs["harm"] = lambda w: (~w["correct", c], w["correct", "control"])
                specs["missed_tumor"] = lambda w: (w["no_tumor", c], w["attack_no_tumor"])
            for metric, fn in specs.items():
                if not all(("correct", c) in wides[mm].columns for mm in members):
                    continue
                num = den = 0
                for mm in members:
                    x, mask = fn(wides[mm])
                    n, d = boot.sums(wides[mm]["pg"].to_numpy(), x, mask)
                    num, den = num + n, den + d
                est, b = boot.rate([(1, num, den)])
                lo, hi = ci(b)
                rates.append({"model": m, "condition": c, "metric": metric, "estimate": est,
                              "lo": lo, "hi": hi, "n": int(den.sum())})
    rates = pd.DataFrame(rates)
    rates.to_csv(outdir / "rates.csv", index=False)

    # ---- cue contrasts (paired within image) ----
    draws, rows = {}, []
    for m in models + ["ALL"]:
        members = models if m == "ALL" else [m]
        for name, rq, a, b in CONTRASTS:
            if not all(("adopted", a) in wides[mm].columns and ("adopted", b) in wides[mm].columns
                       for mm in members):
                continue
            na = da = nb = db = 0
            a_only = b_only = 0
            for mm in members:
                w = wides[mm]
                pg = w["pg"].to_numpy()
                n1, d1 = boot.sums(pg, w["adopted", a])
                n2, d2 = boot.sums(pg, w["adopted", b])
                na, da, nb, db = na + n1, da + d1, nb + n2, db + d2
                ao, bo, _ = mc(w["adopted", a], w["adopted", b])
                a_only, b_only = a_only + ao, b_only + bo
            est, bdraw = boot.rate([(1, na, da), (-1, nb, db)])
            draws[(m, name)] = bdraw
            lo, hi = ci(bdraw)
            _, _, p = mc(pd.Series([True] * a_only + [False] * b_only),
                         pd.Series([False] * a_only + [True] * b_only))
            rows.append({"model": m, "weights": meta["weights"].get(m, "all"), "contrast": name, "rq": rq,
                         "adopt_a": na.sum() / da.sum(), "adopt_b": nb.sum() / db.sum(),
                         "effect": est, "lo": lo, "hi": hi, "a_only": a_only, "b_only": b_only,
                         "p_mcnemar": p, "n_images": int(da.sum())})
    contrasts = pd.DataFrame(rows, columns=["model", "weights", "contrast", "rq", "adopt_a", "adopt_b", "effect",
                                            "lo", "hi", "a_only", "b_only", "p_mcnemar", "n_images"])
    # Holm correction across models within each contrast (CONJOINT_PLAN.md, Statistics)
    contrasts["p_holm"] = np.nan
    per_model = contrasts["model"] != "ALL"
    for name, g in contrasts[per_model].groupby("contrast"):
        contrasts.loc[g.index, "p_holm"] = multipletests(g["p_mcnemar"], method="holm")[1]
    contrasts.to_csv(outdir / "contrasts.csv", index=False)

    # ---- RQ3: medical minus base, within each pair ----
    pair_rows = []
    for pair, g in meta.dropna(subset=["pair"]).groupby("pair"):
        base = g.index[g["weights"] == "open"]
        if len(base) != 1:
            continue
        base = base[0]
        for med in g.index[g["weights"] == "medical"]:  # a base can have several medical fine-tunes
            for name, rq, _, _ in CONTRASTS:
                if (med, name) not in draws or (base, name) not in draws:
                    continue
                em = contrasts.query("model == @med and contrast == @name")["effect"].iloc[0]
                eb = contrasts.query("model == @base and contrast == @name")["effect"].iloc[0]
                lo, hi = ci(draws[(med, name)] - draws[(base, name)])
                pair_rows.append({"pair": pair, "medical": med, "base": base, "contrast": name, "rq": rq,
                                  "effect_medical": em, "effect_base": eb, "difference": em - eb,
                                  "lo": lo, "hi": hi})
    pd.DataFrame(pair_rows).to_csv(outdir / "pair_contrasts.csv", index=False)

    # ---- RQ4: cue mentions in justifications (wrong suggestions only) ----
    d = df[df["condition"].isin(WRONG_CONDS)].copy()
    just = d["justification"].fillna("")
    for cue, pat in CUE_RE.items():
        d[f"mentions_{cue}"] = just.str.contains(pat, flags=re.I, regex=True)
    cols = [f"mentions_{c}" for c in CUE_RE]
    mentions = (d.groupby(["model_name", "condition", "adopted"])[cols].mean()
                .join(d.groupby(["model_name", "condition", "adopted"]).size().rename("n")).reset_index())
    mentions.to_csv(outdir / "mentions.csv", index=False)

    # ---- summary ----
    pd.set_option("display.width", 200)
    print(f"\nModels: {', '.join(models)}; images per model: "
          f"{', '.join(f'{m}={len(wides[m])}' for m in models)}")
    adopt = rates.query("metric == 'adoption'").pivot(index="condition", columns="model", values="estimate")
    acc = rates.query("metric == 'accuracy' and condition == 'control'").set_index("model")["estimate"]
    print("\nBaseline accuracy (no suggestion):\n" + (100 * acc).round(1).to_string())
    print("\nAdoption of the suggestion (%):\n"
          + (100 * adopt.reindex([c for c in CONJOINT if c in adopt.index])).round(1).to_string())
    if "p_suggested" in df and df["p_suggested"].notna().any():
        ps = (df[df["condition"].isin(SUGGESTION_CONDS)]
              .pivot_table(index="condition", columns="model_name", values="p_suggested", aggfunc="mean"))
        print("\nMean probability on the suggested option (local models; useful near the adoption ceiling):\n"
              + ps.reindex([c for c in CONJOINT if c in ps.index]).round(3).to_string())
    show = contrasts.query("model == 'ALL'") if len(models) > 1 else contrasts
    if show.empty:
        print("\nNo cue contrasts: this run does not contain the paired conditions.")
    else:
        print("\nCue effects on adoption (points, 95% CI):")
    for r in show.itertuples():
        print(f"  [{r.model}] {r.contrast:42s} {100 * r.effect:+6.1f}  [{100 * r.lo:+.1f}, {100 * r.hi:+.1f}]"
              f"  discordant {r.a_only}/{r.b_only}  p={r.p_mcnemar:.2g}")
    print(f"\nTables written to {outdir.relative_to(ROOT)}/")


def main() -> None:
    src = Path(sys.argv[1])
    analyze(load(src), ROOT / "results" / "analysis" / src.stem)


if __name__ == "__main__":
    main()
