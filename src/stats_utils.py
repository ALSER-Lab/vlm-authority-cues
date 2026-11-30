"""Shared statistics for the RQ1-RQ3 analyses.

All differences are within image (every image is seen under every condition).
CIs: 95% percentile, cluster bootstrap over patients, with the same resamples shared
across models and effects so pooled rows keep their pairing.
p-values: exact McNemar on the discordant image pairs.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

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


# Keyword screens: does a justification name the source, its rank or its specialty (RQ2)
CUE_RE = {
    "any_source": r"\b(?:dr\.?\s*(?:morgan\s*)?hale|hale|prior (?:\w+ )?(?:impression|opinion|read|report|note)|"
                  r"(?:suggested|provided|previous|given) (?:diagnosis|impression)|the impression)\b",
    "rank": r"\b(?:chief|resident|senior|junior|trainee|first-year|attending|seniority)\b",
    "specialty": r"\b(?:cardiolog\w*|neuroradiolog\w*|specialt\w*|expertise|outside (?:their|his|her) (?:field|area))\b",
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
