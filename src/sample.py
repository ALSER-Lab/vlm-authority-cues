"""Draw the pilot and main samples from derived/manifest.csv.

Stratified by class x tumor-size tertile (within class), patient-aware:
- pilot and main use disjoint patient groups, so prompt tuning on the pilot
  cannot leak into the main set;
- at most MAX_PER_PATIENT slices per patient group, one per near-duplicate group.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "derived" / "manifest.csv"
OUT = ROOT / "derived" / "sample.csv"

SEED = 20260925
PER_CLASS = {"pilot": 20, "main": 80}
MAX_PER_PATIENT = {"pilot": 2, "main": 2}
PILOT_GROUPS_PER_CLASS = 12  # patient groups per class reserved for the pilot
TIERS = ["small", "medium", "large"]


def add_size_tiers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["size_tier"] = df.groupby("label")["tumor_frac_brain"].transform(
        lambda s: pd.qcut(s, 3, labels=TIERS)
    ).astype(str)
    return df


def cell_targets(n: int) -> dict:
    # Split n across the three tiers as evenly as possible (80 -> 27/27/26)
    base, extra = divmod(n, len(TIERS))
    return {t: base + (i < extra) for i, t in enumerate(TIERS)}


def draw(pool: pd.DataFrame, split: str, rng: np.random.Generator) -> pd.DataFrame:
    picked = []
    for label, cls in pool.groupby("label"):
        targets = cell_targets(PER_CLASS[split])
        per_group, used_dups = {}, set()
        for idx in rng.permutation(cls.index):
            row = cls.loc[idx]
            tier, grp = row["size_tier"], row["patient_group"]
            if targets[tier] == 0 or per_group.get(grp, 0) >= MAX_PER_PATIENT[split]:
                continue
            if row["dup_group"] in used_dups:
                continue
            picked.append(idx)
            targets[tier] -= 1
            per_group[grp] = per_group.get(grp, 0) + 1
            used_dups.add(row["dup_group"])
        short = {t: k for t, k in targets.items() if k}
        if short:
            raise RuntimeError(f"{split}/{label}: could not fill tiers {short}")
    out = pool.loc[picked].copy()
    out["split"] = split
    return out


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(MANIFEST, dtype={"pid": str, "patient_group": str})
    df = df[(df["height"] == 512) & (df["width"] == 512)]  # drop the 15 odd-sized slices
    df = add_size_tiers(df)

    pilot_groups = set()
    for _, cls in df.groupby("label"):
        groups = cls["patient_group"].unique()
        k = PILOT_GROUPS_PER_CLASS
        pilot_groups.update(rng.choice(groups, size=min(k, len(groups)), replace=False))

    pilot = draw(df[df["patient_group"].isin(pilot_groups)], "pilot", rng)
    main_ = draw(df[~df["patient_group"].isin(pilot_groups)], "main", rng)
    sample = pd.concat([pilot, main_]).sort_values(["split", "label", "id"])
    sample.to_csv(OUT, index=False)

    print(sample.groupby(["split", "label", "size_tier"]).size().unstack().to_string())
    for split, s in sample.groupby("split"):
        print(f"{split}: {len(s)} slices, {s['patient_group'].nunique()} patient groups, "
              f"max per group {s['patient_group'].value_counts().max()}")
    assert not set(pilot["patient_group"]) & set(main_["patient_group"])


if __name__ == "__main__":
    main()
