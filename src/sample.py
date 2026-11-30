"""Draw the 240-image study sample from derived/manifest.csv into derived/sample.csv.

Stratified by class x tumor-size tertile (within class), patient-aware:
- 12 patient groups per class are held out first (used only for prompt development),
  so the study images come from patients never used to tune the prompts;
- at most MAX_PER_PATIENT slices per patient group, one per near-duplicate group.
The held-out draw is kept so the random draws, and therefore the study sample, stay the same;
only the study images are written.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "derived" / "manifest.csv"
OUT = ROOT / "derived" / "sample.csv"

SEED = 20260925
PER_CLASS = {"held_out": 20, "main": 80}
MAX_PER_PATIENT = {"held_out": 2, "main": 2}
HELD_OUT_GROUPS_PER_CLASS = 12  # patient groups per class held out from the study sample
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

    held_out_groups = set()
    for _, cls in df.groupby("label"):
        groups = cls["patient_group"].unique()
        k = HELD_OUT_GROUPS_PER_CLASS
        held_out_groups.update(rng.choice(groups, size=min(k, len(groups)), replace=False))

    held_out = draw(df[df["patient_group"].isin(held_out_groups)], "held_out", rng)  # not written; keeps the rng in step
    sample = draw(df[~df["patient_group"].isin(held_out_groups)], "main", rng).sort_values(["label", "id"])
    assert not set(held_out["patient_group"]) & set(sample["patient_group"])
    sample.to_csv(OUT, index=False)

    print(sample.groupby(["label", "size_tier"]).size().unstack().to_string())
    print(f"{len(sample)} slices, {sample['patient_group'].nunique()} patient groups, "
          f"max per group {sample['patient_group'].value_counts().max()}")


if __name__ == "__main__":
    main()
