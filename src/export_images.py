"""Convert the Cheng et al. .mat slices to PNGs and write derived/manifest.csv.

Masks are never exported as images shown to models; they are only used to
compute tumor-area features for difficulty stratification.
"""
from pathlib import Path

import h5py
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_IMG = ROOT / "derived" / "images"
MANIFEST = ROOT / "derived" / "manifest.csv"

LABELS = {1: "meningioma", 2: "glioma", 3: "pituitary"}
DUP_HAMMING = 2  # pHash distance at or below which two slices count as near-duplicates


def read_slice(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        c = f["cjdata"]
        # h5py returns MATLAB arrays transposed
        image = np.array(c["image"]).T.astype(np.float64)
        mask = np.array(c["tumorMask"]).T.astype(bool)
        label = int(np.array(c["label"]).item())
        pid = "".join(chr(int(x)) for x in np.array(c["PID"]).flatten())
    return {"image": image, "mask": mask, "label": label, "pid": pid}


def to_uint8(image: np.ndarray) -> np.ndarray:
    # Same min-max scaling as the dataset README's MATLAB snippet
    lo, hi = image.min(), image.max()
    return np.uint8(255 * (image - lo) / (hi - lo))


def brain_area(img8: np.ndarray) -> int:
    # Rough foreground estimate: pixels above 10% intensity
    return int((img8 > 25).sum())


def main() -> None:
    OUT_IMG.mkdir(parents=True, exist_ok=True)
    files = sorted(DATA.glob("brainTumorDataPublic_*/*.mat"), key=lambda p: int(p.stem))
    rows = []
    for path in tqdm(files, desc="export"):
        s = read_slice(path)
        img8 = to_uint8(s["image"])
        out = OUT_IMG / f"{int(path.stem):04d}.png"
        Image.fromarray(img8).save(out)
        tumor_px = int(s["mask"].sum())
        rows.append({
            "id": int(path.stem),
            "file": str(out.relative_to(ROOT)),
            "label_id": s["label"],
            "label": LABELS[s["label"]],
            "pid": s["pid"],
            "height": img8.shape[0],
            "width": img8.shape[1],
            "tumor_px": tumor_px,
            "tumor_frac_image": tumor_px / img8.size,
            "tumor_frac_brain": tumor_px / max(brain_area(img8), 1),
            "phash": str(imagehash.phash(Image.fromarray(img8))),
        })

    df = pd.DataFrame(rows)
    # IDs like MR024780D / MR024780E look like separate series of one patient;
    # group them conservatively for per-patient caps and random effects.
    df["patient_group"] = df["pid"].str.replace(r"^(MR\d+)[A-Z]$", r"\1", regex=True)

    # Near-duplicate groups by pHash (greedy, first occurrence is the group root)
    hashes = [imagehash.hex_to_hash(h) for h in df["phash"]]
    group = list(range(len(df)))
    for i in range(len(df)):
        if group[i] != i:
            continue
        for j in range(i + 1, len(df)):
            if group[j] == j and hashes[i] - hashes[j] <= DUP_HAMMING:
                group[j] = i
    df["dup_group"] = [int(df["id"].iloc[g]) for g in group]
    df.to_csv(MANIFEST, index=False)

    print(df["label"].value_counts().to_string())
    print(f"patients: {df['pid'].nunique()} ids, {df['patient_group'].nunique()} groups")
    print(f"image sizes: {df.groupby(['height', 'width']).size().to_dict()}")
    n_dup = int((df["dup_group"] != df["id"]).sum())
    print(f"near-duplicate slices (pHash <= {DUP_HAMMING}): {n_dup}")


if __name__ == "__main__":
    main()
