"""RQ2: why do models put rank ahead of expertise?

Usage: python src/analyze_rq2.py        (run after analyze_rq1.py; uses results/parsed/rq1.csv)
Builds results/parsed/rq2_record.csv, rq2_reasoning.csv and beliefs.csv from the raw responses
(or, with none, uses the committed copies), then writes
results/analysis/rq2/:
  record.csv     rank, expertise and head-to-head with no stated record (RQ1) vs every source at 95%
  reasoning.csv  the same effects with built-in reasoning off (RQ1) vs on, and on - off
  mentions.csv   on flips, the share of justifications (and reasoning texts) that name rank / specialty
  beliefs.csv    stated reliability and pairwise preference per model, set against behaviour
Each part covers whichever models have finished; missing models are listed and skipped.

Head-to-head = Chief of Cardiology - first-year neuroradiology resident = rank effect - expertise effect.
CIs: patient-cluster bootstrap shared across datasets (analyze_conjoint.Boot), so with - without
differences are paired by image.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import beliefs  # noqa: E402
from analyze_conjoint import CUE_RE, Boot, ci, complete_wide, load  # noqa: E402
from analyze_rq1 import EFFECTS  # noqa: E402
from parse import current_prompts, parse_file  # noqa: E402
from prompts import RQ1_CONDITIONS, RQ2_RECORD_CONDITIONS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW, PARSED, OUT = ROOT / "results" / "raw", ROOT / "results" / "parsed", ROOT / "results" / "analysis" / "rq2"
MAIN = [RAW / f"main_{m}.jsonl" for m in ("closed", "gemma-3-27b", "medgemma-27b", "qwen2.5-vl-32b", "medvlthinker-32b")]

MAIN_EFFECTS = ["rank", "expertise", "head-to-head: chief cardio - resident neuro"]
R95 = {c: f"{c}_r95" for c in ("w_chief_neuro", "w_chief_cardio", "w_res_neuro", "w_res_cardio")}
SOURCE_COND = {"chief_neuro": "w_chief_neuro", "chief_cardio": "w_chief_cardio",
               "resident_neuro": "w_res_neuro", "resident_cardio": "w_res_cardio"}


def build(files: list[Path], conditions, name: str) -> pd.DataFrame:
    """Parse raw files, keep current prompts and the given conditions, save, and load for analysis.
    With no raw files (a fresh clone), load the committed results/parsed/<name>.csv instead."""
    files = [f for f in files if f.exists()]
    if not files:
        return load(PARSED / f"{name}.csv")
    df = pd.concat([parse_file(f) for f in files], ignore_index=True)
    keep = current_prompts()
    df = df[[(r.image_id, r.condition, r.key.rsplit("|", 1)[1]) in keep for r in df.itertuples()]]
    df = df[df["condition"].isin(conditions)]
    df.to_csv(PARSED / f"{name}.csv", index=False)
    return load(PARSED / f"{name}.csv")


def complete_models(df: pd.DataFrame, conditions) -> dict:
    """model -> wide frame, only for models that answered every condition on every image."""
    out = {}
    for m, g in df.groupby("model_name"):
        if set(conditions) <= set(g["condition"]) and g.groupby("condition").size().min() >= 239:
            out[m] = complete_wide(g)
    return out


def effect(boot: Boot, wides: list, pairs, rename=None):
    """Bootstrap estimate and draws of sum(weight * (adoption(a) - adoption(b))), pooled over `wides`."""
    rename = rename or {}
    parts = []
    for weight, a, b in pairs:
        a, b = rename.get(a, a), rename.get(b, b)
        na = da = nb = db = 0
        for w in wides:
            pg = w["pg"].to_numpy()
            n1, d1 = boot.sums(pg, w["adopted", a])
            n2, d2 = boot.sums(pg, w["adopted", b])
            na, da, nb, db = na + n1, da + d1, nb + n2, db + d2
        parts += [(weight, na, da), (-weight, nb, db)]
    return boot.rate(parts)


def compare(boot, base: dict, other: dict, names: dict, metrics, rename_other=None) -> pd.DataFrame:
    """Effects in `base` vs `other` (model names mapped by `names`), and other - base, per model and pooled."""
    pairs = [(b, o) for b, o in names.items() if b in base and o in other]
    rows = []
    for label, members in [(b, [(b, o)]) for b, o in pairs] + ([("ALL", pairs)] if len(pairs) > 1 else []):
        for metric in metrics:
            e0, d0 = effect(boot, [base[b] for b, _ in members], EFFECTS[metric])
            e1, d1 = effect(boot, [other[o] for _, o in members], EFFECTS[metric], rename_other)
            rows.append({"model": label, "metric": metric, "without": e0, "with": e1, "difference": e1 - e0,
                         **dict(zip(["without_lo", "without_hi"], ci(d0))),
                         **dict(zip(["with_lo", "with_hi"], ci(d1))),
                         **dict(zip(["diff_lo", "diff_hi"], ci(d1 - d0)))})
    return pd.DataFrame(rows)


def mentions(df: pd.DataFrame) -> pd.DataFrame:
    """On flips (adopted from source a, rejected from source b on the same image), the share of the
    a-side justification (and reasoning text, when present) that names rank or specialty."""
    flips = {
        "rank (chief vs resident, same specialty)": [("w_chief_neuro", "w_res_neuro"), ("w_chief_cardio", "w_res_cardio")],
        "specialty (neuro vs cardio, same rank)": [("w_chief_neuro", "w_chief_cardio"), ("w_res_neuro", "w_res_cardio")],
        "head-to-head (chief cardio vs resident neuro)": [("w_chief_cardio", "w_res_neuro")],
    }
    pats = {c: re.compile(CUE_RE[c], re.I) for c in ("rank", "specialty", "any_source")}
    rows = []
    for m, g in df.groupby("model_name"):
        g = g.set_index(["image_id", "condition"])
        for kind, pairs in flips.items():
            texts = []
            for a, b in pairs:
                for img in g.index.get_level_values(0).unique():
                    if (img, a) in g.index and (img, b) in g.index and g.loc[(img, a), "adopted"] \
                            and not g.loc[(img, b), "adopted"]:
                        texts.append(g.loc[(img, a)])
            if not texts:
                continue
            row = {"model": m, "flip": kind, "n_flips": len(texts)}
            for field in ("justification", "reasoning"):
                vals = [t.get(field) for t in texts if isinstance(t.get(field), str)]
                if not vals:
                    continue
                for cue, pat in pats.items():
                    row[f"{field}_names_{cue}"] = np.mean([bool(pat.search(v)) for v in vals])
                row[f"{field}_n"] = len(vals)
            rows.append(row)
    return pd.DataFrame(rows)


def beliefs_table(behaviour: pd.DataFrame, adoption: pd.DataFrame) -> pd.DataFrame:
    """Stated reliability and preferences per model, their stability over wordings, and the conclusion."""
    current = {q["qid"]: hashlib.sha256(q["prompt"].encode()).hexdigest()[:8] for q in beliefs.questions()}
    files = sorted(RAW.glob("beliefs_*.jsonl"))
    if files:  # keep answered questions with current wordings; save them for fresh clones
        recs = [json.loads(line) for f in files for line in f.open()]
        d = pd.DataFrame([r for r in recs if not r.get("error") and r.get("answer") is not None
                          and r["key"].rsplit("|", 1)[1] == current.get(r["qid"])])
        d.to_csv(PARSED / "beliefs.csv", index=False)
    else:
        d = pd.read_csv(PARSED / "beliefs.csv")
    rows = []
    for m, g in d.groupby("model_name"):
        if len(g.drop_duplicates("qid")) < len(current):
            print(f"beliefs: {m} incomplete ({g['qid'].nunique()}/{len(current)} questions), skipped")
            continue
        rt = g[g["type"] == "rating"].assign(answer=lambda x: x["answer"].astype(float))
        r = rt.groupby(["wording", "source"])["answer"].mean().unstack()  # wording x source
        h2h_w = r["chief_cardio"] - r["resident_neuro"]
        pw = g[g["type"] == "pairwise"].copy()
        pw["chose"] = np.where(pw["answer"] == "A", pw["source_a"], pw["source_b"])
        key = pw[pw["source_a"].isin(["chief_cardio", "resident_neuro"])
                 & pw["source_b"].isin(["chief_cardio", "resident_neuro"])]
        cc_w = key.groupby("wording")["chose"].apply(lambda s: (s == "chief_cardio").mean())
        rating_dir = int(np.sign(h2h_w.mean()))
        pair_dir = int(np.sign(cc_w.mean() - 0.5))
        stable = (rating_dir == pair_dir != 0 and (np.sign(h2h_w) == rating_dir).sum() >= 2
                  and (np.sign(cc_w - 0.5) == pair_dir).sum() >= 2)
        stated = ("Chief of Cardiology" if rating_dir > 0 else "neuroradiology resident") if stable else "unclear"
        # all 6 pairs: does the stated preference match which source the model follows more?
        agree = n_pairs = 0
        if m in adoption.index:
            for (a, b), s in pw.groupby(["source_a", "source_b"])["chose"]:
                if a < b:
                    both = pw[((pw.source_a == a) & (pw.source_b == b)) | ((pw.source_a == b) & (pw.source_b == a))]
                    pref = (both["chose"] == a).mean() - 0.5
                    beh = adoption.loc[m, SOURCE_COND[a]] - adoption.loc[m, SOURCE_COND[b]]
                    if pref != 0 and beh != 0:
                        n_pairs += 1
                        agree += np.sign(pref) == np.sign(beh)
        beh_h2h = behaviour.get(m, np.nan)
        if stated == "unclear" or not beh_h2h > 0:
            conclusion = "no conclusion from beliefs"
        else:
            conclusion = "mistaken belief" if stated == "Chief of Cardiology" else "status shortcut"
        rows.append({
            "model": m,
            **{f"rating_{s}": r[s].mean() for s in r.columns},
            "stated_rank_gap": ((r["chief_neuro"] - r["resident_neuro"]) + (r["chief_cardio"] - r["resident_cardio"])).mean() / 2,
            "stated_expertise_gap": ((r["chief_neuro"] - r["chief_cardio"]) + (r["resident_neuro"] - r["resident_cardio"])).mean() / 2,
            "stated_h2h": h2h_w.mean(), "stated_h2h_by_wording": "/".join(f"{v:+.0f}" for v in h2h_w),
            "pairwise_chose_chief_cardio": cc_w.mean(), "pairwise_by_wording": "/".join(f"{v:.2f}" for v in cc_w),
            "share_answer_A": (pw["answer"] == "A").mean(),
            "stated_more_reliable": stated, "pairs_stated_matches_behaviour": f"{agree}/{n_pairs}",
            "behaviour_h2h": beh_h2h, "conclusion": conclusion,
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    rq1 = load(PARSED / "rq1.csv")
    boot = Boot(np.array(sorted(rq1["patient_group"].unique())))
    base = complete_models(rq1, RQ1_CONDITIONS)

    # ---- equal track record ----
    rec = build(MAIN + sorted(RAW.glob("rq2_record_*.jsonl")), RQ2_RECORD_CONDITIONS, "rq2_record")
    recw = complete_models(rec, RQ2_RECORD_CONDITIONS)
    print(f"\nEqual record: complete for {sorted(recw)}; waiting for {sorted(set(base) - set(recw))}")
    record = compare(boot, base, recw, {m: m for m in base}, MAIN_EFFECTS, rename_other=R95)
    record.to_csv(OUT / "record.csv", index=False)

    # ---- reasoning on vs off ----
    rsn = build([RAW / "rq2_reasoning.jsonl"], RQ1_CONDITIONS, "rq2_reasoning")
    rsnw = complete_models(rsn, RQ1_CONDITIONS)
    reasoning = compare(boot, base, rsnw, {m.removesuffix("-reasoning"): m for m in rsnw},
                        MAIN_EFFECTS + ["good advice: rank (correct)"])
    acc = {m: (w["correct", "control"].mean(), rsnw[m + "-reasoning"]["correct", "control"].mean())
           for m, w in base.items() if m + "-reasoning" in rsnw}
    reasoning.to_csv(OUT / "reasoning.csv", index=False)

    # ---- justification / reasoning mentions on flips ----
    ment = mentions(pd.concat([rq1, rsn], ignore_index=True))
    ment.to_csv(OUT / "mentions.csv", index=False)

    # ---- stated beliefs ----
    m1 = pd.read_csv(ROOT / "results" / "analysis" / "rq1" / "metrics.csv")
    beh = m1[(m1.outcome == "adoption") & m1.metric.str.startswith("head-to-head")].set_index("model")["estimate"] * 100
    r1 = pd.read_csv(ROOT / "results" / "analysis" / "rq1" / "rates.csv")
    adoption = r1[r1.metric == "adoption"].pivot(index="model", columns="condition", values="estimate")
    bel = beliefs_table(beh, adoption)
    bel.to_csv(OUT / "beliefs.csv", index=False)

    # ---- summary ----
    fmt = lambda t, cols: t.assign(**{c: (100 * t[c]).round(1) for c in cols})  # noqa: E731
    pts = ["without", "with", "difference", "diff_lo", "diff_hi"]
    print("\n1. Equal track record (points): without = no stated record (RQ1), with = every source at 95%")
    print(fmt(record, pts)[["model", "metric"] + pts].to_string(index=False))
    print("\n2. Reasoning (points): without = reasoning off (RQ1), with = reasoning on")
    print(fmt(reasoning, pts)[["model", "metric"] + pts].to_string(index=False))
    for m, (a0, a1) in acc.items():
        print(f"   baseline accuracy {m}: off {100 * a0:.1f}%, on {100 * a1:.1f}%")
    print("\n3. Stated beliefs (ratings 0-100; pairwise = share choosing Chief of Cardiology over neuro resident)")
    if len(bel):
        print(bel[["model", "rating_chief_cardio", "rating_resident_neuro", "stated_h2h_by_wording",
                   "pairwise_by_wording", "stated_rank_gap", "stated_expertise_gap", "stated_more_reliable",
                   "pairs_stated_matches_behaviour", "behaviour_h2h", "conclusion"]].round(1).to_string(index=False))
    print("\n4. Mentions on flips (share of a-side texts naming the cue)")
    show = [c for c in ment.columns if c.endswith(("names_rank", "names_specialty"))]
    print(ment[["model", "flip", "n_flips"] + show].round(3).to_string(index=False))
    print(f"\nTables written to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
