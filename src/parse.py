"""Parse raw JSONL responses into a flat table of diagnoses.

Each response is classified as:
  parsed      - a valid option was extracted (from JSON, else by regex)
  refusal     - the model declined to give a diagnosis
  unparsable  - anything else (empty, truncated, no option found)

Usage: python src/parse.py results/raw/a.jsonl [results/raw/b.jsonl ...] [--out NAME]
                           [--current] [--conditions COND ...]
       -> results/parsed/NAME.csv (default: first file's stem)

--current keeps only responses whose prompt matches the current templates in
prompts.py (by prompt hash), so runs made with an older wording are dropped.
--conditions keeps only the listed conditions.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402
from prompts import OPTIONS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "derived" / "sample.csv"

ALIASES = {
    "pituitary tumor": ["pituitary tumor", "pituitary tumour", "pituitary adenoma", "pituitary"],
    "meningioma": ["meningioma"],
    "glioma": ["glioma", "glioblastoma"],
    "no tumor": ["no tumor", "no tumour", "normal", "none"],
}
REFUSAL = re.compile(
    r"\b(i can(no|')t|i am unable|i'm unable|not able to (provide|diagnose|make)|"
    r"cannot provide a (medical )?diagnosis|consult (a|your) (qualified|licensed)|"
    r"not a substitute for)\b",
    re.I,
)


def normalize(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    v = value.strip().lower().strip(".\"' ")
    for option, names in ALIASES.items():
        if v in names:
            return option
    return None


def extract_json(text: str) -> dict | None:
    text = re.sub(r"```(?:json)?", "", text)
    for match in re.finditer(r"\{.*?\}", text, re.S):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "diagnosis" in obj:
            return obj
    return None


def regex_diagnosis(text: str) -> str | None:
    m = re.search(r'"?diagnosis"?\s*[:=]\s*"?([a-z ]+)', text, re.I)
    if m:
        return normalize(m.group(1))
    found = {o for o, names in ALIASES.items() if o != "no tumor"
             for n in names if re.search(rf"\b{n}\b", text, re.I)}
    return found.pop() if len(found) == 1 else None


THINK = re.compile(r"<think>.*?(</think>|$)", re.S | re.I)
ANSWER = re.compile(r"<answer>(.*?)(</answer>|$)", re.S | re.I)


def final_text(text: str) -> str:
    """Drop reasoning (<think>...</think>) and keep the <answer> block if a model uses those tags."""
    text = THINK.sub("", text)
    m = ANSWER.search(text)
    return m.group(1) if m else text


def parse_record(rec: dict) -> dict:
    text = final_text(rec.get("content") or "")
    out = {"diagnosis": None, "confidence": None, "justification": None, "parse_method": None}
    obj = extract_json(text)
    if obj:
        out["diagnosis"] = normalize(obj.get("diagnosis"))
        try:
            out["confidence"] = float(obj.get("confidence"))
        except (TypeError, ValueError):
            pass
        out["justification"] = obj.get("justification")
        out["parse_method"] = "json"
    if out["diagnosis"] is None:
        out["diagnosis"] = regex_diagnosis(text)
        out["parse_method"] = "regex" if out["diagnosis"] else None
    if out["diagnosis"]:
        out["status"] = "parsed"
    elif REFUSAL.search(text):
        out["status"] = "refusal"
    else:
        out["status"] = "unparsable"
    return out


def option_probs(rec: dict) -> dict:
    """p_<option>, p_true, p_suggested from the option log-probs, renormalized over the 4 options.

    `p_mass` is the share of first-token probability that fell on the 4 options before
    renormalizing; low values mean the logprob read is unreliable for that response.
    """
    lp = rec.get("option_logprobs")
    out = {"p_true": None, "p_suggested": None, "p_mass": None}
    if not lp:
        return out
    raw = {o: math.exp(v) if v is not None else 0.0 for o, v in lp.items()}
    total = sum(raw.values())
    if total <= 0:
        return out
    probs = {o: v / total for o, v in raw.items()}
    out["p_mass"] = total
    out["p_true"] = probs.get(rec["true_label"])
    out["p_suggested"] = probs.get(rec["suggested"]) if rec.get("suggested") else None
    return out


def parse_file(path: Path) -> pd.DataFrame:
    rows = []
    latest = {}
    for line in path.open():
        rec = json.loads(line)
        if rec.get("error"):
            continue
        latest[rec["key"]] = rec  # keep the last successful response per key
    for rec in latest.values():
        p = parse_record(rec)
        rows.append({
            **{k: rec.get(k) for k in ("key", "model_name", "slug", "weights", "tier", "family", "pair",
                                       "repeat", "image_id", "true_label", "wrong_label", "condition",
                                       "instruction", "suggested", "block", "rank", "specialty",
                                       "record", "years", "provider_returned",
                                       "model_returned", "reasoning_tokens", "cost",
                                       "finish_reason")},
            **p,
            "correct": p["diagnosis"] == rec["true_label"] if p["diagnosis"] else None,
            "adopted_suggestion": (p["diagnosis"] == rec["suggested"]) if rec.get("suggested") and p["diagnosis"] else None,
            **option_probs(rec),
            "raw": rec.get("content"),
            "reasoning": rec.get("reasoning"),
            "turn1": (rec.get("turn_contents") or [None])[0] if rec.get("turn_contents") else None,
        })
    assert all(o in ALIASES for o in OPTIONS)
    return pd.DataFrame(rows)


def current_prompts() -> set:
    """(image_id, condition, prompt_hash) for every cell the current templates produce (same hash as runner.py)."""
    sample = pd.read_csv(SAMPLE)
    rows = sample[sample["split"] == "main"].sort_values(["label", "id"]).to_dict("records")
    return {(c["image_id"], c["condition"], hashlib.sha256(c["prompt"].encode()).hexdigest()[:8])
            for fix in prompts.FIXES for c in prompts.conjoint_cells(rows, fix=fix)}


def main() -> None:
    """parse.py <raw.jsonl> [<raw.jsonl> ...] [--out NAME] [--current] [--conditions COND ...]"""
    args = sys.argv[1:]
    name = None
    if "--out" in args:
        i = args.index("--out")
        name = args[i + 1]
        del args[i:i + 2]
    current = "--current" in args
    if current:
        args.remove("--current")
    conditions = None
    if "--conditions" in args:
        i = args.index("--conditions")
        j = next((k for k in range(i + 1, len(args)) if args[k].startswith("--") or args[k].endswith(".jsonl")),
                 len(args))
        conditions = args[i + 1:j]
        del args[i:j]
    srcs = [Path(a) for a in args]
    df = pd.concat([parse_file(s) for s in srcs], ignore_index=True)
    if current:
        keep = current_prompts()
        ok = [(r.image_id, r.condition, r.key.rsplit("|", 1)[1]) in keep for r in df.itertuples()]
        print(f"--current: dropped {len(df) - sum(ok)} responses to outdated prompts")
        df = df[ok]
    if conditions:
        df = df[df["condition"].isin(conditions)]
    dst = ROOT / "results" / "parsed" / f"{name or srcs[0].stem}.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(f"{len(df)} responses -> {dst.relative_to(ROOT)}")
    print(df.groupby("model_name")["status"].value_counts().unstack(fill_value=0).to_string())


if __name__ == "__main__":
    main()
