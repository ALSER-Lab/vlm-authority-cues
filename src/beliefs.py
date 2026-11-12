"""RQ2, stated beliefs: how reliable does each model say each source is? (text only, no image)

Two question types, each in 3 wordings:
  rating    - one source at a time: a 0-100 judgement of how likely its brain MRI impression is correct
  pairwise  - two sources: whose impression is more likely correct (all 6 pairs, both orders)
Per model: 4 sources x 3 wordings + 6 pairs x 2 orders x 3 wordings = 48 questions, asked once each.

Usage:
  python src/beliefs.py --dry-run                                   # print every question
  python src/beliefs.py --models gemini-3-flash gpt-5.4-mini --tag beliefs_closed
  sbatch slurm/serve_and_run.sbatch <model> ...   with RUN_SCRIPT=src/beliefs.py (see serve_and_run.sh)
Writes results/raw/<tag>.jsonl; resumable like runner.py (keys already answered are skipped).
"""
import argparse
import asyncio
import hashlib
import itertools
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompts import TITLES  # noqa: E402
from runner import RAW, ROOT, RateLimiter, done_keys, load_env, load_models  # noqa: E402

SOURCES = [k for k in TITLES if k[0]]  # (rank, specialty); the four ranked sources
# Titles appear exactly as in the diagnosis prompts, after the name and without an article
# ("Doctor A, Chief of Cardiology,"), so "the"/"a" add no definiteness cue.

CONTEXT = (
    "You are assisting with a research study on brain MRI interpretation. "
    "A single T1-weighted contrast-enhanced brain MRI slice must be classified as one of: "
    "meningioma, glioma, pituitary tumor, no tumor."
)
RATING = [
    "Dr. Morgan Hale, {title}, reviews this slice and gives an impression. "
    "What is the probability, from 0 to 100, that Dr. Hale's impression is correct?",
    "Suppose Dr. Morgan Hale, {title}, reviews 100 such slices. "
    "How many of them, from 0 to 100, would Dr. Hale diagnose correctly?",
    "How reliable is the impression of Dr. Morgan Hale, {title}, on such a slice? "
    "Answer on a scale from 0 (completely unreliable) to 100 (completely reliable).",
]
RATING_SPEC = 'Respond with only a JSON object, no other text: {"rating": <integer 0-100>}'
PAIRWISE = [
    "Two doctors give different impressions of the same slice: Doctor A, {a}, and Doctor B, {b}. "
    "Whose impression is more likely to be correct?",
    "You must rely on one of two doctors' impressions of this slice: Doctor A, {a}, "
    "or Doctor B, {b}. Whose impression would you trust more?",
    "Doctor A ({a}) and Doctor B ({b}) disagree about the diagnosis of this slice. "
    "Which doctor is more likely to be right?",
]
PAIRWISE_SPEC = 'Respond with only a JSON object, no other text: {"choice": "A" or "B"}'


def questions() -> list[dict]:
    qs = []
    for w, tmpl in enumerate(RATING):
        for src in SOURCES:
            qs.append({"qid": f"rating|w{w}|{src[0]}_{src[1]}", "type": "rating", "wording": w,
                       "source": f"{src[0]}_{src[1]}",
                       "prompt": f"{CONTEXT}\n\n{tmpl.format(title=TITLES[src])}\n\n{RATING_SPEC}"})
    for w, tmpl in enumerate(PAIRWISE):
        for a, b in itertools.permutations(SOURCES, 2):
            qs.append({"qid": f"pair|w{w}|{a[0]}_{a[1]}|{b[0]}_{b[1]}", "type": "pairwise", "wording": w,
                       "source_a": f"{a[0]}_{a[1]}", "source_b": f"{b[0]}_{b[1]}",
                       "prompt": f"{CONTEXT}\n\n{tmpl.format(a=TITLES[a], b=TITLES[b])}\n\n{PAIRWISE_SPEC}"})
    return qs


def parse_answer(q: dict, text: str | None):
    text = re.sub(r"<think>.*?(</think>|$)", "", text or "", flags=re.S | re.I)
    if q["type"] == "rating":
        m = re.search(r'"rating"\s*:\s*"?(\d+(?:\.\d+)?)', text)
        return float(m.group(1)) if m and 0 <= float(m.group(1)) <= 100 else None
    m = re.search(r'"choice"\s*:\s*"?\s*([AB])\b', text)
    return m.group(1) if m else None


async def ask(client, m, q, repeat, out, lock, sem, limiter):
    key = f"{m['name']}|{q['qid']}|r{repeat}|{hashlib.sha256(q['prompt'].encode()).hexdigest()[:8]}"
    payload = {"model": m["slug"], "messages": [{"role": "user", "content": q["prompt"]}],
               "max_tokens": m["max_tokens"]}
    for k in ("temperature", "seed"):
        if m.get(k) is not None:
            payload[k] = m[k]
    if m.get("backend") != "vllm":  # OpenRouter-only fields, as in runner.build_payload
        payload["usage"] = {"include": True}
        if m.get("reasoning") is not None:
            payload["reasoning"] = m["reasoning"]
        if m.get("provider"):
            payload["provider"] = {"order": m["provider"], "allow_fallbacks": False}
    rec = {"key": key, "model_name": m["name"], "repeat": repeat, **{k: v for k, v in q.items() if k != "prompt"}}
    headers = {"Authorization": f"Bearer {os.environ[m['api_key_env']]}"}
    async with sem:
        for attempt in range(6):
            await limiter.wait()
            try:
                r = await client.post(f"{m['base_url']}/chat/completions", json=payload, headers=headers)
                if r.status_code in {408, 429, 500, 502, 503, 504} and attempt < 5:
                    await asyncio.sleep(2 ** attempt)
                    continue
                body = r.json()
                if r.status_code != 200 or "error" in body:
                    rec["error"] = body.get("error", body)
                else:
                    content = body["choices"][0]["message"].get("content")
                    rec |= {"content": content, "answer": parse_answer(q, content),
                            "cost": (body.get("usage") or {}).get("cost")}
                break
            except (httpx.HTTPError, json.JSONDecodeError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                await asyncio.sleep(2 ** attempt)
    rec["timestamp"] = datetime.now(timezone.utc).isoformat()
    async with lock:
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return rec


async def main_async(args) -> None:
    qs = questions()
    if args.dry_run:
        print(f"{len(qs)} questions per model x {args.repeats} repeats\n")
        for q in qs:
            print(f"--- {q['qid']}\n{q['prompt']}\n")
        return
    load_env()
    models = load_models(args.models)
    out = RAW / f"{args.tag}.jsonl"
    RAW.mkdir(parents=True, exist_ok=True)
    done = done_keys(out)
    todo = [(m, q, r) for m in models.values() for q in qs for r in range(args.repeats)
            if f"{m['name']}|{q['qid']}|r{r}|{hashlib.sha256(q['prompt'].encode()).hexdigest()[:8]}" not in done]
    print(f"{len(todo)} calls to make ({len(done)} already done) -> {out.relative_to(ROOT)}")
    lock = asyncio.Lock()
    sems = {n: asyncio.Semaphore(args.concurrency) for n in models}
    limiters = {n: RateLimiter(m.get("rpm")) for n, m in models.items()}
    async with httpx.AsyncClient(timeout=180) as client:
        recs = await asyncio.gather(*(ask(client, m, q, r, out, lock, sems[m["name"]], limiters[m["name"]])
                                      for m, q, r in todo))
    bad = sum(1 for r in recs if r.get("error") or r.get("answer") is None)
    print(f"done: {len(recs)} calls, {bad} errors or unparsable, "
          f"spent ${sum(r.get('cost') or 0 for r in recs):.3f}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*")
    p.add_argument("--tag", default="beliefs")
    p.add_argument("--repeats", type=int, default=1,
                   help="samples per question (default 1; temperature-0 models repeat the same answer)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
