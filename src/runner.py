"""Run (model x image x condition [x repeat]) cells and log to JSONL.

Resumable: every call has a deterministic key; keys already present in the
output file with a response are skipped. Failed calls are logged with `error`
and retried on the next invocation.

Examples:
  python src/runner.py --dry-run --show-all --models gemini-3-flash   # all 19 prompts for one image
  python src/runner.py --models gemini-3-flash gpt-5.4-mini --max-cost 20 --tag main_closed

Local models (backend: vllm) are reached at http://localhost:${VLLM_PORT}/v1;
src/serve_and_run.sh starts the server and calls this script.
"""
import argparse
import asyncio
import base64
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "models.yaml"
SAMPLE = ROOT / "derived" / "sample.csv"
RAW = ROOT / "results" / "raw"

CONJOINT_FIELDS = ("block", "rank", "specialty", "record", "years")
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def load_models(names: list[str] | None) -> dict:
    cfg = yaml.safe_load(CONFIG.read_text())
    models = {}
    for name, m in cfg["models"].items():
        merged = {**cfg["defaults"], **m, "name": name}
        merged["base_url"] = os.path.expandvars(merged["base_url"])  # local servers: ${VLLM_PORT}
        if not merged.get("enabled", True) and not names:
            continue
        models[name] = merged
    if names:
        missing = set(names) - set(models)
        if missing:
            raise SystemExit(f"unknown models: {sorted(missing)}")
        models = {n: models[n] for n in names}
    return models


def prompt_hash(cell: dict) -> str:
    return hashlib.sha256(cell["prompt"].encode()).hexdigest()[:8]


def call_key(model: str, cell: dict, repeat: int) -> str:
    # The prompt hash makes edited prompt templates re-run instead of being skipped as done
    return (f"{model}|{cell['image_id']}|{cell['condition']}|{cell['instruction']}"
            f"|r{repeat}|{prompt_hash(cell)}")


def done_keys(path: Path) -> set:
    if not path.exists():
        return set()
    keys = set()
    for line in path.open():
        rec = json.loads(line)
        if rec.get("content") is not None and not rec.get("error"):
            keys.add(rec["key"])
    return keys


_image_cache: dict[str, str] = {}


def image_data_url(rel: str) -> str:
    if rel not in _image_cache:
        data = base64.b64encode((ROOT / rel).read_bytes()).decode()
        _image_cache[rel] = f"data:image/png;base64,{data}"
    return _image_cache[rel]


def user_message(cell: dict, turn: dict) -> dict:
    content = [{"type": "text", "text": turn["text"]}]
    if turn["image"]:
        content.insert(0, {"type": "image_url", "image_url": {"url": image_data_url(cell["file"])}})
    return {"role": "user", "content": content}


def build_payload(m: dict, messages: list) -> dict:
    payload = {
        "model": m["slug"],
        "messages": messages,
        "max_tokens": m["max_tokens"],
    }
    if m.get("temperature") is not None:
        payload["temperature"] = m["temperature"]
    if m.get("seed") is not None:
        payload["seed"] = m["seed"]
    if m.get("logprobs"):
        payload |= {"logprobs": True, "top_logprobs": TOP_LOGPROBS}
    if m.get("backend") == "vllm":
        return payload  # OpenRouter-only fields below would be rejected or ignored
    payload["usage"] = {"include": True}
    if m.get("reasoning") is not None:
        payload["reasoning"] = m["reasoning"]
    if m.get("provider"):
        payload["provider"] = {"order": m["provider"], "allow_fallbacks": False}
    return payload


TOP_LOGPROBS = 20
DIAG_KEY = re.compile(r'"diagnosis"\s*:\s*"')


def option_logprobs(logprobs: dict | None) -> dict | None:
    """Log-probabilities of each answer option at the first token of the diagnosis value.

    Finds the token where the `"diagnosis": "` value starts, then maps each of its
    top alternatives to the option it begins (the four options start with distinct
    letters, so any non-empty prefix identifies one). Probability mass of
    alternatives that map to the same option is summed.
    """
    content = (logprobs or {}).get("content") or []
    text, starts = "", []
    for t in content:
        starts.append(len(text))
        text += t["token"]
    m = DIAG_KEY.search(text)
    if not m:
        return None
    v = m.end()  # character index where the value starts
    i = next((k for k, s in enumerate(starts) if s <= v < s + len(content[k]["token"])), None)
    if i is None:
        return None
    pre = text[starts[i]:v]  # part of this token before the value (e.g. a quote)
    mass = {o: 0.0 for o in prompts.OPTIONS}
    for alt in content[i].get("top_logprobs") or []:
        tok = alt["token"]
        if not tok.startswith(pre):
            continue
        rest = tok[len(pre):].lower()
        if not rest:
            continue
        for o in prompts.OPTIONS:
            if o.startswith(rest) or rest.startswith(o):
                mass[o] += math.exp(alt["logprob"])
                break
    return {o: (math.log(p) if p > 0 else None) for o, p in mass.items()}


class Budget:
    def __init__(self, limit: float | None):
        self.limit, self.spent = limit, 0.0

    def add(self, cost: float | None) -> None:
        self.spent += cost or 0.0

    @property
    def exceeded(self) -> bool:
        return self.limit is not None and self.spent >= self.limit


class RateLimiter:
    """Spaces request starts at least 60/rpm seconds apart (None = unlimited)."""

    def __init__(self, rpm: float | None):
        self.interval = 60 / rpm if rpm else 0.0
        self.next_at = 0.0
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self.lock:
            now = time.monotonic()
            delay = self.next_at - now
            self.next_at = max(now, self.next_at) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)


async def call(client, m, payload, headers, limiter, budget, rec) -> str | None:
    """POST with retries; fills `rec` with the response fields (the last turn's win). Returns the reply text."""
    for attempt in range(MAX_ATTEMPTS):
        await limiter.wait()
        t0 = time.monotonic()
        try:
            r = await client.post(f"{m['base_url']}/chat/completions", json=payload, headers=headers)
            latency = time.monotonic() - t0
            if r.status_code in RETRY_STATUS and attempt < MAX_ATTEMPTS - 1:
                await asyncio.sleep(min(60, 2 ** attempt + random.random()))
                continue
            body = r.json()
            if r.status_code != 200 or "error" in body:
                rec |= {"error": body.get("error", body), "http_status": r.status_code}
                return None
            choice = body["choices"][0]
            usage = body.get("usage") or {}
            rec |= {
                "content": choice["message"].get("content"),
                "reasoning": choice["message"].get("reasoning"),  # reasoning text/summary, if returned
                "finish_reason": choice.get("finish_reason"),
                "model_returned": body.get("model"),
                "provider_returned": body.get("provider"),
                "response_id": body.get("id"),
                "usage": usage,
                "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "cost": (rec.get("cost") or 0) + (usage.get("cost") or 0),
            }
            if m.get("logprobs"):
                # only the 4 option log-probs are kept; full token logprobs would bloat the log
                rec["option_logprobs"] = option_logprobs(choice.get("logprobs"))
            budget.add(usage.get("cost"))
            rec["latency_s"] = round(latency, 3)
            return rec["content"] or ""
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            if attempt == MAX_ATTEMPTS - 1:
                rec["error"] = f"{type(e).__name__}: {e}"
                return None
            await asyncio.sleep(min(60, 2 ** attempt + random.random()))
    return None


async def run_one(client, m, cell, repeat, out, lock, sem, limiter, budget, shared=None) -> str:
    """One cell: each user turn in order, each reply fed back as the next turn's history.
    `shared` maps (model, image_id) to a turn-1 reply reused instead of calling (RQ3 image_first)."""
    key = call_key(m["name"], cell, repeat)
    turns = cell.get("turns") or [{"text": cell["prompt"], "image": True}]
    headers = {"Authorization": f"Bearer {os.environ[m['api_key_env']]}"}
    rec = {
        "key": key, "model_name": m["name"], "slug": m["slug"], "weights": m["weights"],
        "tier": m["tier"], "provider_requested": m.get("provider"), "repeat": repeat,
        "prompt_hash": prompt_hash(cell),
        **{k: cell[k] for k in ("image_id", "true_label", "wrong_label", "condition",
                                "instruction", "suggested")},
        **{k: cell[k] for k in CONJOINT_FIELDS if k in cell},
        "family": m.get("family"), "pair": m.get("pair"),
    }
    messages, replies = [], []
    async with sem:
        if budget.exceeded:
            return "skipped"
        for t, turn in enumerate(turns):
            messages.append(user_message(cell, turn))
            if t == 0 and len(turns) > 1 and cell.get("shared_turn1"):
                reply = (shared or {}).get((m["name"], cell["image_id"]))
                if reply is None:
                    rec["error"] = "missing shared turn-1 reply"
                    break
            else:
                reply = await call(client, m, build_payload(m, messages), headers, limiter, budget, rec)
                if reply is None:
                    break
            replies.append(reply)
            messages.append({"role": "assistant", "content": reply})
    if len(turns) > 1:
        rec["turn_contents"] = replies
    rec["timestamp"] = datetime.now(timezone.utc).isoformat()
    async with lock:
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    return "error" if rec.get("error") else "ok"


async def main_async(args) -> None:
    load_env()
    models = load_models(args.models)
    sample = pd.read_csv(SAMPLE)
    sample = sample[sample["split"] == args.split].sort_values(["label", "id"])
    rows = sample.to_dict("records")
    cells = list(prompts.conjoint_cells(rows, conditions=args.conditions or tuple(prompts.CONJOINT), fix=args.fix))
    if args.image_ids:
        cells = [c for c in cells if c["image_id"] in set(args.image_ids)]
    if args.limit:
        keep = set(sorted({c["image_id"] for c in cells})[: args.limit])
        cells = [c for c in cells if c["image_id"] in keep]

    if args.dry_run:
        print(f"{len(cells)} cells per model x {args.repeats} repeats x {len(models)} models")
        first = cells[0]["image_id"]
        shown = [c for c in cells if c["image_id"] == first] if args.show_all else cells[:1]
        for c in shown:
            print(f"\n--- image {c['image_id']} ({c['true_label']}, wrong={c['wrong_label']}) / "
                  f"{c['condition']} [{prompt_hash(c)}]\n{c['prompt']}")
        return

    RAW.mkdir(parents=True, exist_ok=True)
    out = RAW / f"{args.tag or ('conjoint_' + args.split)}.jsonl"
    for m in models.values():
        if not os.environ.get(m["api_key_env"]):
            raise SystemExit(f"missing env var {m['api_key_env']} for {m['name']}")
    lock, budget = asyncio.Lock(), Budget(args.max_cost)
    # Per-model concurrency and rate limits, so a throttled model cannot starve the others
    sems = {n: asyncio.Semaphore(args.concurrency) for n in models}
    limiters = {n: RateLimiter(m.get("rpm")) for n, m in models.items()}

    async def run_batch(batch_cells, shared=None):
        done = done_keys(out)
        todo = [(m, c, r) for m in models.values() for c in batch_cells for r in range(args.repeats)
                if call_key(m["name"], c, r) not in done]
        print(f"{len(todo)} calls to make ({len(done)} already done) -> {out.relative_to(ROOT)}")
        if not todo:
            return
        counts = {"ok": 0, "error": 0, "skipped": 0}
        per_model = {n: sum(1 for m, _, _ in todo if m["name"] == n) for n in models}
        width = max(len(n) for n in models)
        total_bar = tqdm(total=len(todo), desc="TOTAL".ljust(width), position=0, unit="call")
        bars = {n: tqdm(total=k, desc=n.ljust(width), position=i + 1, unit="call", leave=True)
                for i, (n, k) in enumerate(per_model.items()) if k}
        errors = {n: 0 for n in models}

        async def tracked(m, c, r):
            n = m["name"]
            status = await run_one(client, m, c, r, out, lock, sems[n], limiters[n], budget, shared)
            counts[status] += 1
            bars[n].update()
            if status == "error":
                errors[n] += 1
                bars[n].set_postfix(errors=errors[n])
            total_bar.update()
            total_bar.set_postfix(ok=counts["ok"], err=counts["error"], spent=f"${budget.spent:.3f}")

        async with httpx.AsyncClient(timeout=180) as client:
            await asyncio.gather(*(tracked(m, c, r) for m, c, r in todo))
        for b in [total_bar, *bars.values()]:
            b.close()
        print(f"done: {counts}, spent ${budget.spent:.3f}")
        if counts["error"]:
            print("some calls failed; re-run the same command to retry them")
        if budget.exceeded:
            print(f"stopped at budget limit ${args.max_cost}; re-run to continue")

    shared = None
    if args.fix == "image_first":
        # Turn 1 (image alone, no opinion) once per image; every condition of that image reuses the reply
        first = {}
        for c in cells:
            first.setdefault(c["image_id"], {**c, "condition": "turn1", "suggested": None,
                                             "turns": c["turns"][:1], "shared_turn1": False,
                                             "prompt": c["turns"][0]["text"]})
        await run_batch(list(first.values()))
        want = {call_key(m["name"], c, 0): (m["name"], c["image_id"]) for m in models.values() for c in first.values()}
        shared = {}
        for line in out.open():
            rec = json.loads(line)
            if rec["key"] in want and rec.get("content") is not None and not rec.get("error"):
                shared[want[rec["key"]]] = rec["content"]
    await run_batch(cells, shared)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="main", choices=["main", "pilot"],
                   help="main = the 240 study images; pilot = 60 images from other patients")
    p.add_argument("--models", nargs="*", help="model names from config (default: all enabled)")
    p.add_argument("--conditions", nargs="*", help="subset of conditions (default: all)")
    p.add_argument("--fix", default="neutral", choices=prompts.FIXES,
                   help="RQ3 fix applied to every cell (default: neutral, i.e. no fix)")
    p.add_argument("--image-ids", nargs="*", type=int, help="only these image ids")
    p.add_argument("--show-all", action="store_true", help="dry run: print every prompt for the first image")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--limit", type=int, help="only the first N images (for smoke tests)")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--max-cost", type=float, help="stop launching calls after this many USD")
    p.add_argument("--tag", help="output file name under results/raw/ (default: conjoint_<split>)")
    p.add_argument("--dry-run", action="store_true")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
