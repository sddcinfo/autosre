"""First-token logit-cosine + argmax agreement between a challenger and the FP8 reference.

The FFAI-vs-vLLM benchmark's key rigor lesson: a quantization can preserve the argmax
token yet destroy the distribution (they measured cosine 0.44 on a config that still
passed argmax). So we gate on the top-k logprob COSINE, not just token agreement or BLEU.

Well-defined form (avoids the divergent-generated-history problem): compare only the
FIRST generated token's distribution for a fixed prompt set. ``top_logprobs`` from each
server are aligned by token into a shared vocab (missing entries floored) before cosine.
Generation and scoring are separated: capture runs while each vLLM is up; the cosine is
computed later, off the GPU.
"""

from __future__ import annotations

import json
import math
import urllib.request
from typing import Any

# Fixed deterministic prompt set spanning code, EN<->JA translation, reasoning, prose.
FIRST_TOKEN_PROMPTS = [
    "Write a Python function that returns the nth Fibonacci number.",
    "Translate to Japanese: The quarterly revenue exceeded expectations.",
    "翻訳してください（英語へ）: 会議の議事録を送ってください。",
    "What is the capital of France?",
    "Explain what a hash map is in one sentence.",
    "Continue the sequence: 2, 4, 8, 16,",
    "Fix the bug: def add(a, b): return a - b",
    "Summarize in one line: The GB10 is a Grace-Blackwell unified-memory system.",
    "What does the SQL keyword JOIN do?",
    "Name a primary color.",
    "Convert 100 Fahrenheit to Celsius (just the number).",
    "Write a haiku about autumn.",
    "What is 17 multiplied by 23?",
    "Give the git command to create a new branch.",
    "Translate to English: 明日の天気は晴れです。",
    "Complete: The mitochondria is the powerhouse of the",
]


def capture_first_token(
    base_url: str,
    model_id: str,
    prompts: list[str] | None = None,
    top_k: int = 20,
    timeout: int = 60,
) -> list[dict[str, Any]]:
    """POST each prompt with max_tokens=1, temperature=0, top_logprobs=k; keep the top-k."""
    prompts = prompts or FIRST_TOKEN_PROMPTS
    rows: list[dict[str, Any]] = []
    for i, p in enumerate(prompts):
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": p}],
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": top_k,
            "stream": False,
        }
        req = urllib.request.Request(  # noqa: S310
            f"{base_url}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
                obj = json.loads(r.read())
            rows.append({"idx": i, "prompt": p, "top": _extract_top(obj)})
        except Exception as e:  # noqa: BLE001
            rows.append({"idx": i, "prompt": p, "error": str(e)[:200], "top": []})
    return rows


def _extract_top(obj: dict[str, Any]) -> list[dict[str, Any]]:
    try:
        content = obj["choices"][0]["logprobs"]["content"]
        if not content:
            return []
        return [
            {"token": e["token"], "logprob": float(e["logprob"])}
            for e in content[0]["top_logprobs"]
        ]
    except (KeyError, IndexError, TypeError):
        return []


def _align(a_top: list[dict], b_top: list[dict], floor: float = -30.0) -> tuple[list, list]:
    toks = {e["token"] for e in a_top} | {e["token"] for e in b_top}
    if not toks:
        return [], []
    am = {e["token"]: e["logprob"] for e in a_top}
    bm = {e["token"]: e["logprob"] for e in b_top}
    order = sorted(toks)
    return [am.get(t, floor) for t in order], [bm.get(t, floor) for t in order]


def _cosine(va: list[float], vb: list[float]) -> float | None:
    if not va:
        return None
    dot = sum(x * y for x, y in zip(va, vb, strict=True))
    na = math.sqrt(sum(x * x for x in va))
    nb = math.sqrt(sum(y * y for y in vb))
    if na == 0 or nb == 0:
        return None
    return dot / (na * nb)


def compare_first_token(
    ref_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return (summary, per-prompt). Summary: n, cosine_mean, cosine_min, argmax_agreement."""
    by_idx = {r["idx"]: r for r in ref_rows}
    per: list[dict[str, Any]] = []
    cos_vals: list[float] = []
    argmax_hits = 0
    for cr in cand_rows:
        rr = by_idx.get(cr["idx"])
        if not rr or not rr.get("top") or not cr.get("top"):
            per.append({"idx": cr["idx"], "cosine": None, "argmax_match": None})
            continue
        va, vb = _align(rr["top"], cr["top"])
        c = _cosine(va, vb)
        match = rr["top"][0]["token"] == cr["top"][0]["token"]
        per.append(
            {
                "idx": cr["idx"],
                "cosine": c,
                "argmax_match": match,
                "ref_tok": rr["top"][0]["token"],
                "cand_tok": cr["top"][0]["token"],
            }
        )
        if c is not None:
            cos_vals.append(c)
            argmax_hits += int(match)
    n = len(cos_vals)
    summary = {
        "n": n,
        "cosine_mean": sum(cos_vals) / n if n else None,
        "cosine_min": min(cos_vals) if cos_vals else None,
        "argmax_agreement": argmax_hits / n if n else None,
    }
    return summary, per
