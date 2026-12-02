"""COMP702: Claude Sonnet 5.5 via OpenRouter -> Anthropic (separate experiment).

Place this beside main.py in commonsense_lab_starter. The 360 requests are:
  40 scenario families x 3 conditions x 3 independent repetitions.

Run:
    python claude_sonnet55_experiment.py --dry-run
    python claude_sonnet55_experiment.py --limit 3
    python claude_sonnet55_experiment.py --limit 30
    python claude_sonnet55_experiment.py --full

Only --limit/--full incur API charges. The script never edits the frozen dataset,
existing Azure/Grok/Gemini outputs, or the .env file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from commonsense_lab.experiment import build_prompt, parse_answer, validate_dataset

FROZEN = ROOT / "data" / "frozen" / "scenarios_final_v1.json"
FROZEN_SHA256 = "f5dd78696e34cb5538383b876c92476a73986ccd960e219380d6ad063dc2cc45"
OUTPUT = ROOT / "outputs" / "claude_sonnet_5_5_openrouter_final_v1.jsonl"
MODEL = "anthropic/claude-sonnet-5.5"
PROVIDER = "openrouter_anthropic"
PROVIDER_ROUTE = "anthropic"
MAX_TOKENS = 4096
TEMPERATURE = None
REASONING = "medium"


def digest(s: bytes) -> str:
    return hashlib.sha256(s).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8-sig") as fp:
        for idx, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"STOP: invalid JSONL at line {idx}: {exc}")
            if not isinstance(value, dict):
                raise SystemExit(f"STOP: JSONL line {idx} is not an object")
            rows.append(value)
    return rows


def validate_history(rows: list[dict], dataset: dict) -> set[tuple[str, str, int]]:
    families = {f["family_id"]: f for f in dataset["families"]}
    completed = set()
    for line, row in enumerate(rows, 1):
        if any((
            row.get("dataset_sha256") != FROZEN_SHA256,
            row.get("model_requested") != MODEL,
            row.get("provider") != PROVIDER,
            row.get("provider_route") != PROVIDER_ROUTE,
            row.get("max_tokens") != MAX_TOKENS,
            row.get("temperature") != TEMPERATURE,
            row.get("reasoning_effort") != REASONING,
        )):
            raise SystemExit(f"STOP: prior JSONL record {line} has different experiment settings")
        fid, cond, rep = row.get("family_id"), row.get("condition"), row.get("repeat")
        if fid not in families or cond not in ("A", "G", "C") or rep not in (1, 2, 3):
            raise SystemExit(f"STOP: invalid scenario identity in JSONL record {line}")
        expected_hash = digest(build_prompt(families[fid], cond).encode("utf-8"))
        if row.get("prompt_sha256") != expected_hash:
            raise SystemExit(f"STOP: prompt mismatch in JSONL record {line}")
        identity = (fid, cond, rep)
        if row.get("status") == "ok" and row.get("response_status") == "completed" \
                and row.get("parsed_answer") in ("YES", "NO", "INSUFFICIENT") \
                and bool(row.get("parsed_reason")):
            if identity in completed:
                raise SystemExit(f"STOP: duplicated success for {identity} at line {line}")
            completed.add(identity)
    return completed


def get_http_code(exc: BaseException) -> int | None:
    value = getattr(exc, "status_code", None)
    if value is None:
        value = getattr(exc, "code", None)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Verify frozen dataset and history, no API calls")
    mode.add_argument("--limit", type=int, metavar="N", help="Up to N NEW paid requests")
    mode.add_argument("--full", action="store_true", help="Resume all remaining requests")
    ap.add_argument("--delay", type=float, default=4.0, help="Seconds between requests (default 4)")
    ap.add_argument("--retries", type=int, default=2, help="Additional 5xx retries (default 2)")
    ap.add_argument("--retry-wait", type=float, default=8.0, help="Base delay for 5xx retries (default 8s)")
    ap.add_argument("--max-spend", type=float, default=3.50,
                    help="Maximum estimated NEW spend in USD for this invocation (default 3.50)")
    args = ap.parse_args()
    if args.limit is not None and not (1 <= args.limit <= 360):
        ap.error("--limit must be 1..360")
    if not 0 <= args.delay <= 600:
        ap.error("--delay must be 0..600")
    if not 0 <= args.retries <= 5:
        ap.error("--retries must be 0..5")
    if not 0 < args.max_spend <= 1000:
        ap.error("--max-spend must be >0 and <=1000 USD")
    if not 1 <= args.retry_wait <= 120:
        ap.error("--retry-wait must be 1..120 seconds")

    if not FROZEN.is_file():
        raise SystemExit(f"STOP: missing frozen dataset: {FROZEN}")
    data_bytes = FROZEN.read_bytes()
    fingerprint = digest(data_bytes)
    if fingerprint != FROZEN_SHA256:
        raise SystemExit(f"STOP: frozen dataset hash mismatch: {fingerprint}")
    dataset = json.loads(data_bytes.decode("utf-8-sig"))
    validate_dataset(dataset)
    previous = load_jsonl(OUTPUT)
    completed = validate_history(previous, dataset)
    planned = [(f, c, r) for f in dataset["families"]
               for r in (1, 2, 3) for c in ("A", "G", "C")]
    remaining = [(f, c, r) for f, c, r in planned
                 if (f["family_id"], c, r) not in completed]
    print(f"Frozen dataset verified: {dataset['dataset_id']} SHA256={fingerprint}")
    print(f"Model: {MODEL}; fixed route: {PROVIDER_ROUTE}; temperature=default; reasoning_effort={REASONING}; max_output_tokens={MAX_TOKENS}")
    print(f"Planned: {len(planned)} unique calls; already completed: {len(completed)}; remaining: {len(remaining)}")
    print(f"Separate output: {OUTPUT}")
    if args.dry_run:
        print("DRY RUN: No API calls made.")
        return
    if not remaining:
        print("Already complete: no paid calls made.")
        return

    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith(("your_", "paste_")):
        raise SystemExit("STOP: set your private OPENROUTER_API_KEY in .env; never paste it into chat")

    client = OpenAI(
        api_key=api_key, base_url="https://openrouter.ai/api/v1",
        timeout=70.0, max_retries=0,
    )
    cap = len(remaining) if args.full else min(args.limit, len(remaining))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    attempted = 0
    failures = 0
    new_spend_usd = 0.0
    print(f"Starting up to {cap} NEW, billable requests through OpenRouter/Anthropic.", flush=True)
    print(f"This invocation spending threshold: ${args.max_spend:.2f}; account balance is NOT checked live.", flush=True)
    try:
        for idx, (family, cond, rep) in enumerate(remaining[:cap], 1):
            if new_spend_usd >= args.max_spend:
                print(f"PAUSE: spending threshold reached (${new_spend_usd:.4f}). Check OpenRouter credits before resuming.")
                break
            if idx > 1 and args.delay:
                time.sleep(args.delay)
            prompt = build_prompt(family, cond)
            record = {
                "timestamp_utc": utc_now(), "dataset_id": dataset["dataset_id"],
                "dataset_sha256": fingerprint, "family_id": family["family_id"],
                "category": family["category"], "condition": cond, "repeat": rep,
                "model_requested": MODEL, "provider": PROVIDER,
                "provider_route": PROVIDER_ROUTE,
                "prompt": prompt, "prompt_sha256": digest(prompt.encode("utf-8")),
                "prompt_version": dataset.get("prompt_version"),
                "reasoning_effort": REASONING, "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS, "is_mock": False,
                "research_stage": "FROZEN_DATASET_COLLECTION",
                "status": "error", "raw_response": None,
                "parsed_answer": None, "parsed_reason": None,
                "parse_status": None, "returned_model": None,
                "api_response_id": None, "response_status": None,
                "finish_reason": None, "usage": {}, "cost": None,
                "api_attempts_this_invocation": 0,
                "error": None, "http_status": None,
            }
            start = time.monotonic()
            should_stop = False
            try:
                for attempt in range(args.retries + 1):
                    record["api_attempts_this_invocation"] += 1
                    try:
                        response = client.chat.completions.create(
                            model=MODEL,
                            messages=[{"role": "user", "content": prompt}],
                            max_tokens=MAX_TOKENS,
                            stream=False,
                            extra_body={"reasoning": {"effort": REASONING},
                                        "provider": {
                                "order": [PROVIDER_ROUTE],
                                "allow_fallbacks": False,
                            }},
                        )
                        break
                    except Exception as exc:
                        code = get_http_code(exc)
                        if code not in (500, 502, 503, 504) or attempt >= args.retries:
                            raise
                        pause = args.retry_wait * (2 ** attempt) + random.uniform(0, 2)
                        print(f"  HTTP {code}: retry {attempt+1}/{args.retries} after {pause:.1f}s", flush=True)
                        time.sleep(pause)

                choice = response.choices[0] if response.choices else None
                msg = choice.message if choice else None
                raw_text = (msg.content if msg and isinstance(msg.content, str) else "") or ""
                parsed = parse_answer(raw_text)
                finish = getattr(choice, "finish_reason", None)
                success = (finish == "stop" and parsed["answer"] in
                           ("YES", "NO", "INSUFFICIENT") and bool(parsed["reason"]))
                usage = response.usage.model_dump(mode="json", exclude_none=True) if response.usage else {}
                record.update(
                    status="ok" if success else "needs_review",
                    raw_response=raw_text,
                    parsed_answer=parsed["answer"], parsed_reason=parsed["reason"],
                    parse_status=parsed["parse_status"],
                    returned_model=getattr(response, "model", None),
                    api_response_id=getattr(response, "id", None),
                    response_status="completed" if finish == "stop" else "incomplete",
                    finish_reason=finish,
                    usage=usage,
                    cost=usage.get("cost"),
                    raw_api_response=response.model_dump(mode="json", exclude_none=True),
                )
                billed_cost = usage.get("cost")
                if isinstance(billed_cost, (int, float)) and billed_cost >= 0:
                    new_spend_usd += float(billed_cost)
                else:
                    prompt_toks = usage.get("prompt_tokens")
                    completion_toks = usage.get("completion_tokens")
                    if isinstance(prompt_toks, (int, float)) and isinstance(completion_toks, (int, float)):
                        new_spend_usd += 2.0 * prompt_toks / 1_000_000 + 10.0 * completion_toks / 1_000_000
                        record["cost_is_estimate"] = True
                    else:
                        print("  WARNING: no reliable cost or usage; stopping after this record.", flush=True)
                        should_stop = True
                if not success:
                    failures += 1
                    should_stop = True
            except Exception as exc:
                failures += 1
                should_stop = True
                code = get_http_code(exc)
                record["error"] = type(exc).__name__
                record["http_status"] = code
                print(f"  ERROR: {type(exc).__name__}; HTTP={code}", flush=True)
                if code in (401, 403):
                    print("  Check OpenRouter API key, permissions and credits.", flush=True)
                elif code == 402:
                    print("  Account credits or key spending limit insufficient.", flush=True)
                elif code == 429:
                    print("  Rate limit. Check OpenRouter limits and retry after a suitable break.", flush=True)
                elif code in (500, 502, 503, 504):
                    print("  Anthropic route unavailable; keep JSONL and stop.", flush=True)
                elif code is None:
                    print("  Network/timeout failure: stopped to avoid accidental duplicate paid calls.", flush=True)
            record["elapsed_seconds"] = round(time.monotonic() - start, 2)
            with OUTPUT.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
            attempted += 1
            print(f"[{idx}/{cap}] {family['family_id']}-{cond} run={rep}: "
                  f"{record['status']} parsed={record['parsed_answer']} "
                  f"tokens={record['usage'].get('total_tokens', '?')} "
                  f"elapsed={record['elapsed_seconds']}s "
                  f"new_spend=${new_spend_usd:.4f}", flush=True)
            if should_stop:
                print("STOP: issue logged safely. Do not modify existing data or settings silently.")
                break
    finally:
        client.close()
    print(f"Finished. New attempted={attempted}; needs-review/errors={failures}; "
          f"new_spend=${new_spend_usd:.4f}; output={OUTPUT}")
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
