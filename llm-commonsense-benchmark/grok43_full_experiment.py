"""COMP702: xAI Grok 4.3 collection on the fixed, researcher-approved scenario file.

Put beside main.py in commonsense_lab_starter. Commands:
    python grok43_full_experiment.py --dry-run
    python grok43_full_experiment.py --limit 3
    python grok43_full_experiment.py --full

This file does NOT modify the frozen dataset or previously collected model results.
Only --limit and --full make billable API calls. Check xAI billing/credits yourself.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from commonsense_lab.experiment import build_prompt, parse_answer, validate_dataset

FROZEN_FILE = ROOT / "data" / "frozen" / "scenarios_final_v1.json"
EXPECTED_DATASET_SHA256 = "f5dd78696e34cb5538383b876c92476a73986ccd960e219380d6ad063dc2cc45"
OUTPUT_FILE = ROOT / "outputs" / "grok_4_3_final_v1.jsonl"
MODEL = "grok-4.3"
PROVIDER = "xai_direct"
API_BASE_URL = "https://api.x.ai/v1"
REASONING_EFFORT = "low"
MAX_OUTPUT_TOKENS = 4096
TEMPERATURE = None


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"STOP: damaged JSONL line {line_no}: {exc}")
            if not isinstance(record, dict):
                raise SystemExit(f"STOP: invalid JSONL object at line {line_no}.")
            rows.append(record)
    return rows


def error_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        code = getattr(exc, "code", None)
    try:
        return int(code)
    except (TypeError, ValueError):
        return None


def check_history(rows: list[dict], dataset: dict) -> set[tuple[str, str, int]]:
    families = {f["family_id"]: f for f in dataset["families"]}
    completed = set()
    for line_no, r in enumerate(rows, 1):
        if any((r.get("dataset_sha256") != EXPECTED_DATASET_SHA256,
                r.get("model_requested") != MODEL,
                r.get("provider") != PROVIDER,
                r.get("reasoning_effort") != REASONING_EFFORT,
                r.get("max_tokens") != MAX_OUTPUT_TOKENS,
                r.get("temperature") != TEMPERATURE)):
            raise SystemExit(f"STOP: record at line {line_no} has incompatible experimental settings.")
        fid, condition, repeat = r.get("family_id"), r.get("condition"), r.get("repeat")
        if fid not in families or condition not in ("A", "G", "C") or repeat not in (1, 2, 3):
            raise SystemExit(f"STOP: invalid experiment identifier at line {line_no}.")
        prompt_hash = sha256(build_prompt(families[fid], condition).encode("utf-8"))
        if r.get("prompt_sha256") != prompt_hash:
            raise SystemExit(f"STOP: prompt mismatch at line {line_no}.")
        identity = (fid, condition, repeat)
        if (r.get("status") == "ok" and r.get("response_status") == "completed"
                and r.get("parsed_answer") in ("YES", "NO", "INSUFFICIENT")
                and r.get("parsed_reason")):
            if identity in completed:
                raise SystemExit(f"STOP: duplicate completed response at line {line_no}: {identity}")
            completed.add(identity)
    return completed


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Validate dataset/history; no API requests")
    group.add_argument("--limit", type=int, metavar="N", help="Attempt up to N new responses (start with 3)")
    group.add_argument("--full", action="store_true", help="Explicitly attempt all remaining requests")
    p.add_argument("--delay", type=float, default=3.0, help="Seconds between requests (default: 3)")
    p.add_argument("--retries", type=int, default=2, help="Extra retries after HTTP 500/502/503/504 (default: 2)")
    p.add_argument("--retry-wait", type=float, default=10.0, help="First retry delay, then doubles (default: 10 s)")
    args = p.parse_args()
    if args.limit is not None and not (1 <= args.limit <= 360):
        p.error("--limit must be between 1 and 360")
    if not (0 <= args.delay <= 600):
        p.error("--delay must be between 0 and 600")
    if not (0 <= args.retries <= 5):
        p.error("--retries must be between 0 and 5")
    if not (1 <= args.retry_wait <= 300):
        p.error("--retry-wait must be between 1 and 300")

    if not FROZEN_FILE.is_file():
        raise SystemExit(f"STOP: missing frozen dataset: {FROZEN_FILE}")
    dataset_bytes = FROZEN_FILE.read_bytes()
    fingerprint = sha256(dataset_bytes)
    if fingerprint != EXPECTED_DATASET_SHA256:
        raise SystemExit(f"STOP: frozen dataset fingerprint mismatch: {fingerprint}")
    dataset = json.loads(dataset_bytes.decode("utf-8-sig"))
    validate_dataset(dataset)
    existing = read_jsonl(OUTPUT_FILE)
    completed = check_history(existing, dataset)
    work = [(f, c, repeat) for f in dataset["families"]
            for repeat in (1, 2, 3) for c in ("A", "G", "C")]
    remaining = [(f, c, repeat) for f, c, repeat in work
                 if (f["family_id"], c, repeat) not in completed]
    print(f"Frozen dataset verified: {dataset['dataset_id']} SHA256={fingerprint}")
    print(f"Model: {MODEL}; reasoning_effort={REASONING_EFFORT}; "
          f"max_output_tokens={MAX_OUTPUT_TOKENS}; temperature=default")
    print(f"Planned: {len(work)} unique calls; already completed: {len(completed)}; "
          f"remaining: {len(remaining)}")
    print(f"Output: {OUTPUT_FILE}")
    if args.dry_run:
        print("DRY RUN: No API calls made.")
        return
    if not remaining:
        print("All 360 successful responses are already recorded. No calls made.")
        return

    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    api_key = os.getenv("XAI_API_KEY", "").strip()
    if not api_key or api_key.lower().startswith(("your_", "paste_")):
        raise SystemExit("STOP: missing XAI_API_KEY in private .env file.")
    client = OpenAI(api_key=api_key, base_url=API_BASE_URL,
                    timeout=120.0, max_retries=0)
    cap = len(remaining) if args.full else min(args.limit, len(remaining))
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting up to {cap} NEW billable Grok requests; monitor your xAI credit balance.", flush=True)
    attempted = 0
    failures = 0
    try:
        for index, (family, condition, repeat) in enumerate(remaining[:cap], 1):
            if attempted > 0 and args.delay:
                time.sleep(args.delay)
            prompt = build_prompt(family, condition)
            record = {
                "timestamp_utc": utc_now(), "dataset_id": dataset["dataset_id"],
                "dataset_sha256": fingerprint, "family_id": family["family_id"],
                "category": family["category"], "condition": condition,
                "repeat": repeat, "model_requested": MODEL, "provider": PROVIDER,
                "prompt": prompt, "prompt_sha256": sha256(prompt.encode("utf-8")),
                "prompt_version": dataset.get("prompt_version"),
                "reasoning_effort": REASONING_EFFORT, "temperature": TEMPERATURE,
                "max_tokens": MAX_OUTPUT_TOKENS, "store": False, "is_mock": False,
                "research_stage": "FROZEN_DATASET_COLLECTION",
                "status": "error", "raw_response": None, "parsed_answer": None,
                "parsed_reason": None, "parse_status": None,
                "returned_model": None, "api_response_id": None,
                "response_status": None, "usage": {}, "cost": None,
                "error": None, "http_status": None, "api_attempts_this_invocation": 0,
            }
            stop = False
            try:
                for retry_idx in range(args.retries + 1):
                    record["api_attempts_this_invocation"] += 1
                    try:
                        response = client.responses.create(
                            model=MODEL, input=prompt,
                            reasoning={"effort": REASONING_EFFORT},
                            max_output_tokens=MAX_OUTPUT_TOKENS, store=False,
                        )
                        break
                    except Exception as exc:
                        code = error_code(exc)
                        if code not in (500, 502, 503, 504) or retry_idx >= args.retries:
                            raise
                        seconds = args.retry_wait * (2 ** retry_idx)
                        print(f"  HTTP {code}: retry {retry_idx + 1}/{args.retries} "
                              f"after {seconds:g} seconds.", flush=True)
                        time.sleep(seconds)
                raw_text = response.output_text or ""
                parsed = parse_answer(raw_text)
                resp_status = getattr(response, "status", None)
                success = (resp_status == "completed" and
                           parsed["answer"] in ("YES", "NO", "INSUFFICIENT") and
                           bool(parsed["reason"]))
                usage = response.usage.model_dump(mode="json", exclude_none=True) if response.usage else {}
                record.update(
                    status="ok" if success else "needs_review",
                    raw_response=raw_text,
                    parsed_answer=parsed["answer"], parsed_reason=parsed["reason"],
                    parse_status=parsed["parse_status"],
                    returned_model=getattr(response, "model", None),
                    api_response_id=getattr(response, "id", None),
                    response_status=resp_status,
                    incomplete_details=(response.incomplete_details.model_dump(mode="json")
                                        if getattr(response, "incomplete_details", None) else None),
                    usage=usage,
                    raw_api_response=response.model_dump(mode="json"),
                )
                if not success:
                    failures += 1
                    stop = True
            except Exception as exc:
                failures += 1
                stop = True
                code = error_code(exc)
                record["error"] = type(exc).__name__
                record["http_status"] = code
                print(f"  ERROR: {type(exc).__name__}; HTTP={code}", flush=True)
                if code == 429:
                    print("  xAI quota/rate limit or billing issue: check your developer console.", flush=True)
                elif code in (401, 403):
                    print("  Authentication or model-access permission issue.", flush=True)
                elif code == 404:
                    print("  Model ID or API endpoint not found.", flush=True)
            with OUTPUT_FILE.open("a", encoding="utf-8") as out:
                out.write(json.dumps(record, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
            attempted += 1
            print(f"[{index}/{cap}] {family['family_id']}-{condition} run={repeat}: "
                  f"{record['status']} parsed={record['parsed_answer']} "
                  f"tokens={record['usage'].get('total_tokens', '?')}", flush=True)
            if stop:
                print("STOP: Review the latest response/error; completed items will not be repeated.")
                break
    finally:
        client.close()
    print(f"Finished. New attempted={attempted}; needs-review/errors={failures}; "
          f"output={OUTPUT_FILE}")
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
