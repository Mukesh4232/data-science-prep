"""COMP702: frozen-dataset Azure GPT-5 Mini collection.
Run from project root. Dry run without credentials: python azure_full_experiment.py --dry-run
Three request smoke test: python azure_full_experiment.py --limit 3
Full collection after review: python azure_full_experiment.py --full
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from commonsense_lab.experiment import build_prompt, parse_answer, validate_dataset

EXPECTED_SHA256 = "f5dd78696e34cb5538383b876c92476a73986ccd960e219380d6ad063dc2cc45"
DATA = ROOT / "data" / "frozen" / "scenarios_final_v1.json"
OUT = ROOT / "outputs" / "azure_gpt5mini_final_v1.jsonl"
MODEL = "gpt-5-mini"
MODEL_VERSION_DISPLAYED = "2025-08-07"
MAX_OUTPUT_TOKENS = 1500


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def load_records(path):
    if not path.exists():
        return []
    results = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            results.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid JSONL at line {line_no}: {exc}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Validate frozen dataset and planned workload without an API request")
    mode.add_argument("--limit", type=int, help="Make at most this many new real API requests (try 3 first)")
    mode.add_argument("--full", action="store_true", help="Permit full experiment: up to 360 unique requests")
    args = parser.parse_args()
    if args.limit is not None and not (1 <= args.limit <= 360):
        parser.error("--limit must be between 1 and 360")
    if not DATA.is_file():
        raise SystemExit(f"Frozen dataset not found: {DATA}")
    data_hash = sha256(DATA)
    if data_hash != EXPECTED_SHA256:
        raise SystemExit(f"STOP: frozen dataset checksum mismatch: {data_hash}; expected {EXPECTED_SHA256}")
    dataset = json.loads(DATA.read_text(encoding="utf-8-sig"))
    validate_dataset(dataset)
    existing = load_records(OUT)
    for i, r in enumerate(existing, 1):
        if (r.get("dataset_sha256") != EXPECTED_SHA256 or
            r.get("model_requested") != MODEL or
            r.get("max_tokens") != MAX_OUTPUT_TOKENS):
            raise SystemExit(f"STOP: incompatible record in output file at line {i}. Archive it separately; do not delete raw data.")
    completed = {(r["family_id"], r["condition"], r["repeat"])
                 for r in existing if r.get("status") == "ok" and r.get("response_status") == "completed" and r.get("parsed_answer")}
    all_items = [(f, condition, repeat) for f in dataset["families"]
                 for repeat in (1, 2, 3) for condition in ("A", "G", "C")]
    remaining = [(f, c, r) for f, c, r in all_items if (f["family_id"], c, r) not in completed]
    print(f"Frozen dataset verified: {dataset['dataset_id']} SHA256={data_hash}")
    print(f"Planned: {len(all_items)} unique calls; already completed: {len(completed)}; remaining: {len(remaining)}")
    print(f"Output: {OUT}")
    if args.dry_run:
        print("DRY RUN: No API calls made.")
        return
    from dotenv import load_dotenv
    from openai import OpenAI
    load_dotenv(ROOT / ".env")
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip().rstrip("/")
    key = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    if not endpoint.endswith("/openai/v1") or not key or "PASTE_" in key or "YOUR_" in key:
        raise SystemExit("Configure AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY in private .env")
    client = OpenAI(base_url=endpoint, api_key=key, timeout=120.0, max_retries=2)
    cap = len(remaining) if args.full else min(args.limit, len(remaining))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Starting up to {cap} real API requests (billable).", flush=True)
    failures = 0
    for index, (family, condition, repeat) in enumerate(remaining[:cap], 1):
        prompt = build_prompt(family, condition)
        record = {
            "timestamp_utc": utc_now(), "dataset_id": dataset["dataset_id"],
            "dataset_sha256": data_hash, "family_id": family["family_id"],
            "category": family["category"], "condition": condition,
            "repeat": repeat, "model_requested": MODEL, "provider": "azure",
            "model_version_expected": MODEL_VERSION_DISPLAYED,
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_version": dataset.get("prompt_version"), "temperature": None,
            "max_tokens": MAX_OUTPUT_TOKENS, "is_mock": False, "status": "error",
            "raw_response": None, "parsed_answer": None, "parsed_reason": None,
            "parse_status": None, "returned_model": None, "api_response_id": None,
            "response_status": None, "usage": {}, "cost": None, "error": None,
            "research_stage": "FROZEN_DATASET_COLLECTION"
        }
        try:
            response = client.responses.create(model=MODEL, input=prompt, max_output_tokens=MAX_OUTPUT_TOKENS)
            content = response.output_text or ""
            parsed = parse_answer(content)
            status = "ok" if response.status == "completed" and parsed["answer"] and parsed["reason"] else "needs_review"
            record.update(status=status, raw_response=content, parsed_answer=parsed["answer"],
                          parsed_reason=parsed["reason"], parse_status=parsed["parse_status"],
                          returned_model=response.model, api_response_id=response.id,
                          response_status=response.status,
                          incomplete_details=response.incomplete_details.model_dump() if response.incomplete_details else None,
                          usage=response.usage.model_dump() if response.usage else {},
                          raw_api_response=response.model_dump(mode="json"))
            if status != "ok":
                failures += 1
        except Exception as exc:
            failures += 1
            record["error"] = f"{type(exc).__name__} (see local terminal for details)"
            print(f"  ERROR {type(exc).__name__}: {str(exc)[:200].replace(key, '[REDACTED]')}", flush=True)
        with OUT.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[{index}/{cap}] {family['family_id']}-{condition} run={repeat}: "
              f"{record['status']} parsed={record['parsed_answer']} tokens={record['usage'].get('total_tokens', '?')}", flush=True)
    print(f"Finished. New attempted={cap}; needs-review/errors={failures}; output={OUT}")
    if failures:
        print("Check errors/incomplete responses before proceeding; only completed parsed records will be skipped on rerun.")

if __name__ == "__main__":
    main()
