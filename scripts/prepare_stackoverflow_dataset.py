#!/usr/bin/env python3
"""Clean Stack Overflow source records and build chat-format train/eval JSONL files."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


ALLOWED_CATEGORIES = ("python", "javascript", "java", "csharp", "sql")
SYSTEM_PROMPT = (
    "Classify the primary programming technology in the developer question. "
    "Return only a JSON object in the form {\"category\": \"<label>\"}. "
    "Allowed labels: python, javascript, java, csharp, sql."
)
EVAL_COUNTS = {"python": 3, "javascript": 3, "java": 2, "csharp": 2, "sql": 2}


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def read_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
    return records


def prepare_record(record: dict) -> dict | None:
    label = record.get("label")
    title = normalize(record.get("title", ""))
    body = normalize(record.get("body_text", ""))
    text = normalize(f"{title}\n\n{body}")
    if label not in ALLOWED_CATEGORIES or not title or not body or not (40 <= len(text) <= 3_000):
        return None
    return {
        "question_id": record["question_id"],
        "source_url": record["source_url"],
        "content_license": record.get("content_license", "unknown"),
        "label": label,
        "user_content": f"Title: {title}\n\nQuestion: {body}",
    }


def to_training_example(record: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": record["user_content"]},
            {"role": "assistant", "content": json.dumps({"category": record["label"]})},
        ]
    }


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("outputs/stackoverflow_questions_60.jsonl"))
    parser.add_argument("--train", type=Path, default=Path("outputs/train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("outputs/eval.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("outputs/source_manifest.jsonl"))
    parser.add_argument("--report", type=Path, default=Path("outputs/cleaning_report.json"))
    parser.add_argument("--seed", type=int, default=20260731)
    args = parser.parse_args()

    raw_records = read_jsonl(args.source)
    cleaned: list[dict] = []
    seen_texts: set[str] = set()
    removed = Counter()
    for raw_record in raw_records:
        record = prepare_record(raw_record)
        if record is None:
            removed["empty_or_out_of_range_or_invalid_label"] += 1
            continue
        fingerprint = normalize(record["user_content"]).casefold()
        if fingerprint in seen_texts:
            removed["duplicate"] += 1
            continue
        seen_texts.add(fingerprint)
        cleaned.append(record)

    by_label: dict[str, list[dict]] = defaultdict(list)
    for record in cleaned:
        by_label[record["label"]].append(record)

    rng = random.Random(args.seed)
    train_records: list[dict] = []
    eval_records: list[dict] = []
    for label in ALLOWED_CATEGORIES:
        records = by_label[label]
        required_eval = EVAL_COUNTS[label]
        if len(records) < required_eval + 1:
            raise ValueError(f"Not enough cleaned records for {label}: {len(records)}")
        rng.shuffle(records)
        eval_records.extend(records[:required_eval])
        train_records.extend(records[required_eval:])

    if len(train_records) != 48 or len(eval_records) != 12:
        raise ValueError(f"Expected 48/12 split, got {len(train_records)}/{len(eval_records)}")

    rng.shuffle(train_records)
    rng.shuffle(eval_records)
    write_jsonl(args.train, [to_training_example(record) for record in train_records])
    write_jsonl(args.eval, [to_training_example(record) for record in eval_records])

    manifest = [
        {"split": "train", **record} for record in train_records
    ] + [
        {"split": "eval", **record} for record in eval_records
    ]
    write_jsonl(args.manifest, manifest)

    report = {
        "source_records": len(raw_records),
        "cleaned_records": len(cleaned),
        "removed": dict(removed),
        "split": {"train": len(train_records), "eval": len(eval_records)},
        "train_distribution": dict(Counter(record["label"] for record in train_records)),
        "eval_distribution": dict(Counter(record["label"] for record in eval_records)),
        "random_seed": args.seed,
        "rules": {
            "text_length": "40 to 3000 characters inclusive",
            "duplicates": "case-insensitive exact duplicate after whitespace normalization",
            "content": "question title and body must both be non-empty",
        },
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(train_records)} train and {len(eval_records)} eval examples.")


if __name__ == "__main__":
    main()
