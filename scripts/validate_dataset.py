#!/usr/bin/env python3
"""Validate chat-format classification JSONL files for the course assignment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ALLOWED_CATEGORIES = {"python", "javascript", "java", "csharp", "sql"}
EXPECTED_ROLES = ["system", "user", "assistant"]


def validate_file(path: Path, response_field: str, allowed_labels: set[str]) -> list[str]:
    errors: list[str] = []
    seen_users: set[str] = set()
    count = 0
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                errors.append(f"{path}:{line_number}: empty line")
                continue
            try:
                example = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"{path}:{line_number}: invalid JSON ({exc.msg})")
                continue
            count += 1
            messages = example.get("messages")
            if not isinstance(messages, list) or len(messages) != 3:
                errors.append(f"{path}:{line_number}: messages must contain exactly three entries")
                continue
            roles = [message.get("role") if isinstance(message, dict) else None for message in messages]
            if roles != EXPECTED_ROLES:
                errors.append(f"{path}:{line_number}: roles must be system, user, assistant in order")
                continue
            if any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages):
                errors.append(f"{path}:{line_number}: all message content values must be non-empty strings")
                continue
            user_content = messages[1]["content"].strip().casefold()
            if user_content in seen_users:
                errors.append(f"{path}:{line_number}: duplicate user content")
            seen_users.add(user_content)
            try:
                response = json.loads(messages[2]["content"])
            except json.JSONDecodeError:
                errors.append(f"{path}:{line_number}: assistant content must be valid JSON")
                continue
            if set(response) != {response_field} or response[response_field] not in allowed_labels:
                errors.append(f"{path}:{line_number}: assistant label is invalid")
    if count == 0:
        errors.append(f"{path}: no examples found")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+", help="JSONL files to validate")
    parser.add_argument("--field", default="category", help="Required key in the assistant JSON response")
    parser.add_argument(
        "--labels",
        default=",".join(sorted(ALLOWED_CATEGORIES)),
        help="Comma-separated allowed assistant labels",
    )
    args = parser.parse_args()
    allowed_labels = {label.strip() for label in args.labels.split(",") if label.strip()}
    errors = [error for path in args.files for error in validate_file(path, args.field, allowed_labels)]
    if errors:
        print("Dataset validation failed:", *errors, sep="\n", file=sys.stderr)
        raise SystemExit(1)
    print("Dataset validation passed:", ", ".join(str(path) for path in args.files))


if __name__ == "__main__":
    main()
