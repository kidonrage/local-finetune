#!/usr/bin/env python3
"""Download a small, balanced Stack Overflow question dataset via its public API."""

from __future__ import annotations

import argparse
import html
import json
import time
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://api.stackexchange.com/2.3/questions"
TARGET_TAGS = {
    "python": "python",
    "javascript": "javascript",
    "java": "java",
    "csharp": "c#",
    "sql": "sql",
}


class TextExtractor(HTMLParser):
    """Turn the question HTML returned by Stack Exchange into readable plain text."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def text(self) -> str:
        return " ".join(" ".join(self.parts).split())


def html_to_text(value: str) -> str:
    parser = TextExtractor()
    parser.feed(value)
    return html.unescape(parser.text())


def get_questions(tag: str, input_dir: Path | None = None) -> list[dict]:
    if input_dir is not None:
        with (input_dir / f"{tag}.json").open(encoding="utf-8") as file:
            return json.load(file)["items"]
    params = {
        "site": "stackoverflow",
        "tagged": tag,
        "pagesize": 100,
        "page": 1,
        "order": "desc",
        "sort": "votes",
        "filter": "withbody",
    }
    request = Request(
        f"{API_URL}?{urlencode(params)}",
        headers={"User-Agent": "dataset-course-project/1.0"},
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "error_message" in payload:
        raise RuntimeError(payload["error_message"])
    return payload["items"]


def is_usable(item: dict, target_tag: str) -> bool:
    text = html_to_text(item["title"]) + " " + html_to_text(item["body"])
    target_set = set(TARGET_TAGS.values())
    competing_targets = target_set.intersection(item["tags"]) - {target_tag}
    return (
        item.get("is_answered", False)
        and not item.get("closed_date")
        and not competing_targets
        and 40 <= len(text) <= 3_000
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-class", type=int, default=12)
    parser.add_argument(
        "--input-dir",
        type=Path,
        help="Use previously downloaded Stack Exchange API responses instead of making network requests.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/stackoverflow_questions_60.jsonl"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/stackoverflow_dataset_metadata.json"),
    )
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected: list[dict] = []
    seen_ids: set[int] = set()

    for label, source_tag in TARGET_TAGS.items():
        candidates = get_questions(source_tag, args.input_dir)
        matches = [item for item in candidates if is_usable(item, source_tag)]
        if len(matches) < args.per_class:
            raise RuntimeError(f"Not enough usable questions for {source_tag}: {len(matches)}")

        for item in matches[: args.per_class]:
            question_id = item["question_id"]
            if question_id in seen_ids:
                continue
            seen_ids.add(question_id)
            selected.append(
                {
                    "question_id": question_id,
                    "source_url": item["link"],
                    "source_tag": source_tag,
                    "label": label,
                    "title": html_to_text(item["title"]),
                    "body_text": html_to_text(item["body"]),
                    "tags": item["tags"],
                    "score": item["score"],
                    "creation_date": item["creation_date"],
                    "content_license": item.get("content_license", "unknown"),
                }
            )
        time.sleep(0.2)

    expected_count = args.per_class * len(TARGET_TAGS)
    if len(selected) != expected_count:
        raise RuntimeError(f"Expected {expected_count} records, got {len(selected)}")

    with args.output.open("w", encoding="utf-8") as file:
        for record in selected:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "dataset": "Stack Overflow technology-question classifier source collection",
        "retrieved_at": datetime.now(UTC).isoformat(),
        "api_endpoint": API_URL,
        "site": "stackoverflow",
        "selection": {
            "classes": TARGET_TAGS,
            "per_class": args.per_class,
            "filters": [
                "answered and open questions only",
                "no competing target-language tag",
                "combined title/body text length from 40 to 3000 characters",
                "sorted by score descending",
            ],
        },
        "record_count": len(selected),
        "attribution": "Each JSONL row retains question_id, source_url, and content_license.",
    }
    args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(selected)} questions to {args.output}")


if __name__ == "__main__":
    main()
