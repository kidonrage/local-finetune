#!/usr/bin/env python3
"""Run a deterministic local-Ollama baseline on held-out classification examples."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def parse_label(content: str, response_field: str) -> str | None:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        return None
    if isinstance(parsed, dict) and set(parsed) == {response_field} and isinstance(parsed[response_field], str):
        return parsed[response_field]
    return None


def ask_ollama(host: str, model: str, messages: list[dict]) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
    }
    request = Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
    except URLError as exc:
        raise RuntimeError(f"Could not reach Ollama at {host}: {exc}") from exc
    return result["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("outputs/eval.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/baseline.jsonl"))
    parser.add_argument("--metrics", type=Path, default=Path("outputs/baseline_metrics.json"))
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--field", default="category", help="JSON key expected in assistant answers")
    args = parser.parse_args()

    examples = read_jsonl(args.input)[: args.limit]
    if len(examples) != args.limit:
        raise ValueError(f"Requested {args.limit} examples but only found {len(examples)}")

    results: list[dict] = []
    for index, example in enumerate(examples, start=1):
        system, user, assistant = example["messages"]
        expected = parse_label(assistant["content"], args.field)
        if expected is None:
            raise ValueError(f"Invalid expected category in eval record {index}")
        answer = ask_ollama(args.host, args.model, [system, user])
        prediction = parse_label(answer, args.field)
        results.append(
            {
                "id": f"eval_{index:02d}",
                "model": args.model,
                "expected_label": expected,
                "model_answer": answer,
                "parsed_label": prediction,
                "format_valid": prediction is not None,
                "correct": prediction == expected,
            }
        )
        print(f"{index}/{len(examples)}: expected={expected}, predicted={prediction or 'invalid'}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")

    total = len(results)
    correct = sum(result["correct"] for result in results)
    valid_format = sum(result["format_valid"] for result in results)
    metrics = {
        "run_at": datetime.now(UTC).isoformat(),
        "model": args.model,
        "model_type": "base local Ollama model; no fine-tuning applied",
        "eval_examples": total,
        "accuracy": correct / total,
        "correct": correct,
        "format_compliance": valid_format / total,
        "valid_format": valid_format,
        "temperature": 0,
        "thinking_disabled": True,
    }
    args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False))


if __name__ == "__main__":
    main()
