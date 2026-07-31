#!/usr/bin/env python3
"""Prepare and optionally start a local MLX-LM LoRA run for this course project.

The script is safe by default: without --run it only validates input and prints
the exact MLX-LM command. Passing --run starts training and may download the
specified model if it is not already cached locally.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path


DEFAULT_MODEL = "mlx-community/Qwen2.5-Coder-7B-Instruct-4bit"
EXPECTED_ROLES = ["system", "user", "assistant"]


def validate_training_file(path: Path) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"Training file not found: {path}")
    examples = 0
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                raise ValueError(f"{path}:{line_number}: empty line")
            example = json.loads(line)
            messages = example.get("messages")
            if not isinstance(messages, list) or [message.get("role") for message in messages] != EXPECTED_ROLES:
                raise ValueError(f"{path}:{line_number}: expected system, user, assistant messages")
            if any(not isinstance(message.get("content"), str) or not message["content"].strip() for message in messages):
                raise ValueError(f"{path}:{line_number}: empty message content")
            examples += 1
    if examples == 0:
        raise ValueError(f"{path}: no training examples")
    return examples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", type=Path, default=Path("outputs/train.jsonl"))
    parser.add_argument("--data-dir", type=Path, default=Path("work/mlx_data"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter-path", type=Path, default=Path("work/adapters/stackoverflow-qwen2.5-coder"))
    parser.add_argument("--iters", type=int, default=200, help="Conservative one-run budget for the 48-example dataset")
    parser.add_argument("--run", action="store_true", help="Actually start MLX-LM training")
    args = parser.parse_args()

    count = validate_training_file(args.train_file)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    prepared_train = args.data_dir / "train.jsonl"
    shutil.copy2(args.train_file, prepared_train)

    command = [
        "mlx_lm.lora",
        "--model",
        args.model,
        "--train",
        "--data",
        str(args.data_dir),
        "--iters",
        str(args.iters),
        "--adapter-path",
        str(args.adapter_path),
    ]
    print(f"Validated and staged {count} examples at {prepared_train}.")
    print("MLX-LM command:")
    print(" ".join(command))

    if not args.run:
        print("Dry run complete. Add --run to begin training.")
        return

    if importlib.util.find_spec("mlx_lm") is None or shutil.which("mlx_lm.lora") is None:
        raise RuntimeError(
            'MLX-LM training dependencies are missing. Install them with: pip install "mlx-lm[train]"'
        )
    args.adapter_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
