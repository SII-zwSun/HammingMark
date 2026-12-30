# Copyright 2024 THU-BPM MarkLLM.
# SPDX-License-Identifier: Apache-2.0
"""Load prepared experiment prompts without downloading datasets."""

import csv
import json
from itertools import islice
from pathlib import Path


def iter_records(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        if path.suffix.lower() == ".csv":
            yield from csv.DictReader(stream)
        elif path.suffix.lower() == ".json":
            # Historical processed_c4.json files can actually be JSONL.
            try:
                records = json.load(stream)
            except json.JSONDecodeError:
                stream.seek(0)
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
                return
            if isinstance(records, dict):
                records = records.get("data", records.get("rows", [records]))
            if not isinstance(records, list):
                raise ValueError("JSON dataset must contain a list of records")
            yield from records
        else:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def get_field(record, field):
    """Support nested field paths such as data.question or outputs.0."""
    value = record
    try:
        for key in field.split("."):
            value = value[int(key)] if isinstance(value, list) else value[key]
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Missing field {field!r} in dataset record") from exc
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Dataset field {field!r} must be a nonempty string")
    return value.strip()


def load_prompts(path, dataset_type="jsonl", prompt_field=None, global_prompt=None,
                 start_index=0, max_samples=100):
    if start_index < 0 or max_samples <= 0:
        raise ValueError("start_index must be >= 0 and max_samples must be > 0")
    presets = {
        "c4": ("prompt", ""),
        "booksum": ("prompt", ""),
        "multinews": ("context", "Please summarize the following article: "),
        "eli5": ("input", "Please answer the question: "),
        "jsonl": ("prompt", ""),
        "json": ("prompt", ""),
        "csv": ("prompt", ""),
    }
    field, prefix = presets[dataset_type]
    field = prompt_field if prompt_field is not None else field
    prefix = global_prompt if global_prompt is not None else prefix
    rows = islice(iter_records(path), start_index, start_index + max_samples)
    prompts = [(i, prefix + get_field(row, field))
               for i, row in enumerate(rows, start=start_index)]
    if not prompts:
        raise ValueError("No samples in selected dataset range")
    return prompts
