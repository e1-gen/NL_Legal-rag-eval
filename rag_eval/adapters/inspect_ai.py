"""Inspect AI (MIT) dataset export: a trajectory per case, no metric copied.

Inspect AI reads a JSONL of `{id, input, target, metadata}` rows and runs its own task/scorers over them. This module
writes exactly that shape from the steps a runner already recorded, so a multi-turn/tool trajectory can be replayed in
Inspect without a second definition of Hit@1, Pass@k or the planner drift — those stay in this harness.

No dependency on `inspect_ai` is imported here: the file is a plain dataset, and a project that has Inspect installed
loads it with `inspect_ai.dataset.json_dataset(<path>)`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def inspect_sample(case_id, input, target=None, steps: Sequence[Mapping] = (),
                   metadata: Mapping | None = None) -> dict:
    """One Inspect dataset row: `input` is what the model sees, `target` the expected labels, `metadata.steps` the trace."""
    merged_metadata = dict(metadata or {})
    merged_metadata["steps"] = [dict(step) for step in steps]
    row = {"id": str(case_id), "input": input, "metadata": merged_metadata}
    if target is not None:
        row["target"] = target
    return row


def write_jsonl(samples: Iterable[Mapping], path) -> int:
    """Write the rows as JSONL and return how many were written; the parent directory is created when missing."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
            written += 1
    return written
