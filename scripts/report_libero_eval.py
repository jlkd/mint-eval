#!/usr/bin/env python
"""Validate a MINT LIBERO evaluation and render a paper-comparison report."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SUITE_LABELS = {
    "libero_spatial": "LIBERO Spatial",
    "libero_object": "LIBERO Object",
    "libero_goal": "LIBERO Goal",
    "libero_10": "LIBERO-10 (Long)",
}
PAPER_RATES = {
    "libero_spatial": 97.4,
    "libero_object": 99.6,
    "libero_goal": 98.2,
    "libero_10": 97.8,
}
PAPER_OVERALL = 98.3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Write a clearly marked progress report instead of requiring all 2,000 records.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total == 0:
        return (math.nan, math.nan)
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return (100 * (centre - margin), 100 * (centre + margin))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise TypeError(f"Record {line_number} is not an object")
            records.append(record)
    return records


def validate(
    records: list[dict[str, Any]], start_seed: int
) -> tuple[list[tuple[str, int, int]], list[str]]:
    expected = {
        (suite, task_id, init_state)
        for suite in SUITES
        for task_id in range(10)
        for init_state in range(50)
    }
    keys: list[tuple[str, int, int]] = []
    errors: list[str] = []
    required = {
        "suite",
        "task_id",
        "task_name",
        "instruction",
        "init_state_index",
        "seed",
        "success",
        "sum_reward",
        "max_reward",
        "eval_seconds",
    }
    for index, record in enumerate(records, start=1):
        missing_fields = required - record.keys()
        if missing_fields:
            errors.append(f"record {index}: missing fields {sorted(missing_fields)}")
            continue
        key = (str(record["suite"]), int(record["task_id"]), int(record["init_state_index"]))
        keys.append(key)
        if key not in expected:
            errors.append(f"record {index}: out-of-protocol key {key}")
        expected_seed = start_seed + key[2]
        if int(record["seed"]) != expected_seed:
            errors.append(
                f"record {index}: seed {record['seed']} != {expected_seed} for init state {key[2]}"
            )
        if not isinstance(record["success"], bool):
            errors.append(f"record {index}: success is not boolean")
        if float(record["eval_seconds"]) <= 0:
            errors.append(f"record {index}: non-positive eval_seconds")

    duplicates = sorted(key for key, count in Counter(keys).items() if count > 1)
    if duplicates:
        errors.append(f"duplicate protocol keys: {duplicates[:10]}")
    missing = sorted(expected - set(keys))
    return missing, errors


def format_rate(successes: int, total: int) -> str:
    return f"{100 * successes / total:.1f}%" if total else "—"


def render_report(
    records: list[dict[str, Any]],
    metadata: dict[str, Any],
    episodes_path: Path,
    missing: list[tuple[str, int, int]],
    errors: list[str],
) -> str:
    complete = not missing and not errors and len(records) == 2000
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        by_suite[record["suite"]].append(record)
        by_task[(record["suite"], int(record["task_id"]))].append(record)

    total_successes = sum(bool(record["success"]) for record in records)
    total = len(records)
    overall_interval = wilson(total_successes, total)
    status = "COMPLETE" if complete else "INCOMPLETE — PROGRESS ONLY"
    lines = [
        "# MINT-4B LIBERO evaluation",
        "",
        f"Status: **{status}**",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Protocol integrity",
        "",
        f"- Durable records: {total}/2,000",
        f"- Unique expected protocol keys: {len(set((r.get('suite'), r.get('task_id'), r.get('init_state_index')) for r in records))}/2,000",
        f"- Missing protocol keys: {len(missing)}",
        f"- Validation errors: {len(errors)}",
        f"- Episode JSONL SHA-256: `{sha256(episodes_path)}`",
        f"- Start seed: {metadata.get('start_seed')} (seed = start seed + fixed init-state index)",
        f"- Action execution horizon: {metadata.get('n_action_steps')}",
        f"- Observation size: {metadata.get('observation_size')}×{metadata.get('observation_size')}",
        f"- Python / PyTorch: {metadata.get('python')} / {metadata.get('torch')}",
        f"- GPU: {metadata.get('cuda_device')}",
        f"- MINT source revision: `{metadata.get('git_revision')}`",
        "- Policy revision: `9e5c72e4044d94c3f77046427db84b84f3f68fb1`",
        "- Policy SHA-256: `e0248497a1a9b750249ac65945baa53ab2ad57a8e9941229a7bf3ed0e6d218c9`",
        "- Tokenizer revision: `cf061fe46497f95e768f845f007646a85c883df3`",
        "- Tokenizer SHA-256: `f0c4bebe96be6d3db9f45321d16623b56dea78c5772b8205ac7b45cb8c123ccc`",
        "",
    ]
    if errors:
        lines.extend(["Validation errors:", ""] + [f"- {error}" for error in errors] + [""])

    lines.extend(
        [
            "## Success-rate comparison",
            "",
            "| Suite | Ours | Trials | Ours rate | 95% Wilson CI | Paper MINT-4B | Difference |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for suite in SUITES:
        suite_records = by_suite[suite]
        successes = sum(bool(record["success"]) for record in suite_records)
        count = len(suite_records)
        low, high = wilson(successes, count)
        rate = 100 * successes / count if count else math.nan
        delta = rate - PAPER_RATES[suite] if count else math.nan
        interval = f"[{low:.1f}, {high:.1f}]%" if count else "—"
        lines.append(
            f"| {SUITE_LABELS[suite]} | {successes} | {count} | {format_rate(successes, count)} "
            f"| {interval} | {PAPER_RATES[suite]:.1f}% | {delta:+.1f} pp |"
            if count
            else f"| {SUITE_LABELS[suite]} | 0 | 0 | — | — | {PAPER_RATES[suite]:.1f}% | — |"
        )
    overall_rate = 100 * total_successes / total if total else math.nan
    lines.extend(
        [
            f"| **Overall** | **{total_successes}** | **{total}** | **{format_rate(total_successes, total)}** "
            f"| **[{overall_interval[0]:.1f}, {overall_interval[1]:.1f}]%** | **{PAPER_OVERALL:.1f}%** "
            f"| **{overall_rate - PAPER_OVERALL:+.1f} pp** |",
            "",
            "Paper rates are the MINT-4B LIBERO results reported in the supplied paper. "
            "Each paper suite rate represents 500 trials; the overall value is the reported average.",
            "",
            "Table VII separately reports a 0.96 average at 8k training iterations and 0.97 at 10k. "
            "Appendix B states that the main LIBERO policies were trained for 30k iterations. The public "
            "checkpoint metadata does not contain a training-step identifier, so this report evaluates the "
            "released artifact without assigning it an unverified iteration.",
            "",
            "## Per-task results",
            "",
            "| Suite | Task | Successes | Trials | Rate | Mean seconds |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for suite in SUITES:
        for task_id in range(10):
            task_records = by_task[(suite, task_id)]
            successes = sum(bool(record["success"]) for record in task_records)
            count = len(task_records)
            mean_seconds = statistics.mean(record["eval_seconds"] for record in task_records) if count else math.nan
            lines.append(
                f"| {SUITE_LABELS[suite]} | {task_id} | {successes} | {count} "
                f"| {format_rate(successes, count)} | {mean_seconds:.2f} |"
                if count
                else f"| {SUITE_LABELS[suite]} | {task_id} | 0 | 0 | — | — |"
            )

    failures = [record for record in records if not record["success"]]
    total_hours = sum(float(record["eval_seconds"]) for record in records) / 3600
    lines.extend(
        [
            "",
            "## Runtime and failures",
            "",
            f"- Sum of measured rollout times: {total_hours:.2f} hours",
            f"- Failed rollouts: {len(failures)}",
            "",
        ]
    )
    if failures:
        lines.extend(
            [
                "| Suite | Task | Init state | Seed | Instruction |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for record in failures:
            instruction = str(record["instruction"]).replace("|", "\\|")
            lines.append(
                f"| {SUITE_LABELS[record['suite']]} | {record['task_id']} "
                f"| {record['init_state_index']} | {record['seed']} | {instruction} |"
            )
        lines.append("")

    if not complete:
        lines.extend(
            [
                "## Completion warning",
                "",
                "This file is a progress report. Rates and confidence intervals must not be cited as the final "
                "2,000-rollout result until protocol integrity reports zero missing keys and zero errors.",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    input_dir = args.input_dir.expanduser().resolve()
    episodes_path = input_dir / "episodes.jsonl"
    metadata_path = input_dir / "run_metadata.json"
    records = load_jsonl(episodes_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    missing, errors = validate(records, int(metadata["start_seed"]))
    complete = not missing and not errors and len(records) == 2000
    if not complete and not args.allow_incomplete:
        raise RuntimeError(
            f"Evaluation incomplete or invalid: records={len(records)}, missing={len(missing)}, errors={len(errors)}"
        )
    report = render_report(records, metadata, episodes_path, missing, errors)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report + "\n", encoding="utf-8")
    print(f"Wrote {output}; complete={complete}; records={len(records)}; missing={len(missing)}; errors={len(errors)}")


if __name__ == "__main__":
    main()
