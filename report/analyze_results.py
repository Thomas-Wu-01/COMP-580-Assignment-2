"""Regenerate the submitted tables and figures without network access.

The preserved JSONL rows are sanitized experiment checkpoints.  This script
does not load credentials, invoke Spartacus, call a model, or read hidden data.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import re
import sys


REPORT = Path(__file__).resolve().parent
REPOSITORY = REPORT.parent
DATA = REPORT / "data"
FIGURES = REPORT / "figures"
sys.path.insert(0, str(REPOSITORY))

from assignment2.policy import TaskReusePolicy  # noqa: E402


CONFIGS = ("baseline", "task", "content", "combined")
DATASETS = ("tickets", "configs", "docs", "bugs", "citations", "hosts", "code", "logs")
PLANNED = {name: (5 if name in {"tickets", "configs", "docs"} else 2) for name in DATASETS}
METRICS = (
    "model_requests", "http_attempts", "tool_calls", "input_tokens", "output_tokens",
    "elapsed_seconds", "rate_limit_wait_seconds", "active_execution_seconds",
)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 with LF endings so outputs are byte-identical on every OS."""

    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def dump(path: Path, value: object) -> None:
    write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(rows: list[dict]) -> dict:
    value = {metric: sum(float(row.get(metric, 0) or 0) for row in rows) for metric in METRICS}
    passes = sum(row.get("verification") == "PASS" for row in rows)
    reuses = [row for row in rows if row.get("answer_source") == "task_reuse"]
    content = [row.get("content") or {} for row in rows]
    value.update({
        "completed": len(rows),
        "passes": passes,
        "accuracy": passes / len(rows) if rows else None,
        "task_reuses": len(reuses),
        "task_reuse_passes": sum(row.get("verification") == "PASS" for row in reuses),
        "content_compressions": sum(int(item.get("successful_compressions", 0)) for item in content),
        "content_eligible_calls": sum(int(item.get("eligible_calls", 0)) for item in content),
        "content_processing_seconds": sum(float(item.get("total_processing_seconds", 0)) for item in content),
        "task_lookup_seconds": sum(float(row.get("task_lookup_seconds", 0) or 0) for row in rows),
        "estimated_tool_output_tokens_saved": sum(
            int(item.get("estimated_tool_output_tokens_saved", 0)) for item in content
        ),
    })
    return value


def series_table(completed: list[dict], incomplete: list[dict]) -> list[dict]:
    rows = []
    for dataset in DATASETS:
        for config in CONFIGS:
            selected = [r for r in completed if r["dataset"] == dataset and r["configuration"] == config]
            failed = [r for r in incomplete if r["dataset"] == dataset and r["configuration"] == config]
            rows.append({
                "dataset": dataset,
                "configuration": config,
                "planned": PLANNED[dataset],
                **aggregate(selected),
                "infrastructure_incomplete_rows": len(failed),
            })
    return rows


def four_way(completed: list[dict]) -> tuple[list[dict], list[dict]]:
    keyed = {(r["dataset"], r["configuration"], r["task_id"]): r for r in completed}
    keys = []
    matched = []
    for dataset in DATASETS:
        for task_id in sorted({r["task_id"] for r in completed if r["dataset"] == dataset}):
            if all((dataset, config, task_id) in keyed for config in CONFIGS):
                keys.append({"dataset": dataset, "task_id": task_id})
                matched.extend(keyed[(dataset, config, task_id)] for config in CONFIGS)
    baseline = aggregate([r for r in matched if r["configuration"] == "baseline"])
    summaries = []
    for config in CONFIGS:
        current = aggregate([r for r in matched if r["configuration"] == config])
        row = {"configuration": config, **current}
        row["accuracy_change_points"] = 100 * ((current["accuracy"] or 0) - (baseline["accuracy"] or 0))
        for metric in ("input_tokens", "output_tokens", "model_requests", "tool_calls", "active_execution_seconds", "elapsed_seconds"):
            base = float(baseline[metric])
            row[metric + "_improvement_percent"] = 100 * (base - float(current[metric])) / base if base else None
        summaries.append(row)
    return keys, summaries


def pairwise(completed: list[dict]) -> tuple[list[dict], list[dict]]:
    keyed = {(r["dataset"], r["configuration"], r["task_id"]): r for r in completed}
    all_keys = []
    summaries = []
    for config in CONFIGS[1:]:
        keys = sorted(
            (dataset, task_id)
            for dataset, candidate, task_id in keyed
            if candidate == config and (dataset, "baseline", task_id) in keyed
        )
        base = aggregate([keyed[(dataset, "baseline", task_id)] for dataset, task_id in keys])
        current = aggregate([keyed[(dataset, config, task_id)] for dataset, task_id in keys])
        row = {
            "configuration": config,
            "matched_tasks": len(keys),
            "matched_datasets": ",".join(sorted({dataset for dataset, _ in keys})),
            "baseline_passes": base["passes"],
            "baseline_accuracy": base["accuracy"],
            "configuration_passes": current["passes"],
            "configuration_accuracy": current["accuracy"],
            "accuracy_change_points": 100 * ((current["accuracy"] or 0) - (base["accuracy"] or 0)),
            "task_reuses": current["task_reuses"],
            "task_reuse_passes": current["task_reuse_passes"],
            "content_compressions": current["content_compressions"],
        }
        for metric in METRICS:
            before, after = float(base[metric]), float(current[metric])
            row["baseline_" + metric] = before
            row["configuration_" + metric] = after
            row[metric + "_improvement_percent"] = 100 * (before - after) / before if before else None
        summaries.append(row)
        all_keys.extend(
            {"configuration": config, "dataset": dataset, "task_id": task_id}
            for dataset, task_id in keys
        )
    return all_keys, summaries


def threshold_sensitivity() -> list[dict]:
    thresholds = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 1.00)
    answer_fields = {
        "tickets": {"hid", "resolution_id", "opened"},
        "bugs": {"hid", "component", "root_cause"},
        "docs": {"hid", "category"},
        "citations": {"hid", "verdict"},
    }
    rows = []
    datasets = REPOSITORY / "assignment2" / "datasets"
    for directory in sorted(path for path in datasets.iterdir() if (path / "env" / "history.jsonl").exists()):
        records = load_jsonl(directory / "env" / "history.jsonl")[:10]
        duplicates, negatives = [], []
        for historical in records:
            duplicate = {key: deepcopy(value) for key, value in historical.items() if key not in answer_fields.get(directory.name, {"hid", "answer"})}
            negative = deepcopy(duplicate)
            if directory.name == "tickets":
                negative["platform"] = str(negative.get("platform", "")) + "-changed"
            elif directory.name == "bugs":
                negative["version"] = "99.0.0"
            elif directory.name == "docs":
                negative["title"] = re.sub(r"(\d+)", lambda m: str(int(m.group(1)) + 1), str(negative.get("title", "")), count=1)
            elif directory.name == "citations":
                citation = negative.get("citation") or negative
                citation["year"] = int(citation.get("year", 0)) + 1
            elif negative.get("target") is not None:
                negative["target"] = str(negative["target"]) + "-changed"
            else:
                negative["scenario"] = str(negative.get("scenario", "")) + "-changed"
            duplicates.append(duplicate)
            negatives.append(negative)
        for threshold in thresholds:
            policy = TaskReusePolicy(directory.name, records, dataset_dir=directory / "env", threshold=threshold)
            good = [policy.decide(item) for item in duplicates]
            hard = [policy.decide(item) for item in negatives]
            rows.append({
                "dataset": directory.name,
                "threshold": threshold,
                "synthetic_duplicates": len(duplicates),
                "duplicate_reuses": sum(item.reuse for item in good),
                "duplicate_candidate_retrievals": sum(item.candidates_considered > 0 for item in good),
                "synthetic_hard_negatives": len(negatives),
                "hard_negative_reuses": sum(item.reuse for item in hard),
                "hard_negative_candidate_retrievals": sum(item.candidates_considered > 0 for item in hard),
            })
    return rows


def matched_svg(path: Path, summaries: list[dict]) -> None:
    labels = [row["configuration"] for row in summaries[1:]]
    metrics = ["input_tokens", "model_requests", "tool_calls", "active_execution_seconds", "elapsed_seconds"]
    colors = ["#2563eb", "#16a34a", "#9333ea"]
    values = [[row[m + "_improvement_percent"] for m in metrics] for row in summaries[1:]]
    low = min(-100.0, min(value for group in values for value in group) - 10)
    high = max(100.0, max(value for group in values for value in group) + 10)
    y = lambda value: 55 + (high - value) / (high - low) * 360
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="940" height="520" viewBox="0 0 940 520">', '<rect width="100%" height="100%" fill="white"/>', '<text x="470" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">Four-way matched efficiency change vs baseline (18 tasks)</text>', f'<line x1="90" y1="{y(0):.1f}" x2="890" y2="{y(0):.1f}" stroke="#111"/>']
    for mi, metric in enumerate(metrics):
        center, bar_width = 90 + (mi + 0.5) * 160, 40
        parts.append(f'<text x="{center:.1f}" y="440" text-anchor="middle" font-family="sans-serif" font-size="12">{metric.replace("_seconds", " time").replace("_", " ")}</text>')
        for ci, row in enumerate(summaries[1:]):
            value = row[metric + "_improvement_percent"]
            x, top, bottom = center + (ci - 1.5) * bar_width, min(y(value), y(0)), max(y(value), y(0))
            parts.append(f'<rect x="{x:.1f}" y="{top:.1f}" width="36" height="{max(1, bottom-top):.1f}" fill="{colors[ci]}"/><text x="{x+18:.1f}" y="{top-4:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10">{value:.1f}%</text>')
    for ci, label in enumerate(labels):
        parts.append(f'<rect x="{270+ci*145}" y="475" width="14" height="14" fill="{colors[ci]}"/><text x="{290+ci*145}" y="487" font-family="sans-serif" font-size="13">{label}</text>')
    parts.append("</svg>")
    write_text(path, "\n".join(parts))


def threshold_svg(path: Path, rows: list[dict]) -> None:
    grouped = []
    for threshold in sorted({row["threshold"] for row in rows}):
        selected = [row for row in rows if row["threshold"] == threshold]
        grouped.append((threshold, sum(r["duplicate_reuses"] for r in selected), sum(r["hard_negative_reuses"] for r in selected), sum(r["hard_negative_candidate_retrievals"] for r in selected)))
    maximum = max(max(item[1:]) for item in grouped) or 1
    x = lambda value: 70 + (value - 0.5) / 0.5 * 620
    y = lambda value: 350 - value / maximum * 280
    series = ((1, "duplicate reuse", "#16a34a"), (3, "hard-negative candidates", "#f59e0b"), (2, "unsafe hard-negative reuse", "#dc2626"))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="430">', '<rect width="100%" height="100%" fill="white"/>', '<text x="380" y="25" text-anchor="middle" font-family="sans-serif" font-size="18">Offline threshold sensitivity (public history + synthetic examples)</text>', '<line x1="70" y1="350" x2="690" y2="350" stroke="#111"/><line x1="70" y1="70" x2="70" y2="350" stroke="#111"/>']
    for index, label, color in series:
        points = " ".join(f"{x(item[0]):.1f},{y(item[index]):.1f}" for item in grouped)
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
    for threshold, *_ in grouped:
        parts.append(f'<text x="{x(threshold):.1f}" y="372" text-anchor="middle" font-family="sans-serif" font-size="11">{threshold:.2f}</text>')
    for position, (_, label, color) in enumerate(series):
        parts.append(f'<rect x="{115+position*210}" y="397" width="13" height="13" fill="{color}"/><text x="{133+position*210}" y="408" font-family="sans-serif" font-size="12">{label}</text>')
    parts.append("</svg>")
    write_text(path, "\n".join(parts))


def main() -> None:
    completed = load_jsonl(DATA / "completed_results.jsonl")
    incomplete = load_jsonl(DATA / "incomplete_results.jsonl")
    previous = json.loads((DATA / "aggregate.json").read_text(encoding="utf-8"))
    series = series_table(completed, incomplete)
    four_keys, four = four_way(completed)
    pair_keys, pairs = pairwise(completed)
    sensitivity = threshold_sensitivity()
    previous.update({
        "completed_evaluations": len(completed),
        "incomplete_infrastructure_rows": len(incomplete),
        "incomplete_infrastructure_consumption": {
            metric: sum(float(row.get(metric, 0) or 0) for row in incomplete) for metric in METRICS
        },
        "overall_completed": aggregate(completed),
        "four_way_matched_tasks": len(four_keys),
        "four_way_matched_datasets": sorted({row["dataset"] for row in four_keys}),
        "pairwise_matched_tasks": {row["configuration"]: row["matched_tasks"] for row in pairs},
        "source_hashes": {
            name: hashlib.sha256((REPOSITORY / "assignment2" / name).read_bytes()).hexdigest()
            for name in ("minhash.py", "policy.py", "content.py", "runner.py")
        },
    })
    write_csv(DATA / "completed_results.csv", completed)
    write_csv(DATA / "series_summary.csv", series)
    write_csv(DATA / "four_way_matched_summary.csv", four)
    write_csv(DATA / "pairwise_matched_summary.csv", pairs)
    write_csv(DATA / "threshold_sensitivity.csv", sensitivity)
    dump(DATA / "aggregate.json", previous)
    dump(DATA / "matched_task_ids.json", four_keys)
    dump(DATA / "pairwise_matched_task_ids.json", pair_keys)
    FIGURES.mkdir(exist_ok=True)
    matched_svg(FIGURES / "matched_efficiency.svg", four)
    threshold_svg(FIGURES / "threshold_sensitivity.svg", sensitivity)
    print(json.dumps({
        "completed": len(completed),
        "four_way_matched_tasks": len(four_keys),
        "pairwise_matched_tasks": previous["pairwise_matched_tasks"],
        "offline_only": True,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
