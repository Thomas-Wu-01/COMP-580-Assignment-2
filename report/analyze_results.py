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


# ---------------------------------------------------------------------------
# Threshold analysis on real public history records (all ten datasets)
# ---------------------------------------------------------------------------

ALL_DATASETS = ("tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "threads", "revisions", "logs")
THRESHOLDS = tuple(round(0.50 + 0.05 * step, 2) for step in range(11))
# Fields an incoming task would not carry: the verified answer and record bookkeeping.
NON_TASK_FIELDS = {
    "tickets": {"hid", "resolution_id", "opened"},
    "bugs": {"hid", "component", "root_cause", "filed"},
    "docs": {"hid", "category", "filed"},
    "citations": {"hid", "verdict", "filed"},
}
FREE_TEXT_FIELD = {"citations": "raw"}
NEUTRAL_EDIT = " Please let me know if anything else is needed."


def history_answer(dataset: str, record: dict) -> dict:
    """The answer reusing *record* would return, from its public verified fields."""

    if dataset == "tickets":
        return {"resolution_id": record["resolution_id"]}
    if dataset == "bugs":
        return {"component": record["component"], "root_cause": record["root_cause"]}
    if dataset == "docs":
        return {"category": record["category"], "duplicate_of": record["hid"]}
    if dataset == "citations":
        return record["verdict"]
    return record["answer"]


def doc_identifier(record: dict) -> str | None:
    match = re.search(r"\b(?:CHG|INC|POL)-\d{3,4}\b|\bREL-\d+\.\d+\b", str(record.get("title", "")), re.IGNORECASE)
    return match.group(0).upper() if match else None


def expected_answer(dataset: str, query: dict, others: list[dict]) -> dict:
    """Correct answer for a history record posed as a new task, from public fields only.

    For ``docs`` the answer names the history record describing the same item
    (README rule: same identifier and same status class, i.e. same verified
    category), or ``None`` when no other history record is that item.
    """

    if dataset != "docs":
        return history_answer(dataset, query)
    twins = [r["hid"] for r in others if doc_identifier(r) == doc_identifier(query) and r["category"] == query["category"]]
    return {"category": query["category"], "duplicate_of": twins[0] if twins else None}


def task_view(dataset: str, record: dict) -> dict:
    hidden = NON_TASK_FIELDS.get(dataset, {"hid", "answer", "filed"})
    return {key: deepcopy(value) for key, value in record.items() if key not in hidden}


def rerender(dataset: str, task: dict, kind: str) -> dict:
    """Answer-preserving re-renderings named in the dataset READMEs."""

    task = deepcopy(task)
    if kind == "exact":
        return task
    field = FREE_TEXT_FIELD.get(dataset, "body")
    if kind == "reformatted":  # re-wrapped whitespace and upper-cased headline
        task[field] = " ".join(str(task.get(field, "")).split())
        for headline in ("subject", "title"):
            if isinstance(task.get(headline), str):
                task[headline] = task[headline].upper()
        return task
    if kind == "edited":  # one neutral sentence: no identifier, number, or status word
        task[field] = str(task.get(field, "")) + NEUTRAL_EDIT
        return task
    raise ValueError(kind)


def raw_text(task: dict) -> str:
    """Everything an incoming task shows, for the MinHash-only baseline."""

    return " ".join(
        json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
        for _, value in sorted(task.items())
    )


def threshold_real_history() -> list[dict]:
    """Per-dataset, per-threshold evidence on real public history records.

    Two query sets per dataset, using only ``env/history.jsonl``:

    * duplicates: every history record with its answer removed, re-rendered
      exactly, reformatted, or lightly edited, queried against full history;
    * real hard negatives: leave-one-out -- every history record queried
      against all *other* records.  History holds no second copy of any item,
      so a retrieved neighbour with a different verified answer is a genuine
      look-alike that needs a different answer.

    ``policy`` is the submitted TaskReusePolicy (MinHash on canonical
    answer-critical text plus safety gate).  ``minhash_only`` reuses the top
    raw-text MinHash neighbour at or above the threshold, with no gate.
    """

    from assignment2.minhash import LSHIndex, MinHasher

    datasets = REPOSITORY / "assignment2" / "datasets"
    rows = []
    for dataset in ALL_DATASETS:
        records = load_jsonl(datasets / dataset / "env" / "history.jsonl")
        by_id = {r["hid"]: r for r in records}
        tasks = {r["hid"]: task_view(dataset, r) for r in records}
        expected_loo = {r["hid"]: expected_answer(dataset, r, [o for o in records if o["hid"] != r["hid"]]) for r in records}
        expected_dup = {r["hid"]: history_answer(dataset, r) for r in records}
        kinds = ("exact", "reformatted", "edited")
        queries = [("dup", kind, hid, rerender(dataset, tasks[hid], kind)) for kind in kinds for hid in tasks]
        queries += [("loo", "loo", hid, tasks[hid]) for hid in tasks]

        # MinHash-only: ranked raw-text neighbours, computed once per query.
        raw_index = LSHIndex(similarity_threshold=0.0, hasher=MinHasher())
        for hid, task in tasks.items():
            raw_index.add(hid, raw_text(task))
        raw_ranked = [
            [m for m in raw_index.query(raw_text(query), threshold=min(THRESHOLDS)) if not (role == "loo" and m.key == hid)]
            for role, _, hid, query in queries
        ]

        # Policy: candidates from its own index; decide() re-run only when the
        # candidate set above the threshold changes (its sole input).
        policy = TaskReusePolicy(dataset, records, dataset_dir=datasets / dataset / "env")
        signatures = {hid: policy.index._signatures[hid] for hid in tasks}
        policy_ranked, policy_decisions = [], []
        for role, _, hid, query in queries:
            if role == "loo":
                policy.index.remove(hid)
            ranked = policy.index.query(policy.semantic_text(query), threshold=min(THRESHOLDS))
            decisions, previous = {}, None
            for threshold in THRESHOLDS:
                keys = frozenset(m.key for m in ranked if m.similarity >= threshold)
                if keys != previous:
                    policy.threshold = threshold
                    decision = policy.decide(query) if keys else None
                    previous = keys
                decisions[threshold] = decision
            if role == "loo":
                policy.index.add_signature(hid, signatures[hid], payload=policy._entries[hid])
            policy_ranked.append(ranked)
            policy_decisions.append(decisions)

        for threshold in THRESHOLDS:
            for method in ("policy", "minhash_only"):
                tally = defaultdict(int)
                for number, (role, kind, hid, _) in enumerate(queries):
                    ranked = policy_ranked[number] if method == "policy" else raw_ranked[number]
                    above = [m for m in ranked if m.similarity >= threshold]
                    truth = (expected_dup if role == "dup" else expected_loo)[hid]
                    if method == "policy":
                        decision = policy_decisions[number][threshold]
                        reused = decision.answer if decision is not None and decision.reuse else None
                    else:
                        reused = history_answer(dataset, by_id[above[0].key]) if above else None
                    negatives = [m for m in above if history_answer(dataset, by_id[m.key]) != truth]
                    if role == "dup":
                        tally["dup_" + kind] += reused == truth
                        tally["dup_unsafe"] += reused is not None and reused != truth
                    else:
                        tally["loo_hard_negative_candidates"] += len(negatives)
                        tally["loo_queries_with_hard_negative"] += bool(negatives)
                        tally["loo_unsafe"] += reused is not None and reused != truth
                        tally["loo_correct_reuse"] += reused is not None and reused == truth
                n = len(records)
                rows.append({
                    "dataset": dataset, "threshold": threshold, "method": method, "history_records": n,
                    "recall_exact": tally["dup_exact"] / n,
                    "recall_reformatted": tally["dup_reformatted"] / n,
                    "recall_edited": tally["dup_edited"] / n,
                    "duplicate_unsafe_reuses": tally["dup_unsafe"],
                    "hard_negative_candidates": tally["loo_hard_negative_candidates"],
                    "queries_with_hard_negative_candidate": tally["loo_queries_with_hard_negative"],
                    "hard_negative_unsafe_reuses": tally["loo_unsafe"],
                    "unsafe_reuses": tally["dup_unsafe"] + tally["loo_unsafe"],
                    "hard_negative_unsafe_rate": tally["loo_unsafe"] / n,
                    "coincidental_correct_reuses": tally["loo_correct_reuse"],
                })
    return rows


def safe_threshold_summary(rows: list[dict]) -> list[dict]:
    """Per dataset: lowest zero-unsafe MinHash-only threshold vs the policy."""

    summary = []
    for dataset in ALL_DATASETS:
        own = [r for r in rows if r["dataset"] == dataset]
        raw = [r for r in own if r["method"] == "minhash_only"]
        safe = [r for r in raw if r["unsafe_reuses"] == 0]
        best = min(safe, key=lambda r: r["threshold"]) if safe else None
        at90 = {r["method"]: r for r in own if r["threshold"] == 0.90}
        summary.append({
            "dataset": dataset,
            "minhash_only_lowest_safe_threshold": best["threshold"] if best else None,
            "minhash_only_edited_recall_at_lowest_safe": best["recall_edited"] if best else None,
            "minhash_only_unsafe_at_0.50": next(r["unsafe_reuses"] for r in raw if r["threshold"] == 0.50),
            "minhash_only_unsafe_at_0.90": at90["minhash_only"]["unsafe_reuses"],
            "minhash_only_edited_recall_at_0.90": at90["minhash_only"]["recall_edited"],
            "policy_hard_negative_candidates_at_0.50": next(r["hard_negative_candidates"] for r in own if r["method"] == "policy" and r["threshold"] == 0.50),
            "policy_hard_negative_candidates_at_0.90": at90["policy"]["hard_negative_candidates"],
            "policy_unsafe_any_threshold": sum(r["unsafe_reuses"] for r in own if r["method"] == "policy"),
            "policy_edited_recall_at_0.90": at90["policy"]["recall_edited"],
        })
    return summary


def threshold_by_dataset_svg(path: Path, rows: list[dict]) -> None:
    """Small multiples: one panel per dataset, recall and unsafe reuse vs threshold."""

    series = (  # (method, metric, label, colour, dash)
        ("minhash_only", "recall_edited", "MinHash-only: edited-duplicate recall", "#257de0", ""),
        ("minhash_only", "hard_negative_unsafe_rate", "MinHash-only: wrong answer reused (leave-one-out)", "#f47230", "7 4"),
        ("policy", "recall_edited", "Submitted policy: edited-duplicate recall", "#00b894", "2 3"),
    )
    width, cols, panel_w, panel_h = 1000, 5, 160, 120
    left, top, gap_x, gap_y = 52, 92, 30, 62
    height = top + 2 * panel_h + gap_y + 52
    ink, muted, grid = "#191919", "#666666", "#e3e3e3"
    font = 'font-family="Segoe UI, Arial, sans-serif"'
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="24" text-anchor="middle" {font} font-size="16" fill="{ink}">Threshold sweep on real public history, per dataset</text>',
        f'<text x="{width / 2}" y="43" text-anchor="middle" {font} font-size="11.5" fill="{muted}">Orange: share of history records (leave-one-out) given a wrong answer from a look-alike record. The submitted policy reused no wrong answer at any threshold.</text>',
    ]
    for position, (_, _, label, colour, dash) in enumerate(series):
        x = 40 + position * 330
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{x}" y1="64" x2="{x + 26}" y2="64" stroke="{colour}" stroke-width="2.5"{dash_attr}/>'
                     f'<text x="{x + 33}" y="68" {font} font-size="11.5" fill="{ink}">{label}</text>')
    for index, dataset in enumerate(ALL_DATASETS):
        ox = left + (index % cols) * (panel_w + gap_x)
        oy = top + (index // cols) * (panel_h + gap_y)
        sx = lambda t: ox + (t - 0.5) / 0.5 * panel_w
        sy = lambda v: oy + panel_h - v * panel_h
        parts.append(f'<text x="{ox}" y="{oy - 8}" {font} font-size="12" font-weight="600" fill="{ink}">{dataset}</text>')
        for tick in (0.0, 0.5, 1.0):
            parts.append(f'<line x1="{ox}" y1="{sy(tick):.1f}" x2="{ox + panel_w}" y2="{sy(tick):.1f}" stroke="{grid}" stroke-width="1"/>')
            if index % cols == 0:
                parts.append(f'<text x="{ox - 6}" y="{sy(tick) + 4:.1f}" text-anchor="end" {font} font-size="10" fill="{muted}">{int(tick * 100)}%</text>')
        for tick in (0.5, 0.75, 1.0):
            parts.append(f'<text x="{sx(tick):.1f}" y="{oy + panel_h + 14}" text-anchor="middle" {font} font-size="10" fill="{muted}">{tick:.2f}</text>')
        own = [r for r in rows if r["dataset"] == dataset]
        for method, metric, _, colour, dash in series:
            points = sorted((r["threshold"], r[metric]) for r in own if r["method"] == method)
            coords = " ".join(f"{sx(t):.1f},{sy(v):.1f}" for t, v in points)
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<polyline points="{coords}" fill="none" stroke="#ffffff" stroke-width="5" stroke-linejoin="round"/>')
            parts.append(f'<polyline points="{coords}" fill="none" stroke="{colour}" stroke-width="2" stroke-linejoin="round"{dash_attr}/>')
    parts.append(f'<text x="{width / 2}" y="{height - 12}" text-anchor="middle" {font} font-size="11.5" fill="{muted}">MinHash similarity threshold (0.50 to 1.00); full values in report/data/threshold_real_history.csv</text>')
    parts.append("</svg>")
    write_text(path, "\n".join(parts))


# ---------------------------------------------------------------------------
# Computational overhead versus savings (recorded runs, four-way matched set)
# ---------------------------------------------------------------------------

def overhead_vs_savings(completed: list[dict], four_keys: list[dict]) -> list[dict]:
    index_rows = json.loads((DATA / "index_construction_seconds.json").read_text(encoding="utf-8"))["series"]
    index_seconds = {(r["configuration"], r["dataset"]): r["task_index_construction_seconds"] for r in index_rows}
    keyed = {(r["dataset"], r["configuration"], r["task_id"]): r for r in completed}
    matched_datasets = sorted({key["dataset"] for key in four_keys})
    rows = []
    for config in CONFIGS[1:]:
        for dataset in matched_datasets + ["all matched"]:
            keys = [k for k in four_keys if dataset == "all matched" or k["dataset"] == dataset]
            base = [keyed[(k["dataset"], "baseline", k["task_id"])] for k in keys]
            current = [keyed[(k["dataset"], config, k["task_id"])] for k in keys]
            datasets = matched_datasets if dataset == "all matched" else [dataset]
            build = sum(index_seconds.get((config, name), 0.0) for name in datasets)
            lookup = sum(float(r.get("task_lookup_seconds", 0) or 0) for r in current)
            content = sum(float((r.get("content") or {}).get("total_processing_seconds", 0)) for r in current)
            overhead = build + lookup + content
            saved_active = sum(float(r["active_execution_seconds"]) for r in base) - sum(float(r["active_execution_seconds"]) for r in current)
            rows.append({
                "configuration": config, "dataset": dataset, "tasks": len(keys),
                "task_reuses": sum(r.get("answer_source") == "task_reuse" for r in current),
                "index_build_seconds": build, "lookup_seconds": lookup,
                "content_processing_seconds": content, "total_overhead_seconds": overhead,
                "active_seconds_saved": saved_active,
                "elapsed_seconds_saved": sum(float(r["elapsed_seconds"]) for r in base) - sum(float(r["elapsed_seconds"]) for r in current),
                "input_tokens_saved": sum(int(r["input_tokens"]) for r in base) - sum(int(r["input_tokens"]) for r in current),
                "estimated_tool_output_tokens_saved": sum(int((r.get("content") or {}).get("estimated_tool_output_tokens_saved", 0)) for r in current),
                "overhead_share_of_config_active_time": overhead / sum(float(r["active_execution_seconds"]) for r in current),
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


def main() -> None:
    completed = load_jsonl(DATA / "completed_results.jsonl")
    incomplete = load_jsonl(DATA / "incomplete_results.jsonl")
    previous = json.loads((DATA / "aggregate.json").read_text(encoding="utf-8"))
    series = series_table(completed, incomplete)
    four_keys, four = four_way(completed)
    pair_keys, pairs = pairwise(completed)
    sensitivity = threshold_sensitivity()
    real_thresholds = threshold_real_history()
    overhead = overhead_vs_savings(completed, four_keys)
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
    write_csv(DATA / "threshold_real_history.csv", real_thresholds)
    write_csv(DATA / "threshold_real_history_summary.csv", safe_threshold_summary(real_thresholds))
    write_csv(DATA / "overhead_vs_savings.csv", overhead)
    dump(DATA / "aggregate.json", previous)
    dump(DATA / "matched_task_ids.json", four_keys)
    dump(DATA / "pairwise_matched_task_ids.json", pair_keys)
    FIGURES.mkdir(exist_ok=True)
    matched_svg(FIGURES / "matched_efficiency.svg", four)
    threshold_by_dataset_svg(FIGURES / "threshold_by_dataset.svg", real_thresholds)
    print(json.dumps({
        "completed": len(completed),
        "four_way_matched_tasks": len(four_keys),
        "pairwise_matched_tasks": previous["pairwise_matched_tasks"],
        "offline_only": True,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
