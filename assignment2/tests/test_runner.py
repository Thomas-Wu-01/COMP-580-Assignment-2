"""Offline tests for experimental planning, staging, aggregation, and checkpoints."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from assignment2.policy import ReuseDecision, TaskReusePolicy
from assignment2.runner import (
    EXPERIMENT_MODEL,
    TIMING_SCOPE,
    DailyQuotaExceeded,
    ExperimentBudgetExceeded,
    ExperimentLimits,
    RateLimitConfig,
    SharedRateLimiter,
    _aggregate,
    _load_jsonl,
    _public_tasks,
    _run_series,
    _stage_public_task,
    _task_reuse_result,
    _write_jsonl,
    experiment_plan,
    run_experiments,
)


class RunnerTests(unittest.TestCase):
    def test_shared_rolling_rate_limiter_with_mock_clock_and_interleaved_workers(self):
        class FakeClock:
            now = 1_000.0
            sleeps = []

            def time(self):
                return self.now

            def sleep(self, seconds):
                self.sleeps.append(seconds)
                self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            config = RateLimitConfig(requests_per_minute=12)
            workers = [
                SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep),
                SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep),
            ]
            admission_times = []
            for number in range(25):
                workers[number % 2].acquire()
                admission_times.append(clock.now)
            for index, stamp in enumerate(admission_times):
                in_window = [value for value in admission_times[:index + 1] if value > stamp - 60]
                self.assertLessEqual(len(in_window), 12)
            self.assertEqual(sum(clock.sleeps), 120.0)

    def test_retry_after_and_daily_safeguard_are_shared(self):
        class FakeClock:
            now = 2_000.0
            def time(self): return self.now
            def sleep(self, seconds): self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            config = RateLimitConfig(requests_per_minute=15, requests_per_day=2)
            first = SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep)
            second = SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep)
            first.acquire()
            first.respect_retry_after("7")
            self.assertEqual(second.acquire(), 7.0)
            with self.assertRaises(DailyQuotaExceeded):
                first.acquire()

    def test_shared_tpm_window_waits_for_large_reservations(self):
        class FakeClock:
            now = 3_000.0
            sleeps = []
            def time(self): return self.now
            def sleep(self, seconds):
                self.sleeps.append(seconds)
                self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            config = RateLimitConfig(requests_per_minute=12, tokens_per_minute=200_000)
            limiter = SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep)
            limiter.reserve(120_000)
            limiter.reserve(80_000)
            admission = limiter.reserve(1)
            self.assertEqual(admission["tpm_wait_seconds"], 60.0)
            self.assertEqual(admission["rpm_wait_seconds"], 0.0)

    def test_token_reservations_are_shared_across_workers(self):
        class FakeClock:
            now = 4_000.0
            def time(self): return self.now
            def sleep(self, seconds): self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            config = RateLimitConfig(requests_per_minute=12, tokens_per_minute=200_000)
            workers = [
                SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep),
                SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep),
            ]
            first = workers[0].reserve(110_000)
            second = workers[1].reserve(90_000)
            saved = json.loads(state.read_text(encoding="utf-8"))
            self.assertNotEqual(first["reservation_id"], second["reservation_id"])
            self.assertEqual(sum(row[1] for row in saved["tokens"]), 200_000)

    def test_underestimated_usage_is_reconciled_conservatively(self):
        class FakeClock:
            now = 5_000.0
            def time(self): return self.now
            def sleep(self, seconds): self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            limiter = SharedRateLimiter(
                state, RateLimitConfig(requests_per_minute=12, tokens_per_minute=200_000),
                clock=clock.time, sleeper=clock.sleep,
            )
            admission = limiter.reserve(50_000)
            limiter.reconcile(admission["reservation_id"], 150_000)
            following = limiter.reserve(60_000)
            self.assertEqual(following["tpm_wait_seconds"], 60.0)

    def test_oversized_request_stops_without_waiting(self):
        with tempfile.TemporaryDirectory() as directory:
            limiter = SharedRateLimiter(
                Path(directory) / "shared.json",
                RateLimitConfig(requests_per_minute=12, tokens_per_minute=200_000),
            )
            with self.assertRaisesRegex(ExperimentBudgetExceeded, "single_request_tokens"):
                limiter.reserve(200_001)

    def test_temporary_tpm_cooldown_is_shared(self):
        class FakeClock:
            now = 6_000.0
            def time(self): return self.now
            def sleep(self, seconds): self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            config = RateLimitConfig(requests_per_minute=12, tokens_per_minute=200_000)
            first = SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep)
            second = SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep)
            first.respect_retry_after(None, default_seconds=60)
            admission = second.reserve(1_000)
            self.assertEqual(admission["tpm_wait_seconds"], 60.0)

    def test_daily_quota_does_not_reset_at_utc_midnight_and_survives_restart(self):
        class FakeClock:
            now = 86_399.0
            def time(self): return self.now
            def sleep(self, seconds): self.now += seconds

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "shared.json"
            config = RateLimitConfig(requests_per_minute=12, requests_per_day=1)
            SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep).acquire()
            clock.now = 86_401.0
            restarted = SharedRateLimiter(state, config, clock=clock.time, sleeper=clock.sleep)
            with self.assertRaises(DailyQuotaExceeded):
                restarted.acquire()
            saved = json.loads(state.read_text(encoding="utf-8"))
            self.assertEqual(saved["rpd_count"], 1)

    def test_submitted_modules_do_not_import_external_diagnostics(self):
        package = Path(__file__).resolve().parents[1]
        for name in ("minhash.py", "policy.py", "content.py", "runner.py"):
            text = (package / name).read_text(encoding="utf-8")
            self.assertNotIn("diagnostics_baseline", text)

    def test_reuse_hit_elapsed_covers_lookup_staging_and_verifier(self):
        task = _public_tasks("tickets")[0][3]
        decision = ReuseDecision(True, {"resolution_id": "R-01"}, "H-test", 1.0, "test", 1)

        def slow_verifier(*args):
            time.sleep(0.05)
            return 0

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("assignment2.runner._verify", side_effect=slow_verifier):
            result = _task_reuse_result(
                "tickets", "task", task, decision, Path(directory), ExperimentLimits(), 0.25,
            )
        self.assertEqual(result["timing_scope"], TIMING_SCOPE)
        self.assertGreaterEqual(result["verifier_seconds"], 0.05)
        self.assertGreaterEqual(
            result["elapsed_seconds"],
            0.25 + result["staging_seconds"] + result["verifier_seconds"] - 1e-5,
        )
        self.assertEqual(result["active_execution_seconds"], result["elapsed_seconds"])

    def test_reuse_miss_lookup_is_charged_to_model_task_elapsed(self):
        worker_result = {
            "task_id": _public_tasks("tickets")[0][1], "verification": "FAIL", "completed": True, "infrastructure_failure": False,
            "termination_reason": "normal", "elapsed_seconds": 10.0,
            "active_execution_seconds": 4.0, "local_processing_seconds": 1.0,
        }

        def slow_miss(policy, incoming):
            time.sleep(0.02)
            return ReuseDecision(False, None, None, None, "test miss", 0)

        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("assignment2.runner._run_worker_subprocess", return_value=dict(worker_result)), \
                mock.patch.object(TaskReusePolicy, "decide", autospec=True, side_effect=slow_miss),                 contextlib.redirect_stdout(io.StringIO()):
            summary = _run_series({
                "dataset": "tickets", "configuration": "task", "output_dir": directory,
                "task_limit": 1, "limits": ExperimentLimits().__dict__, "content_options": {},
                "rate_limit": RateLimitConfig().__dict__, "resume": False,
            })
            rows = _load_jsonl(Path(directory) / "task" / "tickets" / "results.jsonl")
        (row,) = rows.values()
        self.assertGreaterEqual(row["task_lookup_seconds"], 0.02)
        self.assertAlmostEqual(row["elapsed_seconds"], 10.0 + row["task_lookup_seconds"], places=5)
        self.assertAlmostEqual(row["active_execution_seconds"], 4.0 + row["task_lookup_seconds"], places=5)
        self.assertEqual(summary["aggregate"]["records"], 1)

    def test_policy_module_entry_point_still_dispatches_to_runner(self):
        repository = Path(__file__).resolve().parents[2]
        completed = subprocess.run(
            [sys.executable, "-m", "assignment2.policy", "experiment", "--datasets", "tickets",
             "--configurations", "baseline", "--pilot-limit", "1", "--dry-run"],
            cwd=str(repository), capture_output=True, text=True, timeout=60, check=True,
        )
        self.assertEqual(json.loads(completed.stdout)["total_task_executions"], 1)

    def test_four_configurations_receive_identical_ordered_tasks(self):
        configurations = ["baseline", "task", "content", "combined"]
        plan = experiment_plan(
            ["tickets", "docs"], configurations,
            task_limit=3, seed=580, limits=ExperimentLimits(),
        )
        self.assertEqual(plan["model"], "gemini-3.5-flash-lite")
        self.assertEqual(plan["total_task_executions"], 24)
        by_dataset = {}
        for series in plan["series"]:
            ids = [task["task_id"] for task in series["tasks"]]
            if series["dataset"] in by_dataset:
                self.assertEqual(ids, by_dataset[series["dataset"]])
            else:
                by_dataset[series["dataset"]] = ids
            sequences = [task["sequence"] for task in series["tasks"]]
            self.assertEqual(sequences, sorted(sequences))

    def test_dry_run_does_not_require_credentials_or_create_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "not-created"
            plan = run_experiments(
                ["tickets"], ["baseline", "combined"], output,
                task_limit=1, dry_run=True,
            )
            self.assertTrue(plan["dry_run"])
            self.assertFalse(output.exists())
            self.assertEqual(plan["total_task_executions"], 2)

    def test_staging_contains_public_files_but_no_incoming_tree_or_credentials(self):
        tickets = experiment_plan(
            ["tickets"], ["baseline"], task_limit=1, seed=580, limits=ExperimentLimits()
        )["series"][0]["tasks"][0]["task_id"]
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory) / "stage"
            task = _stage_public_task("tickets", tickets, stage)
            self.assertEqual(task["tid"], tickets)
            self.assertTrue((stage / "INSTRUCTIONS.md").is_file())
            self.assertTrue((stage / "history.jsonl").is_file())
            self.assertTrue((stage / "task.json").is_file())
            self.assertFalse((stage / "incoming").exists())
            self.assertFalse(any(path.name == ".env" for path in stage.rglob("*")))
            self.assertFalse(any(path.name.casefold() == "hidden" for path in stage.rglob("*")))

    def test_corpus_staging_includes_public_scenarios(self):
        task_id = experiment_plan(
            ["hosts"], ["baseline"], task_limit=1, seed=580, limits=ExperimentLimits()
        )["series"][0]["tasks"][0]["task_id"]
        with tempfile.TemporaryDirectory() as directory:
            stage = Path(directory) / "stage"
            _stage_public_task("hosts", task_id, stage)
            self.assertTrue((stage / "scenarios").is_dir())
            self.assertTrue(any(path.is_file() for path in (stage / "scenarios").rglob("*")))

    def test_jsonl_checkpoint_rewrite_has_one_record_per_task(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.jsonl"
            _write_jsonl(path, [
                {"task_id": "T-1", "verification": "FAIL"},
                {"task_id": "T-2", "verification": "PASS"},
            ])
            updated = _load_jsonl(path)
            updated["T-1"] = {"task_id": "T-1", "verification": "PASS"}
            _write_jsonl(path, [updated["T-1"], updated["T-2"]])
            rows = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)
            self.assertEqual(_load_jsonl(path)["T-1"]["verification"], "PASS")

    def test_aggregate_keeps_infrastructure_failures_in_denominator(self):
        summary = _aggregate([
            {"verification": "PASS", "completed": True, "infrastructure_failure": False,
             "termination_reason": "normal"},
            {"verification": "FAIL", "completed": False, "infrastructure_failure": True,
             "termination_reason": "http_error"},
        ])
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["verified_accuracy_all_records"], 0.5)
        self.assertEqual(summary["infrastructure_failures"], 1)
        self.assertEqual(summary["termination_reasons"]["http_error"], 1)

    def test_resume_can_add_datasets_and_extend_task_limit(self):
        empty_summary = {"dataset": "mock", "configuration": "baseline", "aggregate": {}}
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch("assignment2.runner._load_environment", return_value=["secret"]), \
                mock.patch("assignment2.runner._run_series", return_value=empty_summary):
            output = Path(directory) / "experiment"
            run_experiments(
                ["tickets"], ["baseline"], output,
                task_limit=2, concurrency=1,
            )
            run_experiments(
                ["tickets", "configs"], ["baseline"], output,
                task_limit=5, concurrency=1, resume=True,
            )
            configuration = json.loads((output / "configuration.json").read_text(encoding="utf-8"))
            self.assertEqual(configuration["datasets"], ["tickets", "configs"])
            self.assertEqual(configuration["task_limit"], 5)
            self.assertTrue(configuration["scope_history"])


if __name__ == "__main__":
    unittest.main()
