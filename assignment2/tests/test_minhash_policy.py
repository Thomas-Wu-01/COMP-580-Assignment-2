"""Reproducible offline tests; these never read incoming tasks or hidden labels."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

from assignment2.minhash import (
    LSHIndex,
    MinHasher,
    estimated_jaccard,
    exact_jaccard,
    tokenize,
    word_shingles,
)
from assignment2.policy import CORPUS_DATASETS, TaskReusePolicy


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ROOT / "datasets"


class MinHashTests(unittest.TestCase):
    def setUp(self) -> None:
        self.hasher = MinHasher()

    def test_identical_unicode_and_duplicate_shingles(self) -> None:
        self.assertEqual(tokenize("Ｃafé CAFÉ"), ("café", "café"))
        text = "alpha beta gamma alpha beta gamma"
        shingles = word_shingles(text)
        self.assertEqual(len(shingles), 3)
        self.assertEqual(self.hasher.signature_text(text), self.hasher.signature(shingles))
        self.assertEqual(len(self.hasher.signature_text(text)), 128)

    def test_disjoint_shingles_have_low_similarity(self) -> None:
        left = self.hasher.signature_text("alpha beta gamma delta epsilon zeta")
        right = self.hasher.signature_text("one two three four five six")
        self.assertLess(estimated_jaccard(left, right), 0.10)

    def test_estimate_tracks_exact_jaccard(self) -> None:
        cases = [
            ("a b c d e f g h", "a b c d e f g h"),
            ("a b c d e f g h", "a b c d x y z h"),
            ("red orange yellow green blue violet", "red orange yellow black white violet"),
            ("one two three four five six", "seven eight nine ten eleven twelve"),
        ]
        for left, right in cases:
            exact = exact_jaccard(word_shingles(left), word_shingles(right))
            estimate = estimated_jaccard(self.hasher.signature_text(left), self.hasher.signature_text(right))
            self.assertAlmostEqual(estimate, exact, delta=0.16)

    def test_hashing_is_reproducible_across_processes(self) -> None:
        command = [
            sys.executable,
            "-c",
            "import json; from assignment2.minhash import MinHasher; "
            "print(json.dumps(MinHasher().signature_text('naïve café delta echo foxtrot')))"
        ]
        first = subprocess.check_output(command, cwd=ROOT.parent, text=True).strip()
        second = subprocess.check_output(command, cwd=ROOT.parent, text=True).strip()
        self.assertEqual(first, second)
        self.assertEqual(len(json.loads(first)), 128)

    def test_lsh_retrieves_and_ranks_similar_candidates(self) -> None:
        index = LSHIndex(similarity_threshold=0.20)
        index.add("exact", "alpha beta gamma delta epsilon zeta eta theta")
        index.add("near", "alpha beta gamma delta epsilon zeta eta other")
        index.add("far", "one two three four five six seven eight")
        matches = index.query("alpha beta gamma delta epsilon zeta eta theta")
        self.assertEqual(matches[0].key, "exact")
        self.assertIn("near", [match.key for match in matches])
        self.assertNotIn("far", [match.key for match in matches])

    def test_empty_and_short_inputs_never_match(self) -> None:
        index = LSHIndex(similarity_threshold=0.0)
        index.add("empty", "")
        index.add("short", "only two")
        self.assertEqual(index.query(""), [])
        self.assertEqual(index.query("only two"), [])
        self.assertEqual(estimated_jaccard(self.hasher.signature_text(""), self.hasher.signature_text("")), 0.0)

    def test_exactly_128_hashes_is_enforced(self) -> None:
        with self.assertRaises(ValueError):
            MinHasher(num_hashes=64)


def ticket(hid: str, resolution: str = "R-07", **changes):
    value = {
        "hid": hid,
        "product": "Ledger Pro",
        "error_code": "E-1042",
        "platform": "Windows",
        "resolution_id": resolution,
        "subject": "Export fails",
        "body": "Actual: Export fails after updating. The preview remains blank. Attempted: restarted once.",
    }
    value.update(changes)
    return value


class PolicyTests(unittest.TestCase):
    def test_genuine_ticket_duplicate_reuses_verified_answer(self) -> None:
        policy = TaskReusePolicy("tickets", [ticket("H-000001")])
        incoming = ticket("unused")
        incoming.pop("resolution_id")
        decision = policy.decide(incoming)
        self.assertTrue(decision.reuse)
        self.assertEqual(decision.answer, {"resolution_id": "R-07"})
        self.assertEqual(decision.source_id, "H-000001")

    def test_public_history_record_can_be_reused_without_incoming_data(self) -> None:
        history_path = DATASETS / "tickets" / "env" / "history.jsonl"
        with history_path.open("r", encoding="utf-8") as stream:
            historical = json.loads(next(stream))
        policy = TaskReusePolicy.from_history_file("tickets", history_path)
        synthetic_duplicate = {key: value for key, value in historical.items() if key not in {"hid", "resolution_id", "opened"}}
        decision = policy.decide(synthetic_duplicate)
        self.assertTrue(decision.reuse)
        self.assertEqual(decision.answer, {"resolution_id": historical["resolution_id"]})

    def test_first_public_history_record_is_schema_compatible_for_all_datasets(self) -> None:
        answer_fields = {"hid", "resolution_id", "component", "root_cause", "category", "verdict", "answer",
                         "filed", "opened", "reported"}
        for dataset in ("tickets", "bugs", "docs", "citations", *sorted(CORPUS_DATASETS)):
            with self.subTest(dataset=dataset):
                history_path = DATASETS / dataset / "env" / "history.jsonl"
                with history_path.open("r", encoding="utf-8") as stream:
                    historical = json.loads(next(stream))
                policy = TaskReusePolicy.from_history_file(dataset, history_path)
                synthetic_duplicate = {key: value for key, value in historical.items() if key not in answer_fields}
                self.assertTrue(policy.decide(synthetic_duplicate).reuse)

    def test_high_similarity_ticket_hard_negative_is_rejected(self) -> None:
        # A long shared story makes this an LSH candidate above 0.90; the
        # changed answer-critical platform must still reject it.
        long_story = " ".join("detail%03d" % number for number in range(120))
        historical = ticket("H-000001", body=long_story)
        incoming = dict(historical, platform="Linux")
        incoming.pop("resolution_id")
        decision = TaskReusePolicy("tickets", [historical]).decide(incoming)
        self.assertFalse(decision.reuse)
        self.assertEqual(decision.candidates_considered, 1)

    def test_changed_story_cue_is_rejected_even_with_same_structured_fields(self) -> None:
        historical = ticket("H-000001")
        incoming = dict(historical, body=historical["body"].replace("after updating", "with an extension"))
        incoming.pop("resolution_id")
        self.assertFalse(TaskReusePolicy("tickets", [historical]).decide(incoming).reuse)

    def test_reordered_semantic_relationship_is_rejected(self) -> None:
        historical = ticket(
            "H-000001",
            body="The application works on Wi-Fi but fails on Ethernet. The problem is consistent.",
        )
        incoming = dict(
            historical,
            body="The application fails on Wi-Fi but works on Ethernet. The problem is consistent.",
        )
        incoming.pop("resolution_id")
        self.assertFalse(TaskReusePolicy("tickets", [historical]).decide(incoming).reuse)

    def test_negation_and_changed_numerical_values_are_rejected(self) -> None:
        historical = ticket("H-000001", body="The export does not fail with 16 rows. It fails with 32 rows.")
        policy = TaskReusePolicy("tickets", [historical])
        negated = dict(historical, body="The export does fail with 16 rows. It fails with 32 rows.")
        negated.pop("resolution_id")
        changed_number = dict(historical, body="The export does not fail with 16 rows. It fails with 64 rows.")
        changed_number.pop("resolution_id")
        self.assertFalse(policy.decide(negated).reuse)
        self.assertFalse(policy.decide(changed_number).reuse)

    def test_harmless_story_formatting_preserves_recall(self) -> None:
        historical = ticket("H-000001", body="Actual: Export FAILS after updating.\nThe preview remains blank!")
        incoming = dict(historical, body="actual export fails after updating; the preview remains blank")
        incoming.pop("resolution_id")
        self.assertTrue(TaskReusePolicy("tickets", [historical]).decide(incoming).reuse)

    def test_conservative_gate_reports_paraphrase_recall_limitation(self) -> None:
        historical = ticket("H-000001", body="The export fails after updating. The preview remains blank.")
        incoming = dict(historical, body="After an upgrade, exporting stops working and no preview appears.")
        incoming.pop("resolution_id")
        # This is intentionally a no-reuse result: without a semantic oracle,
        # accepting synonyms would also admit cue-changing hard negatives.
        self.assertFalse(TaskReusePolicy("tickets", [historical]).decide(incoming).reuse)

    def test_ambiguous_conflicting_answers_are_rejected(self) -> None:
        policy = TaskReusePolicy("tickets", [ticket("H-000001", "R-07"), ticket("H-000002", "R-11")])
        incoming = ticket("unused")
        incoming.pop("resolution_id")
        decision = policy.decide(incoming)
        self.assertFalse(decision.reuse)
        self.assertIn("ambiguous", decision.reason)

    def test_bug_normalization_and_changed_version(self) -> None:
        history = {
            "hid": "H-100001", "exception": "builtins.TimeoutError",
            "top_frame": "lattice/net/http.py::fetch:72", "version": "v3.1.2",
            "component": "networking", "root_cause": "RC-13", "title": "timeout",
            "body": "Actual: It failed after upgrading. The remote call never returned.",
            "stacktrace": "trace",
        }
        policy = TaskReusePolicy("bugs", [history])
        incoming = dict(history, exception="TimeoutError", top_frame="lattice.net.http.fetch", version="3.1.9")
        for key in ("hid", "component", "root_cause"):
            incoming.pop(key)
        self.assertEqual(policy.decide(incoming).answer, {"component": "networking", "root_cause": "RC-13"})
        incoming["version"] = "3.2.0"
        self.assertFalse(policy.decide(incoming).reuse)

    def test_docs_identifier_status_and_duplicate_of(self) -> None:
        history = {
            "hid": "H-abc123", "category": "change-approved",
            "title": "CHG-4412: payroll change", "body": "Decision: approved. The board authorised it.",
        }
        policy = TaskReusePolicy("docs", [history])
        equivalent = {"title": "chg-4412: another title", "body": "The proposal was authorised. It is approved."}
        decision = policy.decide(equivalent)
        self.assertTrue(decision.reuse)
        self.assertEqual(decision.answer, {"category": "change-approved", "duplicate_of": "H-abc123"})
        changed_status = {"title": equivalent["title"], "body": "The proposal is pending. It remains a request."}
        self.assertFalse(policy.decide(changed_status).reuse)
        changed_identifier = {"title": "CHG-4413: another title", "body": equivalent["body"]}
        self.assertFalse(policy.decide(changed_identifier).reuse)

    def test_docs_previously_verified_task_preserves_history_duplicate_target(self) -> None:
        history = {
            "hid": "H-abc123", "category": "change-approved",
            "title": "CHG-4412: payroll change", "body": "Decision: approved. The board authorised it.",
        }
        policy = TaskReusePolicy("docs", [history])
        verified_task = {"tid": "T-111111", "title": history["title"], "body": history["body"]}
        answer = {"category": "change-approved", "duplicate_of": "H-abc123"}
        policy.add_verified(verified_task, answer, verified=True)
        decision = policy.decide({"title": history["title"], "body": history["body"]})
        self.assertTrue(decision.reuse)
        self.assertEqual(decision.answer, answer)

    def test_docs_verified_nonhistory_document_never_uses_task_id_as_duplicate_of(self) -> None:
        policy = TaskReusePolicy("docs")
        verified_task = {
            "tid": "T-222222", "title": "POL-777: access policy",
            "body": "This policy is effective. It is now in force.",
        }
        answer = {"category": "policy-final", "duplicate_of": None}
        policy.add_verified(verified_task, answer, verified=True)
        decision = policy.decide(dict(verified_task))
        self.assertTrue(decision.reuse)
        self.assertEqual(decision.answer, answer)
        self.assertNotEqual(decision.answer["duplicate_of"], "T-222222")

    def test_citation_normalizes_all_five_fields_and_preserves_verdict(self) -> None:
        history = {
            "hid": "H-c1a2b3",
            "verdict": {"doi": "10.1/example", "status": "correct", "wrong_fields": []},
            "citation": {
                "doi": "https://doi.org/10.1/EXAMPLE", "title": "A Useful Paper!",
                "authors": ["Priya Nair", "Tomas Vik"], "venue": "NIPS", "year": 2024,
            },
            "raw": "ignored style",
        }
        policy = TaskReusePolicy("citations", [history], dataset_dir=DATASETS / "citations" / "env")
        incoming = {"citation": {
            "doi": "doi:10.1/example", "title": "a useful paper",
            "authors": ["Nair, P.", "T. Vik"], "venue": "NeurIPS", "year": 2024,
        }, "raw": "different style"}
        decision = policy.decide(incoming)
        self.assertTrue(decision.reuse)
        self.assertEqual(decision.answer, history["verdict"])
        incoming["citation"]["year"] = 2025
        self.assertFalse(policy.decide(incoming).reuse)

    def test_all_six_corpus_datasets_preserve_nested_answers(self) -> None:
        expected = {"hosts": ["api-1", "api-2"], "count": 2}
        for dataset in sorted(CORPUS_DATASETS):
            with self.subTest(dataset=dataset):
                history = {
                    "hid": "H-222222", "scenario": "CFG-1234", "kind": "affected hosts",
                    "target": "api-01", "subject": "request", "body": "please inspect", "answer": expected,
                }
                policy = TaskReusePolicy(dataset, [history])
                incoming = dict(history, scenario="cfg1234", target="API01")
                incoming.pop("hid")
                incoming.pop("answer")
                decision = policy.decide(incoming)
                self.assertTrue(decision.reuse)
                self.assertEqual(decision.answer, expected)
                incoming["target"] = "api-02"
                self.assertFalse(policy.decide(incoming).reuse)

    def test_unverified_runtime_answer_cannot_be_indexed(self) -> None:
        policy = TaskReusePolicy("tickets")
        incoming = ticket("unused")
        incoming["tid"] = "T-123456"
        incoming.pop("resolution_id")
        with self.assertRaises(ValueError):
            policy.add_verified(incoming, {"resolution_id": "R-07"}, verified=False)
        self.assertEqual(len(policy.index), 0)
        policy.add_verified(incoming, {"resolution_id": "R-07"}, verified=True)
        self.assertEqual(len(policy.index), 1)
        self.assertTrue(policy.decide(incoming).reuse)

    def test_answers_are_defensive_copies(self) -> None:
        policy = TaskReusePolicy("tickets", [ticket("H-000001")])
        incoming = ticket("unused")
        incoming.pop("resolution_id")
        first = policy.decide(incoming)
        first.answer["resolution_id"] = "tampered"
        self.assertEqual(policy.decide(incoming).answer, {"resolution_id": "R-07"})


if __name__ == "__main__":
    unittest.main()
