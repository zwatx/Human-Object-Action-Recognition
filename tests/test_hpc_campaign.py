import copy
import hashlib
import importlib.metadata
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import hpc_campaign as campaign


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _report(
    seed,
    *,
    split="calibration",
    macro=0.50,
    f1=0.55,
    edit=70.0,
    target=0.40,
    background_fp=0.20,
):
    subjects = (
        campaign.CALIBRATION_SUBJECTS
        if split == "calibration"
        else campaign.WINNER_ONLY_SUBJECTS
    )
    return {
        "artifact_version": 1,
        "split": split,
        "seed": seed,
        "protected_final_opened": split in ("winner_only", "imported_selection"),
        "metrics": {
            "frame_accuracy": 0.60,
            "frame_macro_f1": macro,
            "f1_50": f1,
            "edit_score": edit,
            "background_false_positive_rate": background_fp,
            "short_action_recall": 0.30,
            "target_macro_f1": target,
            "per_class_f1": {str(value): target for value in campaign.TARGET_CLASS_IDS},
            "by_subject": {
                subject: {"target_macro_f1": target} for subject in subjects
            },
        },
    }


def _payload(root, stride, subjects=("P01", "P13", "P14", "P15", "P16")):
    root = Path(root)
    root.mkdir(parents=True)
    (root / "data_config.json").write_text(json.dumps({"window": 45, "stride": stride}))
    (root / "sequence_index.json").write_text(
        json.dumps(
            {
                "splits": {
                    "train": [
                        {
                            "recording": f"{subject}_R01",
                            "start": index,
                            "stop": index + 1,
                        }
                        for index, subject in enumerate(subjects)
                    ]
                }
            }
        )
    )
    files = [root / "data_config.json", root / "sequence_index.json"]
    (root / "payload_manifest.json").write_text(
        json.dumps(
            {
                "artifact_version": 1,
                "files": [
                    {
                        "path": path.name,
                        "bytes": path.stat().st_size,
                        "sha256": _sha(path),
                    }
                    for path in files
                ],
            }
        )
    )
    return root


class CampaignMatrixTests(unittest.TestCase):
    def test_default_hpc_paths_use_registered_lustre_layout(self):
        paths = campaign.default_hpc_paths(Path("/home/zach"), Path("/scratch/fangao"))
        self.assertEqual(paths["root"], Path("/home/zach/har_hpc/campaign"))
        self.assertEqual(paths["baseline_dir"], Path("/home/zach/har_hpc/reference"))
        self.assertEqual(
            paths["data"][10], Path("/scratch/fangao/har/campaign_stride10")
        )
        self.assertEqual(
            paths["data"][5], Path("/scratch/fangao/har/campaign_stride5")
        )

    def test_registered_matrix_has_six_endpoints_and_36_temporal_runs(self):
        self.assertEqual(len(campaign.endpoint_runs()), 6)
        self.assertEqual(len(campaign.recipes()), 12)
        self.assertEqual(len(campaign.temporal_runs()), 36)
        self.assertEqual(len({run.key for run in campaign.temporal_runs()}), 36)

    def test_180_frame_memory_scales_by_cadence(self):
        self.assertEqual(campaign.memory_updates(10), 18)
        self.assertEqual(campaign.memory_updates(5), 36)
        with self.assertRaisesRegex(campaign.CampaignError, "unsupported"):
            campaign.memory_updates(15)

    def test_cuda_build_must_contain_native_kernel_for_every_device(self):
        self.assertEqual(
            campaign.unsupported_cuda_capabilities([[12, 0]], ["sm_90"]),
            [[12, 0]],
        )
        self.assertEqual(
            campaign.unsupported_cuda_capabilities(
                [[12, 0], [9, 0]], ["sm_120", "sm_90"]
            ),
            [],
        )

    def test_temporal_command_carries_registered_training_contract(self):
        run = campaign.TemporalRun(campaign.Recipe(5, 1.5, 0.1), 2)
        command = campaign.temporal_command(Path("/emb"), Path("/out"), run)
        joined = " ".join(command)
        self.assertIn("--target-class-ids 2 3 8 9", joined)
        self.assertIn("--target-weight 1.5", joined)
        self.assertIn("--consistency-weight 0.1", joined)
        self.assertIn("--min-epochs 15", joined)
        self.assertIn("--early-stopping-patience 10", joined)
        self.assertIn("--device cuda", joined)


class PayloadTests(unittest.TestCase):
    def test_payload_hashes_and_allows_only_winner_only_not_closed_subjects(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = _payload(Path(temporary) / "data", 10)
            result = campaign.validate_payload(payload, 10)
            self.assertIn("P15", result["subjects"])
            (payload / "data_config.json").write_text("drift")
            with self.assertRaisesRegex(campaign.CampaignError, "drifted"):
                campaign.validate_payload(payload, 10)

    def test_payload_rejects_completely_closed_subject(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = _payload(Path(temporary) / "data", 5, subjects=("P01", "P02"))
            with self.assertRaisesRegex(campaign.CampaignError, "closed subjects: P02"):
                campaign.validate_payload(payload, 5)

    def test_payload_rejects_manifest_path_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = _payload(root / "data", 10)
            manifest = json.loads((payload / "payload_manifest.json").read_text())
            manifest["files"][0]["path"] = "../outside.json"
            (payload / "payload_manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(campaign.CampaignError, "escapes"):
                campaign.validate_payload(payload, 10)

    def test_payload_rejects_unlisted_file(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = _payload(Path(temporary) / "data", 10)
            (payload / "unlisted.bin").write_bytes(b"drift")
            with self.assertRaisesRegex(campaign.CampaignError, "manifest coverage"):
                campaign.validate_payload(payload, 10)

    def test_redacted_protected_final_split_must_be_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload = _payload(Path(temporary) / "data", 10)
            index_path = payload / "sequence_index.json"
            index = json.loads(index_path.read_text())
            index["protected_final_redacted"] = True
            index["splits"]["val"] = [{"recording": "P02_R01"}]
            index_path.write_text(json.dumps(index))
            manifest_path = payload / "payload_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            record = next(row for row in manifest["files"] if row["path"] == index_path.name)
            record["bytes"] = index_path.stat().st_size
            record["sha256"] = _sha(index_path)
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(campaign.CampaignError, "must be empty"):
                campaign.validate_payload(payload, 10)


class ScreeningTests(unittest.TestCase):
    def setUp(self):
        self.baseline_reports = [_report(seed) for seed in campaign.SEEDS]

    def test_metric_report_rejects_non_calibration_subject(self):
        report = _report(0)
        report["metrics"]["by_subject"]["P15"] = {"target_macro_f1": 1.0}
        with self.assertRaisesRegex(campaign.CampaignError, "only P13 and P14"):
            campaign.validate_metric_report(report, split="calibration", seed=0)

    def test_eligibility_enforces_every_registered_safety_floor(self):
        baseline = campaign.mean_metrics(self.baseline_reports)
        candidate = copy.deepcopy(baseline)
        candidate["frame_macro_f1"] -= 0.01
        candidate["edit_score"] -= 1.0
        candidate["background_false_positive_rate"] += 0.02
        self.assertTrue(campaign.eligibility(candidate, baseline)["passed"])
        candidate["by_subject"]["P14"]["target_macro_f1"] -= 0.001
        gate = campaign.eligibility(candidate, baseline)
        self.assertFalse(gate["passed"])
        self.assertFalse(gate["checks"]["P14_target_macro_f1_nonnegative_delta"])

    def test_ranking_prefers_target_then_cost_weight_and_zero_consistency(self):
        metrics = campaign.mean_metrics(self.baseline_reports)
        ordered = sorted(
            [
                campaign.Recipe(5, 1.0, 0.0),
                campaign.Recipe(10, 1.5, 0.0),
                campaign.Recipe(10, 1.0, 0.1),
                campaign.Recipe(10, 1.0, 0.0),
            ],
            key=lambda recipe: campaign.rank_key(recipe, metrics),
        )
        self.assertEqual(ordered[0], campaign.Recipe(10, 1.0, 0.0))

    def test_screen_is_deterministic_and_freezes_one_recipe(self):
        candidate_reports = {
            recipe.key: [_report(seed) for seed in campaign.SEEDS]
            for recipe in campaign.recipes()
        }
        winner = campaign.Recipe(5, 2.0, 0.1)
        candidate_reports[winner.key] = [
            _report(seed, target=0.60, f1=0.60) for seed in campaign.SEEDS
        ]
        result = campaign.screen_reports(self.baseline_reports, candidate_reports)
        self.assertEqual(result["winner"]["recipe_key"], winner.key)
        self.assertEqual(result["decision"], "freeze_winner")
        self.assertFalse(result["protected_final_opened"])

    def test_screen_stops_without_any_eligible_arm(self):
        candidates = {
            recipe.key: [
                _report(seed, macro=0.30, f1=0.30, edit=50.0)
                for seed in campaign.SEEDS
            ]
            for recipe in campaign.recipes()
        }
        result = campaign.screen_reports(self.baseline_reports, candidates)
        self.assertIsNone(result["winner"])
        self.assertEqual(result["decision"], "stop_no_eligible_arm")

    def test_promotion_enforces_global_target_class_and_subject_gates(self):
        baseline = campaign.mean_metrics(
            [_report(seed, split="imported_selection") for seed in campaign.SEEDS]
        )
        candidate = copy.deepcopy(baseline)
        candidate["frame_macro_f1"] += 0.05
        candidate["f1_50"] += 0.04
        candidate["frame_accuracy"] += 0.03
        candidate["target_macro_f1"] += 0.03
        self.assertTrue(campaign.promotion(candidate, baseline)["passed"])
        candidate["per_class_f1"]["8"] -= 0.001
        self.assertFalse(campaign.promotion(candidate, baseline)["passed"])


class EvidenceStateTests(unittest.TestCase):
    def test_cpu_fixture_runs_full_matrix_resumes_and_collects_without_claiming_science(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Path(temporary)
            repository = fixture / "repo"
            repository.mkdir()
            (repository / "requirements.txt").write_text(
                f"numpy=={importlib.metadata.version('numpy')}\n"
            )
            data = {
                10: _payload(fixture / "data10", 10),
                5: _payload(fixture / "data5", 5),
            }
            baseline = fixture / "baseline"
            baseline.mkdir()
            for seed in campaign.SEEDS:
                (baseline / f"seed{seed}.json").write_text(json.dumps(_report(seed)))
                (baseline / f"selection_seed{seed}.json").write_text(
                    json.dumps(_report(seed, split="imported_selection"))
                )
            root = fixture / "run"
            with patch.object(campaign.shutil, "disk_usage") as disk_usage:
                disk_usage.return_value = type("Usage", (), {"free": 2 * 1024**3})()
                campaign.preflight(
                    root,
                    repository,
                    data,
                    baseline,
                    min_free_gb=1,
                    allow_cpu=True,
                )

            executions = []

            def fake_job(command, outputs, receipt, _repo, **_kwargs):
                if receipt.is_file():
                    campaign.validate_job_receipt(receipt, command, outputs)
                    return
                executions.append(tuple(command))
                for output in outputs:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    if output.name == "campaign_metrics.json":
                        split = command[command.index("--split") + 1]
                        seed = int(command[command.index("--seed") + 1])
                        report = (
                            _report(
                                seed,
                                split="winner_only",
                                macro=0.56,
                                f1=0.60,
                                target=0.45,
                            )
                            if split == "winner_only"
                            else _report(seed)
                        )
                        if split == "winner_only":
                            report["metrics"]["frame_accuracy"] = 0.64
                        output.write_text(json.dumps(report))
                    else:
                        output.write_text("fixture")
                campaign.write_once_json(
                    receipt,
                    {
                        "artifact_version": 1,
                        "command_sha256": campaign.canonical_sha256(list(command)),
                        "artifacts": campaign._artifact_records(outputs),
                    },
                )

            with patch.object(campaign, "run_job", side_effect=fake_job):
                first = campaign.screen(root, repository, data, baseline)
                count_after_first = len(executions)
                second = campaign.screen(root, repository, data, baseline)
                self.assertEqual(first, second)
                self.assertEqual(len(executions), count_after_first)
                campaign.freeze(root)
                campaign.evaluate(root, repository, data)
            collected = campaign.collect(root)
            self.assertEqual(count_after_first, 84)
            self.assertEqual(len(collected["winner_only"]), 3)
            self.assertTrue(collected["promotion"]["passed"])
            self.assertTrue(collected["complete"])

    def test_run_job_resumes_partial_state_but_receipts_the_base_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "result.json"
            state = root / "train_state.pt"
            state.write_text("partial")
            receipt = root / "receipt.json"
            command = ["trainer", "--epochs", "60"]

            def complete(execution_command, **_kwargs):
                self.assertEqual(
                    execution_command[-2:], ["--resume-state", str(state)]
                )
                output.write_text("complete")

            with patch.object(campaign.subprocess, "run", side_effect=complete) as run:
                campaign.run_job(
                    command,
                    [output],
                    receipt,
                    root,
                    resume_state=state,
                )
                campaign.run_job(
                    command,
                    [output],
                    receipt,
                    root,
                    resume_state=state,
                )
            run.assert_called_once()
            self.assertEqual(
                campaign.load_json(receipt)["command_sha256"],
                campaign.canonical_sha256(command),
            )

    def test_job_receipt_detects_command_and_artifact_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            artifact = root / "artifact.json"
            artifact.write_text("{}")
            receipt = root / "receipt.json"
            command = ["tool", "--arg", "one"]
            campaign.write_once_json(
                receipt,
                {
                    "artifact_version": 1,
                    "command_sha256": campaign.canonical_sha256(command),
                    "artifacts": campaign._artifact_records([artifact]),
                },
            )
            self.assertTrue(campaign.validate_job_receipt(receipt, command, [artifact]))
            with self.assertRaisesRegex(campaign.CampaignError, "command drifted"):
                campaign.validate_job_receipt(receipt, ["different"], [artifact])
            artifact.write_text("changed")
            with self.assertRaisesRegex(campaign.CampaignError, "artifacts drifted"):
                campaign.validate_job_receipt(receipt, command, [artifact])

    def test_freeze_is_immutable_and_authorizes_exactly_one_recipe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign.write_once_json(
                root / "preflight_receipt.json",
                {
                    "matrix": {"temporal_runs": 36},
                    "protected_final": {"winner_only_claimed": False},
                },
            )
            baseline = [_report(seed) for seed in campaign.SEEDS]
            candidates = {
                recipe.key: [_report(seed) for seed in campaign.SEEDS]
                for recipe in campaign.recipes()
            }
            screen = campaign.screen_reports(baseline, candidates)
            campaign.write_once_json(
                root / "screen_results.json",
                screen,
            )
            with patch.object(
                campaign, "recompute_screen_from_evidence", return_value=screen
            ):
                frozen = campaign.freeze(root)
                self.assertEqual(campaign.freeze(root), frozen)
            self.assertEqual(frozen["recipe_key"], screen["winner"]["recipe_key"])
            self.assertEqual(frozen["allowed_evaluations_per_seed"], 1)

    def test_evaluate_refuses_to_claim_before_authorized_freeze(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign.write_once_json(
                root / "preflight_receipt.json",
                {
                    "matrix": {"temporal_runs": 36},
                    "protected_final": {"winner_only_claimed": False},
                },
            )
            baseline = [_report(seed) for seed in campaign.SEEDS]
            candidates = {
                recipe.key: [
                    _report(seed, macro=0.1, f1=0.1, edit=1.0)
                    for seed in campaign.SEEDS
                ]
                for recipe in campaign.recipes()
            }
            screen = campaign.screen_reports(baseline, candidates)
            campaign.write_once_json(
                root / "screen_results.json",
                screen,
            )
            with patch.object(
                campaign, "recompute_screen_from_evidence", return_value=screen
            ):
                campaign.freeze(root)
                with self.assertRaisesRegex(campaign.CampaignError, "did not authorize"):
                    campaign.evaluate(root, root, {10: root, 5: root})
            self.assertFalse((root / "winner_only_access_claim.json").exists())

    def test_fabricated_freeze_cannot_create_winner_only_claim(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign.write_once_json(
                root / "winner_freeze.json",
                {
                    "artifact_version": 1,
                    "kind": "har_b40_campaign_freeze",
                    "protected_final_authorized": True,
                    "recipe": campaign.asdict(campaign.recipes()[0]),
                },
            )
            with self.assertRaisesRegex(campaign.CampaignError, "preflight"):
                campaign.evaluate(root, root, {10: root, 5: root})
            self.assertFalse((root / "winner_only_access_claim.json").exists())

    def test_freeze_recomputes_complete_screen_before_authorizing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign.write_once_json(
                root / "preflight_receipt.json",
                {
                    "matrix": {"temporal_runs": 36},
                    "protected_final": {"winner_only_claimed": False},
                },
            )
            baseline = [_report(seed) for seed in campaign.SEEDS]
            candidates = {
                recipe.key: [_report(seed) for seed in campaign.SEEDS]
                for recipe in campaign.recipes()
            }
            screen = campaign.screen_reports(baseline, candidates)
            screen["winner"] = {"recipe_key": "forged"}
            campaign.write_once_json(root / "screen_results.json", screen)
            valid_screen = campaign.screen_reports(baseline, candidates)
            with patch.object(
                campaign, "recompute_screen_from_evidence", return_value=valid_screen
            ):
                with self.assertRaisesRegex(campaign.CampaignError, "winner or decision"):
                    campaign.freeze(root)
            self.assertFalse((root / "winner_freeze.json").exists())

    def test_freeze_rejects_internally_consistent_but_unbound_screen(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            campaign.write_once_json(
                root / "preflight_receipt.json",
                {
                    "matrix": {"temporal_runs": 36},
                    "protected_final": {"winner_only_claimed": False},
                },
            )
            baseline = [_report(seed) for seed in campaign.SEEDS]
            actual_candidates = {
                recipe.key: [_report(seed) for seed in campaign.SEEDS]
                for recipe in campaign.recipes()
            }
            forged_candidates = copy.deepcopy(actual_candidates)
            forged_recipe = campaign.recipes()[-1]
            forged_candidates[forged_recipe.key] = [
                _report(seed, target=0.9, f1=0.9) for seed in campaign.SEEDS
            ]
            actual = campaign.screen_reports(baseline, actual_candidates)
            forged = campaign.screen_reports(baseline, forged_candidates)
            campaign.validate_screen_result(forged)
            campaign.write_once_json(root / "screen_results.json", forged)
            with patch.object(
                campaign, "recompute_screen_from_evidence", return_value=actual
            ):
                with self.assertRaisesRegex(campaign.CampaignError, "not bound"):
                    campaign.freeze(root)
            self.assertFalse((root / "winner_freeze.json").exists())

    def test_preflight_validates_cpu_fixture_and_exact_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = {
                10: _payload(root / "data10", 10),
                5: _payload(root / "data5", 5),
            }
            baseline = root / "baseline"
            baseline.mkdir()
            (root / "requirements.txt").write_text(
                f"numpy=={importlib.metadata.version('numpy')}\n"
            )
            for seed in campaign.SEEDS:
                (baseline / f"seed{seed}.json").write_text(json.dumps(_report(seed)))
                (baseline / f"selection_seed{seed}.json").write_text(
                    json.dumps(_report(seed, split="imported_selection"))
                )
            with patch.object(campaign.shutil, "disk_usage") as disk_usage:
                disk_usage.return_value = type("Usage", (), {"free": 2 * 1024**3})()
                receipt = campaign.preflight(
                    root / "run",
                    root,
                    data,
                    baseline,
                    min_free_gb=1,
                    allow_cpu=True,
                )
            self.assertEqual(receipt["matrix"]["endpoint_runs"], 6)
            self.assertEqual(receipt["matrix"]["temporal_runs"], 36)
            self.assertEqual(receipt["matrix"]["memory_updates"], {"10": 18, "5": 36})
            self.assertFalse(receipt["protected_final"]["winner_only_claimed"])

    def test_payload_mutation_after_preflight_breaks_evidence_chain(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = {
                10: _payload(root / "data10", 10),
                5: _payload(root / "data5", 5),
            }
            baseline = root / "baseline"
            baseline.mkdir()
            (root / "requirements.txt").write_text(
                f"numpy=={importlib.metadata.version('numpy')}\n"
            )
            for seed in campaign.SEEDS:
                (baseline / f"seed{seed}.json").write_text(json.dumps(_report(seed)))
                (baseline / f"selection_seed{seed}.json").write_text(
                    json.dumps(_report(seed, split="imported_selection"))
                )
            with patch.object(campaign.shutil, "disk_usage") as disk_usage:
                disk_usage.return_value = type("Usage", (), {"free": 2 * 1024**3})()
                receipt = campaign.preflight(
                    root / "run",
                    root,
                    data,
                    baseline,
                    min_free_gb=1,
                    allow_cpu=True,
                )
            (data[10] / "P02_extra.bin").write_bytes(b"closed-subject drift")
            with self.assertRaisesRegex(campaign.CampaignError, "manifest coverage"):
                campaign.validate_bound_payloads(receipt, data)

    def test_dependency_lock_rejects_version_drift(self):
        with tempfile.TemporaryDirectory() as temporary:
            lock = Path(temporary) / "requirements.txt"
            lock.write_text("numpy==0.0.0\n")
            with self.assertRaisesRegex(campaign.CampaignError, "version drift"):
                campaign.validate_dependency_lock(lock)


if __name__ == "__main__":
    unittest.main()
