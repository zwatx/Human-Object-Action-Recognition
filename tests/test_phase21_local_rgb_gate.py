import json
import tempfile
import unittest
from pathlib import Path

from check_phase21_local_rgb_gate import (
    ARMS,
    GateError,
    promotion_checks,
    sha256_file,
    summarize_audits,
    validate_claim,
    validate_common_contract,
    validate_receipt,
    validate_run_grid,
    validate_training_history,
)


def history_row(epoch, macro=0.4, class_loss=0.7):
    return {
        "epoch": epoch,
        "fit_loss": 1.0,
        "fit_class_loss": 0.7,
        "fit_boundary_loss": 0.3,
        "fit_accuracy": 0.5,
        "calibration_loss": 1.0,
        "calibration_class_loss": class_loss,
        "calibration_boundary_loss": 1.0 - class_loss,
        "calibration_accuracy": 0.5,
        "calibration_endpoint_macro_f1": macro,
        "seconds": 1.0,
    }


def counts(tp=10, fp=0, fn=0):
    return {"tp": tp, "fp": fp, "fn": fn}


def audit_fixture(f1=0.5, macro=0.4, edit=60.0, recording_counts=None, recalls=None):
    recordings = ("P15_R01", "P15_R02", "P16_R01", "P16_R02")
    recording_counts = recording_counts or {name: counts() for name in recordings}
    recalls = recalls or {2: 0.5, 3: 0.5, 4: 0.5, 5: 0.5, 8: 0.5, 9: 0.5}
    return {
        "metrics": {
            "deployed_decoded": {
                "f1_50": f1,
                "frame_macro_f1": macro,
                "edit_score": edit,
            },
            "per_class_segment_iou_50": [
                {
                    "class_id": class_id,
                    "tp": int(round(recall * 100)),
                    "fp": 0,
                    "fn": 100 - int(round(recall * 100)),
                }
                for class_id, recall in sorted(recalls.items())
            ],
        },
        "per_recording": [
            {"recording": name, "deployed": {"f1_counts": {"50": recording_counts[name]}}}
            for name in recordings
        ],
    }


def audit_grid(candidate_f1=0.51, history_f1=0.50):
    result = {}
    for arm in ARMS:
        for seed in (0, 1):
            f1 = candidate_f1 if arm == "ordered_grid_position" else 0.50
            if arm == "history_shuffle":
                f1 = history_f1
            recalls = {2: 0.53, 3: 0.53, 4: 0.53, 5: 0.53, 8: 0.50, 9: 0.50}
            if arm != "ordered_grid_position":
                recalls = {key: 0.50 for key in recalls}
            result[(arm, seed)] = audit_fixture(f1=f1, recalls=recalls)
    return result


class Phase21LocalRGBGateTest(unittest.TestCase):
    def test_threshold_boundaries_pass(self):
        comparisons = {}
        for baseline in ("ordered_cls", "history_shuffle"):
            comparisons[baseline] = {
                "f1_50": 0.010,
                "frame_macro_f1": -0.005,
                "edit_score": -1.0,
                "per_subject_pooled_f1_50_delta": {"P15": 0.0, "P16": 0.0},
                "per_recording_f1_50_delta": {
                    "P15_R01": 0.0,
                    "P15_R02": 0.0,
                    "P16_R01": 0.0,
                    "P16_R02": -0.1,
                },
            }
        comparisons["ordered_cls"]["family_unweighted_class_recall_iou_50_delta"] = {
            "2/3": 0.020,
            "4/5": 0.020,
            "8/9": 0.019,
        }
        self.assertTrue(all(promotion_checks({"comparisons": comparisons}).values()))

    def test_both_baselines_are_mandatory(self):
        summary = summarize_audits(audit_grid(candidate_f1=0.51, history_f1=0.52))
        checks = promotion_checks(summary)
        self.assertTrue(checks["f1_50_vs_ordered_cls_at_least_plus_0_010"])
        self.assertFalse(checks["f1_50_vs_history_shuffle_at_least_plus_0_010"])

    def test_missing_and_duplicate_run_grid_are_rejected(self):
        complete = [{"arm": arm, "seed": seed} for arm in ARMS for seed in (0, 1)]
        with self.assertRaisesRegex(GateError, "missing"):
            validate_run_grid(complete[:-1])
        with self.assertRaisesRegex(GateError, "duplicate"):
            validate_run_grid([*complete, complete[0]])

    def test_cross_run_provenance_tampering_is_rejected(self):
        values = {
            (arm, seed): {
                "common_contract": {
                    "input_hashes": {"train_labels_sha256": "a" * 64}
                }
            }
            for arm in ARMS
            for seed in (0, 1)
        }
        validate_common_contract(values)
        values[("history_shuffle", 1)]["common_contract"] = {
            "input_hashes": {"train_labels_sha256": "b" * 64}
        }
        with self.assertRaisesRegex(GateError, "provenance contract drifted"):
            validate_common_contract(values)

    def test_history_rejects_selection_keys_and_uses_first_best_tie(self):
        history = [history_row(epoch) for epoch in range(60)]
        history[4] = history_row(4, macro=0.6, class_loss=0.5)
        history[9] = history_row(9, macro=0.6, class_loss=0.5)
        config = {
            "epochs": 60,
            "checkpoint_metric": "calibration_endpoint_macro_f1",
            "checkpoint_tie_break": "earliest_epoch",
            "best_epoch": 4,
            "best_calibration_endpoint_macro_f1": 0.6,
        }
        validate_training_history(history, config, Path("run"))
        history[0]["selection_loss"] = 0.1
        with self.assertRaisesRegex(GateError, "non-fit/calibration"):
            validate_training_history(history, config, Path("run"))

    def test_subject_f1_is_pooled_from_counts(self):
        grid = audit_grid()
        candidate_counts = {
            "P15_R01": counts(tp=1),
            "P15_R02": counts(tp=0, fn=9),
            "P16_R01": counts(),
            "P16_R02": counts(),
        }
        baseline_counts = {
            "P15_R01": counts(tp=0, fn=1),
            "P15_R02": counts(tp=5, fn=4),
            "P16_R01": counts(),
            "P16_R02": counts(),
        }
        for seed in (0, 1):
            grid[("ordered_grid_position", seed)] = audit_fixture(
                f1=0.51,
                recording_counts=candidate_counts,
                recalls={2: .53, 3: .53, 4: .53, 5: .53, 8: .5, 9: .5},
            )
            grid[("ordered_cls", seed)] = audit_fixture(recording_counts=baseline_counts)
        delta = summarize_audits(grid)["comparisons"]["ordered_cls"][
            "per_subject_pooled_f1_50_delta"
        ]["P15"]
        self.assertLess(delta, 0.0)

    def test_missing_support_for_either_family_class_is_rejected(self):
        grid = audit_grid()
        grid[("ordered_cls", 0)]["metrics"]["per_class_segment_iou_50"][0].update(
            tp=0, fn=0
        )
        with self.assertRaisesRegex(GateError, "missing selection support for class"):
            summarize_audits(grid)

    def test_receipt_hash_and_inference_count_tampering_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = {
                name: root / name
                for name in ("report.json", "config.json", "prediction.npz", "audit.json")
            }
            for name, path in paths.items():
                path.write_text(name)
            report = {
                "arm": "ordered_cls",
                "seed": 0,
                "protocol": {
                    "selection_recordings": ["P15_R01", "P15_R02", "P16_R01", "P16_R02"]
                },
            }
            cache = {}
            receipt = {
                "artifact_version": 1,
                "arm": "ordered_cls",
                "seed": 0,
                "selection_inference_count": 1,
                "recordings": report["protocol"]["selection_recordings"],
                "updates": 3357,
                "run_config_sha256": sha256_file(paths["config.json"]),
                "report_sha256": sha256_file(paths["report.json"]),
                "prediction_sha256": sha256_file(paths["prediction.npz"]),
                "audit_sha256": sha256_file(paths["audit.json"]),
            }
            validate_receipt(
                paths["report.json"], report, paths["config.json"],
                paths["prediction.npz"], paths["audit.json"], receipt, cache
            )
            tampered = {**receipt, "selection_inference_count": 2}
            with self.assertRaisesRegex(GateError, "receipt drifted"):
                validate_receipt(
                    paths["report.json"], report, paths["config.json"],
                    paths["prediction.npz"], paths["audit.json"], tampered, cache
                )
            paths["prediction.npz"].write_text("changed")
            with self.assertRaisesRegex(GateError, "receipt drifted"):
                validate_receipt(
                    paths["report.json"], report, paths["config.json"],
                    paths["prediction.npz"], paths["audit.json"], receipt, {},
                )

    def test_persistent_claim_must_bind_the_only_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run, output = root / "run", root / "evaluation"
            run.mkdir()
            output.mkdir()
            config = run / "config.json"
            report = output / "selection_report.json"
            prediction = output / "selection_predictions.npz"
            receipt = output / "selection_evaluation_receipt.json"
            for path in (config, report, prediction, receipt):
                path.write_text(path.name)
            claim = {
                "artifact_version": 1,
                "status": "complete",
                "run_config_sha256": sha256_file(config),
                "output": str(output.resolve()),
                "selection_inference_count": 1,
                "receipt_sha256": sha256_file(receipt),
                "report_sha256": sha256_file(report),
                "prediction_sha256": sha256_file(prediction),
            }
            validate_claim(
                claim, run, output, config, report, prediction, receipt, {}
            )
            with self.assertRaisesRegex(GateError, "claim drifted"):
                validate_claim(
                    {**claim, "output": str(root / "second-evaluation")},
                    run, output, config, report, prediction, receipt, {},
                )


if __name__ == "__main__":
    unittest.main()
