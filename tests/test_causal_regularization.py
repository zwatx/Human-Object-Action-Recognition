import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_causal_regularization as campaign
from build_backbone_ablation_cache import ALLOWED, FIT
from har.causal_seg import endpoint_targets, stable_segment_consistency_loss
from har.evidence import sha256_file
from train_causal_benchmark_heads import fit_head as legacy_fit_head


def write_json(path, value):
    path.write_text(json.dumps(value))


def make_fixture(root, *, change_calibration=False):
    """Build a tiny byte-bound payload on the real role manifest, with synthetic data."""
    parent_path = root / "parent.json"
    payload = root / "payload"
    reference = payload / "reference"
    embeddings, streams = root / "embeddings", root / "streams"
    for directory in (reference, embeddings, streams):
        directory.mkdir(parents=True)

    manifest_rows, source_receipts, labels = [], {}, []
    ends = np.arange(44, 105, 15)
    for name in ALLOWED:
        subject = name[:3]
        role = "fit" if subject in FIT else "evaluation"
        first, second = (3, 9) if change_calibration and role == "evaluation" else (2, 8)
        truth = np.repeat([-1, -1, -1, first, first, second, -1], 15).astype(np.int64)
        path = streams / f"{name}.npz"
        np.savez(path, recording=name, stride=15, gt=truth, ends=ends,
                 bvh_frame_time_seconds=1 / 120, bvh_decimation_step=4)
        manifest_rows.append({
            "recording": name, "subject": subject, "role": role, "start": len(labels),
            "stop": len(labels) + len(ends),
        })
        labels.extend(endpoint_targets(truth, ends, campaign.BACKGROUND)[0].tolist())
        source_receipts[name] = {
            "stream_sha256": sha256_file(path), "bvh_frame_time_seconds": 1 / 120,
            "bvh_decimation_step": 4, "updates": len(ends),
        }
    np.array(labels, dtype="<i4").tofile(reference / "labels.i32")
    label_hash = sha256_file(reference / "labels.i32")
    manifest_path = reference / "manifest.json"
    write_json(manifest_path, {
        "rows": len(labels), "class_count": campaign.CLASS_COUNT, "background_id": campaign.BACKGROUND,
        "recordings": manifest_rows, "provenance": {"source_receipts": source_receipts},
        "receipts": {"labels.i32": label_hash},
    })
    payload_receipt = payload / "payload_receipt.json"
    write_json(payload_receipt, {
        "files": {"reference/manifest.json": sha256_file(manifest_path), "reference/labels.i32": label_hash},
        "rows": len(labels), "recordings": list(ALLOWED), "protected_final_opened": False,
    })
    parent = campaign.read_json(campaign.ROOT / campaign.PARENT_PLAN)
    parent.update(epochs=1, hidden_dim=4, payload_receipt_sha256=sha256_file(payload_receipt))
    write_json(parent_path, parent)
    rng = np.random.default_rng(5)
    feature_hashes = {}
    for backbone in parent["backbones"]:
        features = rng.normal(size=(len(labels), campaign.FEATURE_DIM)).astype(np.float32)
        if change_calibration:
            features[manifest_rows[-3]["start"]:] = np.nan
        path = embeddings / f"embeddings_s{backbone}.npy"
        np.save(path, features, allow_pickle=False)
        feature_hashes[path.name] = sha256_file(path)
    receipt = embeddings / "receipt.json"
    write_json(receipt, {
        "payload_receipt_sha256": sha256_file(payload_receipt),
        "plan_sha256": sha256_file(parent_path), "embedding_sha256": feature_hashes,
        "protected_final_opened": False,
    })
    plan = campaign.read_json(campaign.ROOT / campaign.DEFAULT_PLAN)
    plan.update(parent_plan_sha256=sha256_file(parent_path),
                embedding_receipt_sha256=sha256_file(receipt), torch_threads=1)
    plan_path = root / "plan.json"
    write_json(plan_path, plan)
    return campaign.Experiment(plan_path, root / "output", parent_path=parent_path, payload=payload,
                               embeddings=embeddings, streams=streams)


class CausalRegularizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        previous_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        # The standalone CLI configures inter-op threads before work begins.
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.experiment = make_fixture(self.root / "reference")

    def prepared(self, fold=None):
        exp = self.experiment
        rows = exp._recordings(exp.fit)
        gradient, checkpoint, held = exp.splits(rows, fold)
        embedding = exp._embedding(0, exp.fit_stop)
        norm = campaign.normalization(embedding, gradient)
        memory = campaign.make_model(campaign.CONDITION, exp.parent, campaign.FEATURE_DIM,
                                     campaign.CLASS_COUNT).memory_updates
        train, weights = campaign.build_chunks(embedding, gradient, norm, memory)
        validate, _ = campaign.build_chunks(embedding, checkpoint, norm, memory)
        return (train, weights, validate, campaign.training_stats(gradient)), (gradient, checkpoint, held)

    def fit_and_lock(self, exp):
        with contextlib.redirect_stdout(io.StringIO()):
            exp.train("crossfit", None)
            exp.lock()
            exp.train("full", None)

    def test_baseline_matches_existing_fit_objective_and_selection(self):
        exp = self.experiment
        parent = {**exp.parent, "epochs": 3}
        inputs, split = self.prepared(0)
        state, report = campaign.fit_head(parent, exp.recipes["transition"], exp.plan["ema_decay"], 177, inputs)

        rows = exp._recordings(exp.fit)
        embedding = exp._embedding(0, exp.fit_stop)
        arrays = (embedding, None, campaign.stamps(rows)["labels"],
                  np.concatenate([row["boundary_targets"] for row in rows]))
        old_report, old_state, _ = legacy_fit_head(parent, campaign.CONDITION, 177, arrays, rows, split)
        torch.testing.assert_close(state["raw"], old_state, rtol=0, atol=0)
        self.assertEqual(report["selected"]["raw"]["epoch"], old_report["best_epoch"])
        for actual, historical in zip(report["history"], old_report["history"], strict=True):
            self.assertEqual(actual["checkpoint_loss"]["raw"], historical["checkpoint_loss"])
            self.assertEqual(actual["train_loss"], historical["train_loss"])

    def test_ema_update_and_independent_eval_mode_checkpoint_selection(self):
        model = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2)
        shadow = copy.deepcopy(model).requires_grad_(False).eval()
        with torch.no_grad():
            model.weight.fill_(12)
        campaign.update_ema(shadow, model, .99)
        torch.testing.assert_close(shadow.weight, torch.full_like(shadow.weight, 2.1))
        with torch.no_grad():
            model.weight.fill_(22.1)
        campaign.update_ema(shadow, model, .99)
        torch.testing.assert_close(shadow.weight, torch.full_like(shadow.weight, 2.3))
        self.assertIsNone(shadow.weight.grad)

        exp = self.experiment
        inputs, _ = self.prepared()
        losses = iter([2.0, 1.0, 1.0, 3.0, 3.0, 2.0])
        recorded = []
        original_batch_loss = campaign.batch_loss

        def observe(model, batch, positive_weight, consistency_weight=0.0):
            if model.training:
                self.assertEqual(consistency_weight, 0.15)
                return original_batch_loss(model, batch, positive_weight, consistency_weight)
            self.assertTrue(torch.is_inference_mode_enabled())
            self.assertEqual(consistency_weight, 0.0)
            self.assertTrue(all(param.requires_grad == (len(recorded) % 2 == 0) for param in model.parameters()))
            recorded.append(copy.deepcopy(model.state_dict()))
            return torch.tensor(next(losses))

        with patch.object(campaign, "batch_loss", side_effect=observe):
            states, report = campaign.fit_head({**exp.parent, "epochs": 3}, exp.recipes["stable"],
                                               exp.plan["ema_decay"], 177, inputs)
        self.assertEqual(report["selected"], {"raw": {"epoch": 1, "loss": 1.0}, "ema": {"epoch": 0, "loss": 1.0}})
        torch.testing.assert_close(states["raw"], recorded[2], rtol=0, atol=0)
        torch.testing.assert_close(states["ema"], recorded[1], rtol=0, atol=0)

    def test_uniform_recipe_changes_actual_replacement_draws(self):
        exp = self.experiment
        inputs, _ = self.prepared()
        train, weights, validate, stats = inputs
        # Duplicate valid chunks and inject a known 50/50 mix of stable and transition chunks.
        repeats = 6
        train = tuple(tensor.repeat((repeats,) + (1,) * (tensor.ndim - 1)) for tensor in train)
        weights = torch.ones_like(weights.repeat(repeats))
        weights[::2] = 2
        inputs = train, weights, validate, stats
        reports = {}
        for recipe in ("transition", "uniform"):
            _, reports[recipe] = campaign.fit_head(exp.parent, exp.recipes[recipe], exp.plan["ema_decay"], 177, inputs)
        for recipe, sampler in (("transition", weights), ("uniform", torch.ones_like(weights))):
            draw = torch.multinomial(sampler, len(weights), replacement=True, generator=torch.Generator().manual_seed(177))
            self.assertEqual(reports[recipe]["history"][0]["transition_chunks_drawn"], int((weights[draw] == 2).sum()))
        self.assertNotEqual(reports["transition"]["history"][0]["transition_chunks_drawn"],
                            reports["uniform"]["history"][0]["transition_chunks_drawn"])

    def test_consistency_excludes_transition_padding_and_recording_edges(self):
        exp = self.experiment
        embedding = np.zeros((8, 2), dtype=np.float32)
        rows = [
            {"start": 0, "stop": 4, "labels": np.array([2, 2, 2, 8]),
             "boundary_targets": np.array([0, 1, 0, 1], dtype=np.float32)},
            {"start": 4, "stop": 8, "labels": np.array([8, 8, 8, 8]),
             "boundary_targets": np.array([0, 1, 1, 1], dtype=np.float32)},
        ]
        norm = {"mean": np.zeros(2, dtype=np.float32), "scale": np.ones(2, dtype=np.float32)}
        (_, labels, boundaries, mask), _ = campaign.build_chunks(embedding, rows, norm, 12)
        self.assertEqual(mask[0].nonzero().flatten().tolist(), [0, 1, 2, 3])
        logits = torch.zeros((*labels.shape, 2), requires_grad=True)
        with torch.no_grad():
            logits[:, :, 0] = torch.arange(labels.shape[1])
            logits[1, 0, 0] = 40  # A discontinuity at the next recording's first update.
        result = stable_segment_consistency_loss(logits, labels, boundaries, mask)
        probabilities = logits[0, 1:3].softmax(-1)
        torch.testing.assert_close(result, (probabilities[1] - probabilities[0]).square().sum())
        result.backward()
        actual = torch.nonzero(logits.grad.abs().sum(-1)).tolist()
        self.assertEqual(actual, [[0, 1], [0, 2]])
        self.assertEqual(exp.plan["recipes"]["stable"]["consistency_weight"], .15)

    def test_fit_replays_and_independent_verification_detect_metric_or_prediction_drift(self):
        exp = self.experiment
        with self.assertRaisesRegex(ValueError, "lock.json"):
            exp.replay()
        self.fit_and_lock(exp)
        lock = campaign.read_json(exp.output / "lock.json")
        self.assertEqual(len(lock["crossfit_reports_sha256"]), 36)
        self.assertEqual(set(lock["fit_candidate_metrics"]), set(exp.order))
        for run in exp.require_runs("crossfit"):
            report = campaign.read_json(exp.output / run.path / "report.json")
            contract = report["contract"]
            held_subjects = set(contract["held_subjects"])
            for key in ("gradient_recordings", "checkpoint_recordings"):
                self.assertFalse({name[:3] for name in contract[key]} & held_subjects)
            self.assertEqual({name[:3] for name in contract["held_fit_recordings"]}, held_subjects)

        with contextlib.redirect_stdout(io.StringIO()):
            exp.replay()
            exp.verify()
        receipt = campaign.read_json(exp.output / "verification.json")
        self.assertEqual([receipt[k] for k in ("verified_full_fits", "verified_single_heads", "verified_ensembles")],
                         [27, 54, 6])

        report_path = exp.output / "replay/report.json"
        predictions_path = exp.output / "replay/predictions.npz"
        report = campaign.read_json(report_path)
        changed = copy.deepcopy(report)
        key = next(iter(changed["single_heads"]))
        changed["single_heads"][key]["by_subject"]["P13"]["global_macro_f1"] += 0.1
        write_json(report_path, changed)
        with self.assertRaises(AssertionError):
            exp.verify()
        self.assertEqual(len(report["ensembles"]["ensemble_transition_raw"]["members"]), 9)

        # Change a label prediction and rebind the archive digest to exercise semantic verification.
        with np.load(predictions_path, allow_pickle=False) as archive:
            values = dict(archive)
        values[key][0] = (values[key][0] + 1) % campaign.CLASS_COUNT
        np.savez_compressed(predictions_path, **values)
        report["artifacts"]["predictions.npz"] = sha256_file(predictions_path)
        write_json(report_path, report)
        with self.assertRaises(AssertionError):
            exp.verify()

    def test_calibration_mutation_cannot_change_training_outputs_or_fit_lead(self):
        exp = self.experiment
        mutated = make_fixture(self.root / "mutated", change_calibration=True)
        # With the expected source receipt changed, a NaN evaluation suffix still cannot reach fit math.
        self.fit_and_lock(exp)
        self.fit_and_lock(mutated)
        for lane in ("crossfit", "full"):
            for run in exp.require_runs(lane):
                former = exp.output / run.path
                latter = mutated.output / run.path
                one, other = (campaign.read_json(path / "report.json") for path in (former, latter))
                for key in ("history", "selected", "gradient_class_counts", "gradient_class_prior"):
                    self.assertEqual(one[key], other[key])
                for variant in campaign.VARIANTS:
                    left = torch.load(former / f"{variant}.pt", weights_only=True)
                    right = torch.load(latter / f"{variant}.pt", weights_only=True)
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
        former, latter = (campaign.read_json(item.output / "lock.json") for item in (exp, mutated))
        for key in ("lead", "fit_candidate_metrics", "pooled_fit_metrics_by_backbone",
                    "fit_breakdown_by_backbone", "fit_fold_accuracy_by_backbone"):
            self.assertEqual(former[key], latter[key])
        self.assertNotEqual(former["source_contract"], latter["source_contract"])

        # With the frozen receipts preserved, corrupting calibration targets is invisible to fit but blocks replay.
        (exp.streams / "P13_R02.npz").write_bytes(b"unreadable evaluation target")
        with contextlib.redirect_stdout(io.StringIO()):
            exp.train("crossfit", None)
            exp.train("full", None)
            exp.lock()
        self.assertEqual(campaign.read_json(exp.output / "lock.json"), former)
        with self.assertRaisesRegex(ValueError, "input receipt changed.*P13_R02"):
            exp.replay()

    def test_frozen_embedding_and_completed_fit_tampering_are_rejected(self):
        exp = self.experiment
        with contextlib.redirect_stdout(io.StringIO()):
            exp.train("crossfit", 0)
        run = next(exp.runs("crossfit", 0))[0]
        with (exp.output / run.path / "raw.pt").open("ab") as handle:
            handle.write(b"changed")
        with self.assertRaisesRegex(ValueError, "input receipt changed.*raw.pt"):
            exp.train("crossfit", 0)

        path = exp.embedding_paths[0]
        combined = np.load(path, allow_pickle=False, mmap_mode="r+")
        combined[exp.fit_stop, 0] += 100
        combined.flush()
        with self.assertRaisesRegex(ValueError, "input receipt changed.*embeddings_s0"):
            campaign.Experiment(self.root / "reference/plan.json", exp.output,
                                parent_path=self.root / "reference/parent.json", payload=exp.payload,
                                embeddings=path.parent, streams=exp.streams)

    def test_fit_lead_applies_all_gates_and_fixed_tie_order(self):
        exp = self.experiment
        metrics = dict.fromkeys(campaign.METRICS, .5)
        pooled = {arm: {"0": dict(metrics)} for arm in exp.order}
        folds = {arm: {"0": [.5] * 4} for arm in exp.order}
        for arm in ("uniform_raw", "transition_ema", "stable_raw", "stable_ema"):
            pooled[arm]["0"]["update_accuracy"] += .003
            folds[arm]["0"] = [.504, .504, .504, .499]
        pooled["stable_raw"]["0"]["background_fpr"] += .001
        folds["stable_ema"]["0"] = [.506, .506, .5, .5]
        lead, candidates = campaign.lead_selection(exp.plan, pooled, folds)
        self.assertEqual(lead, "uniform_raw")
        self.assertTrue(candidates["transition_ema"]["eligible"])
        self.assertFalse(candidates["stable_raw"]["eligible"])
        self.assertFalse(candidates["stable_ema"]["eligible"])
        pooled[lead]["0"]["target_onset_at_1s"] -= .021
        pooled["transition_ema"]["0"]["f1_at_50"] -= .011
        self.assertEqual(campaign.lead_selection(exp.plan, pooled, folds)[0], campaign.BASELINE)


if __name__ == "__main__":
    unittest.main()
