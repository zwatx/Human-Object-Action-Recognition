#!/usr/bin/env python3
"""Matched refits of the historical result stacker on reused development subjects."""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import time
import tempfile
from pathlib import Path

import numpy as np
import scipy
import sklearn

import train_result_arbiter_single_reviewer as base

ROOT = Path(__file__).resolve().parents[1]
CONFIG_SHA256 = "a41381bb08e5bb6de72f6526a8bc58ac86a9f28525ee844a30e394f4f5eb1358"
CONDITIONS = {
    "full": ["strict", "full_context", "object"],
    "without_strict": ["full_context", "object"],
    "without_full_context": ["strict", "object"],
    "without_object": ["strict", "full_context"],
}


def verify_sources(root, config_path):
    if base.sha256_file(config_path) != CONFIG_SHA256:
        raise ValueError("ablation config hash mismatch; matrix must be frozen before execution")
    config = json.loads(Path(config_path).read_text())
    if config["conditions"] != CONDITIONS:
        raise ValueError("unexpected ablation matrix")
    protocol_path = root / config["base_protocol"]
    if base.sha256_file(protocol_path) != base.EXPECTED_PROTOCOL_SHA256:
        raise ValueError("legacy protocol hash mismatch")
    protocol = json.loads(protocol_path.read_text())
    excluded = config["excluded_legacy_authorization_only_inputs"]
    if set(excluded) != base.AUTHORIZATION_ONLY:
        raise ValueError("only legacy authorization-only bindings may be excluded")
    for name in excluded:
        if "prohibited_from_model_input" not in protocol["accepted_inputs"][name]["role"]:
            raise ValueError("excluded input was not authorization-only")
        del protocol["accepted_inputs"][name]
    # Reuse every numerical/model/manifest guard without claiming the absent
    # authorization-only files passed legacy one-shot protocol verification.
    with tempfile.TemporaryDirectory(prefix="har-ablation-input-check-") as directory:
        derived = Path(directory) / "derived_protocol.json"
        derived.write_bytes(base.canonical_json(protocol))
        protocol, paths = base.verify_protocol_and_inputs(
            root, derived, expected_protocol_sha256=base.sha256_file(derived)
        )
    for name, expected in config["reference_sha256"].items():
        if base.sha256_file(root / config[name]) != expected:
            raise ValueError(f"{name} reference hash mismatch")
    return config, protocol, paths


def features(data, rows, experts):
    """Slice the original feature contract, dropping every removed-expert column."""
    original = base.stacker_features(
        data["strict_logits"][rows], data["full_logits"][rows],
        data["strict"][rows], data["full"][rows], data["object"][rows],
        np.ones(len(rows), dtype=bool), True,
    )
    columns = []
    for column in range(original.shape[1]):
        expert = (
            "strict" if column < 14 or 28 <= column < 31 else
            "full_context" if column < 28 or 31 <= column < 34 else "object"
        )
        if expert in experts:
            columns.append(column)
    return original[:, columns]


def fit_direction(data, direction, config, protocol):
    """Train exclusively on the registered refit subject; never score held labels here."""
    fit, select, refit, held = base.directional_rows(data, direction)
    if set(refit) != set(fit) | set(select):
        raise ValueError("refit must equal fit plus selection rows")
    temperature = base.temperature_fit(
        data["full_raw_logits"][refit], data["label"][refit],
        protocol["full_context_calibration"]["bounds"],
    )
    calibrated = dict(data)
    calibrated["full_logits"] = (data["full_raw_logits"] / temperature).astype(np.float32)
    calibrated["full"] = base.softmax(calibrated["full_logits"])
    labels = data["label"][refit]
    weights = np.where(np.isin(labels, base.TARGET_IDS), config["candidate"]["target_weight"], 1.0)
    methods, models, converged = {}, {}, {}
    for name, experts in config["conditions"].items():
        model, success = base.fit_logistic(features(calibrated, refit, experts), labels, config["candidate"], weights)
        probabilities = np.zeros((len(held), base.CLASS_COUNT), dtype=np.float32)
        classes = model.named_steps["logistic"].classes_.astype(np.int64)
        probabilities[:, classes] = model.predict_proba(features(calibrated, held, experts)).astype(np.float32)
        methods[name], models[name], converged[name] = probabilities, model, success
    methods["strict_causal_skeleton"] = calibrated["strict"][held]
    methods["full_context_skeleton"] = calibrated["full"][held]
    methods["fixed_skeleton_average"] = (
        0.5 * calibrated["strict"][held] + 0.5 * calibrated["full"][held]
    ).astype(np.float32)
    return held, methods, models, {
        "direction": direction, "refit_temperature": temperature,
        "fit_rows": len(fit), "selection_rows": len(select), "refit_rows": len(refit),
        "held_rows": len(held), "converged": converged,
        "feature_counts": {name: features(calibrated, refit[:1], experts).shape[1] for name, experts in config["conditions"].items()},
    }


def run(root, config_path):
    root = Path(root)
    started = time.perf_counter()
    config, protocol, paths = verify_sources(root, config_path)
    output = root / config["output_directory"]
    if output.exists():
        raise FileExistsError("ablation output already exists; preserve completed outcomes")
    data = base.prepare_data(paths, protocol)
    reference = base.load_npz(root / config["reference_predictions"])
    reference_report = json.loads((root / config["reference_report"]).read_text())
    for key, data_key in (("label", "label"), ("subject", "subject"), ("recording", "recording"), ("causal_update_ordinal", "ordinal")):
        if not np.array_equal(reference[key], data[data_key]):
            raise ValueError(f"reference row alignment mismatch: {key}")
    output.mkdir(parents=True)
    (output / "frozen_config.json").write_bytes(Path(config_path).read_bytes())
    arrays = {key: data[key] for key in ("label", "subject", "recording", "ordinal", "phase_row")}
    folds, coverage = [], np.zeros(len(data["label"]), dtype=np.int64)
    for index, direction in enumerate(protocol["directions"]):
        held, methods, models, fold = fit_direction(data, direction, config, protocol)
        coverage[held] += 1
        historical = reference_report["folds"][index]["selected_candidate"]
        expected = dict(config["candidate"], object_use=historical["object_use"])
        if historical != expected:
            raise ValueError("historical recipe changed; reference reproduction invalid")
        source = "full" if historical["object_use"] else "without_object"
        methods["historical_selected_reproduced"] = methods[source]
        fold["historical_selected_source"] = source
        fold["reference_probabilities_bit_exact"] = bool(np.array_equal(
            methods[source], reference["selected_arbiter_probabilities"][held]
        ))
        fold["reference_max_abs_probability_error"] = float(np.max(np.abs(
            methods[source] - reference["selected_arbiter_probabilities"][held]
        )))
        fold["reference_predictions_exact"] = bool(np.array_equal(
            methods[source].argmax(1), reference["selected_arbiter_probabilities"][held].argmax(1)
        ))
        fold["metrics"] = {name: base.metric_set(data["label"][held], value) for name, value in methods.items()}
        for name, value in methods.items():
            key = f"{name}_probabilities"
            if key not in arrays:
                arrays[key] = np.empty((len(coverage), base.CLASS_COUNT), dtype=np.float32)
            arrays[key][held] = value
        with (output / f"fold_{index}_{direction['evaluation_subject']}.pkl").open("wb") as stream:
            pickle.dump({"models": models, "fold": fold, "config_sha256": CONFIG_SHA256}, stream, protocol=4)
        folds.append(fold)
        print(f"Completed {direction['evaluation_subject']}: {fold['converged']}", flush=True)
    if not np.all(coverage == 1):
        raise ValueError("every evaluation row must occur exactly once")
    methods = [key.removesuffix("_probabilities") for key in arrays if key.endswith("_probabilities")]
    pooled = {name: base.metric_set(arrays["label"], arrays[f"{name}_probabilities"]) for name in methods}
    report = {
        "schema": config["schema"], "config_sha256": CONFIG_SHA256,
        "base_protocol_sha256": base.EXPECTED_PROTOCOL_SHA256,
        "derived_input_verification_protocol_sha256": base.canonical_digest(protocol),
        "legacy_protocol_fully_verified": False,
        "authorization": config["authorization"],
        "excluded_legacy_authorization_only_inputs": config["excluded_legacy_authorization_only_inputs"],
        "recipe": config["candidate"], "conditions": config["conditions"],
        "evidence_limitations": config["limitations"], "protected_final_accessed": False,
        "external_performance_claimed": False, "new_hyperparameter_selection": False,
        "all_optimizers_converged": all(all(fold["converged"].values()) for fold in folds),
        "folds": folds, "pooled_metrics": pooled,
        "per_subject_metrics": {fold["direction"]["evaluation_subject"]: fold["metrics"] for fold in folds},
        "runtime_seconds": time.perf_counter() - started,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__},
    }
    base.deterministic_npz(output / "cross_subject_predictions.npz", arrays)
    (output / "report.json").write_bytes(base.canonical_json(report))
    lines = ["# Exploratory final-arbiter component ablation", "", config["recipe_rationale"], "", "All values below are percentages. Target classes: 2, 3, 8, 9.", ""]
    for group, metrics in [("Pooled", pooled), *report["per_subject_metrics"].items()]:
        lines.extend([f"## {group}", "", "| Condition | Target accuracy | Target macro-F1 | Overall accuracy | Overall macro-F1 |", "|---|---:|---:|---:|---:|"])
        for name, value in metrics.items():
            lines.append("| " + name + " | " + " | ".join(f"{100*value[key]:.2f}" for key in ("target_accuracy", "target_supported_macro_f1", "overall_accuracy", "overall_macro_f1")) + " |")
        lines.append("")
    lines.extend(["## Interpretation limits", "", config["authorization"], "", *[f"- {item}" for item in config["limitations"]], "", f"Runtime: {report['runtime_seconds']:.2f} seconds. All eight optimizers converged: {report['all_optimizers_converged']}.", "", "Historical prediction equality by fold: " + str({fold["direction"]["evaluation_subject"]: fold["reference_predictions_exact"] for fold in folds})])
    (output / "report.md").write_text("\n".join(lines) + "\n")
    manifest = {
        "config_sha256": CONFIG_SHA256,
        "script_sha256": base.sha256_file(Path(__file__)),
        "base_script_sha256": base.sha256_file(Path(base.__file__)),
        "outputs": {path.name: base.sha256_file(path) for path in sorted(output.iterdir())},
    }
    manifest["manifest_sha256"] = base.canonical_digest(manifest)
    (output / "manifest.json").write_bytes(base.canonical_json(manifest))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/arbiter_component_ablation_20260904.json")
    args = parser.parse_args()
    result = run(args.root, args.config)
    print(json.dumps({"runtime_seconds": result["runtime_seconds"], "all_optimizers_converged": result["all_optimizers_converged"]}))
