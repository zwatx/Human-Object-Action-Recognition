"""Generate the paper tables and their provenance from saved run reports.

Usage: PYTHONPATH=src .venv/bin/python scripts/make_paper_tables.py
"""

import hashlib
import json
import math
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "docs/paper/results_manifest.json"
TABLES_PATH = REPO_ROOT / "docs/paper/tables.md"
PROVENANCE_PATH = REPO_ROOT / "docs/paper/tables.provenance.json"
EVIDENCE_STATUSES = {"confirmatory", "validation_selected"}

MAIN_COLUMNS = [
    {"id": "top-1", "extractor": "report.val_accuracy", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "mAcc", "extractor": "mean(report.per_class[*].accuracy)", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "macro-F1", "extractor": "report.macro_f1", "reducer": "mean_population_std", "scale": 1.0},
    {"id": "verb recall", "extractor": "report.object_identity.pooled.verb_recall", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "obj-acc | verb", "extractor": "report.object_identity.pooled.object_acc_given_verb", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "same-verb conf.", "extractor": "report.object_identity.pooled.object_confusion_rate", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "cross-verb", "extractor": "report.object_identity.pooled.cross_verb_rate", "reducer": "mean_population_std", "scale": 100.0},
]
FAMILY_COLUMNS = [
    {"id": "n", "extractor": "report.object_identity[family].n", "reducer": "constant"},
    {"id": "baseline conf.", "extractor": "baseline.object_identity[family].object_confusion_rate", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "concat conf.", "extractor": "concat.object_identity[family].object_confusion_rate", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "factorized conf.", "extractor": "factorized.object_identity[family].object_confusion_rate", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "baseline obj-acc | verb", "extractor": "baseline.object_identity[family].object_acc_given_verb", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "concat obj-acc | verb", "extractor": "concat.object_identity[family].object_acc_given_verb", "reducer": "mean_population_std", "scale": 100.0},
    {"id": "factorized obj-acc | verb", "extractor": "factorized.object_identity[family].object_acc_given_verb", "reducer": "mean_population_std", "scale": 100.0},
]
MCNEMAR_COLUMNS = [
    {"id": "n", "extractor": "comparison.rows[test].n"},
    {"id": "rate A", "extractor": "comparison.rows[test].acc_a", "event_transform": "1 - value"},
    {"id": "rate B", "extractor": "comparison.rows[test].acc_b", "event_transform": "1 - value"},
    {"id": "b", "extractor": "comparison.rows[test].b"},
    {"id": "c", "extractor": "comparison.rows[test].c"},
    {"id": "p", "extractor": "comparison.rows[test].p_value"},
]
MCNEMAR_TEST_LABELS = {
    "pooled": "exact label (pooled clips)",
    "pooled_confusion_event": "same-verb confusion event",
    "pooled_cross_verb_event": "cross-verb event",
}


class ManifestError(ValueError):
    """The paper result manifest or one of its declared artifacts is invalid."""


def _require(condition, message):
    if not condition:
        raise ManifestError(message)


def _expect_keys(value, required, allowed, context):
    _require(isinstance(value, dict), f"{context} must be an object")
    missing = required - set(value)
    unknown = set(value) - allowed
    _require(not missing, f"{context} is missing fields: {sorted(missing)}")
    _require(not unknown, f"{context} has unknown fields: {sorted(unknown)}")


def _relative_path(value, context):
    _require(isinstance(value, str) and value, f"{context} must be a non-empty path")
    path = Path(value)
    _require(not path.is_absolute() and ".." not in path.parts, f"{context} must be repository-relative: {value}")
    return path


def _finite_number(value, context, *, rate=False):
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{context} must be numeric")
    number = float(value)
    _require(math.isfinite(number), f"{context} must be finite")
    if rate:
        _require(0.0 <= number <= 1.0, f"{context} must be in [0, 1], got {number}")
    return number


def _integer(value, context, *, minimum=0):
    _require(type(value) is int and value >= minimum, f"{context} must be an integer >= {minimum}")
    return value


def _load_json(path, context):
    _require(path.is_file(), f"{context} is missing: {path}")
    try:
        with path.open() as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{context} is not readable JSON: {path}: {exc}") from exc
    _require(isinstance(value, dict), f"{context} must contain a JSON object: {path}")
    return value


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_manifest_hash(manifest):
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _status_label(status):
    return status.replace("_", "-")


def _combined_status(statuses):
    return "validation_selected" if "validation_selected" in statuses else "confirmatory"


def _same_number(a, b, *, atol=1e-12):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=atol)


def _exact_binomial_p(b, c):
    total = b + c
    if total == 0:
        return 1.0
    tail = min(b, c)
    probability = sum(math.comb(total, k) for k in range(tail + 1)) / (2 ** total)
    return min(1.0, 2.0 * probability)


def load_manifest(path=MANIFEST_PATH):
    """Load a manifest without resolving any declared report paths."""
    return _load_json(Path(path), "paper results manifest")


def _validate_report(report, source_id, seed, dataset):
    context = f"source {source_id} seed {seed}"
    required = {"val_accuracy", "macro_f1", "per_class", "object_identity", "seed", "data"}
    _require(required <= set(report), f"{context} report is missing fields: {sorted(required - set(report))}")
    _require(report["seed"] == seed, f"{context} report seed is {report['seed']!r}, expected {seed}")
    _require(report["data"] == dataset["data"], f"{context} data is {report['data']!r}, expected {dataset['data']!r}")
    if "split" in report:
        _require(report["split"] == dataset["split"], f"{context} split is {report['split']!r}, expected {dataset['split']!r}")
    _finite_number(report["val_accuracy"], f"{context}.val_accuracy", rate=True)
    _finite_number(report["macro_f1"], f"{context}.macro_f1", rate=True)

    per_class = report["per_class"]
    _require(isinstance(per_class, list) and per_class, f"{context}.per_class must be a non-empty list")
    labels = []
    class_counts = []
    for index, row in enumerate(per_class):
        row_context = f"{context}.per_class[{index}]"
        _expect_keys(row, {"label", "n", "accuracy"}, set(row), row_context)
        _require(isinstance(row["label"], str) and row["label"], f"{row_context}.label must be non-empty")
        labels.append(row["label"])
        class_counts.append(_integer(row["n"], f"{row_context}.n"))
        _finite_number(row["accuracy"], f"{row_context}.accuracy", rate=True)
    _require(len(labels) == len(set(labels)), f"{context}.per_class has duplicate labels")
    val_n = sum(class_counts)
    _require(val_n == dataset["expected_val_n"], f"{context} validation n is {val_n}, expected {dataset['expected_val_n']}")

    identity = report["object_identity"]
    _require(isinstance(identity, dict) and "pooled" in identity, f"{context}.object_identity must contain pooled")
    identity_counts = {}
    identity_fields = {
        "n",
        "verb_recall",
        "object_acc_given_verb",
        "object_confusion_rate",
    }
    for family, row in identity.items():
        row_context = f"{context}.object_identity[{family!r}]"
        _require(isinstance(row, dict), f"{row_context} must be an object")
        required_fields = identity_fields | ({"cross_verb_rate"} if family == "pooled" else set())
        _require(required_fields <= set(row), f"{row_context} is missing fields: {sorted(required_fields - set(row))}")
        identity_counts[family] = _integer(row["n"], f"{row_context}.n")
        for metric in identity_fields - {"n"}:
            _finite_number(row[metric], f"{row_context}.{metric}", rate=True)
        if family == "pooled":
            _finite_number(row["cross_verb_rate"], f"{row_context}.cross_verb_rate", rate=True)
    _require(identity_counts["pooled"] <= val_n, f"{context}.object_identity.pooled.n exceeds validation n")
    return {
        "class_labels": tuple(labels),
        "class_counts": tuple(class_counts),
        "identity_families": tuple(identity),
        "identity_counts": identity_counts,
    }


def _validate_comparison(comparison_id, config, manifest, resolved, root):
    context = f"comparison {comparison_id}"
    fields = {"label", "path", "dataset", "run_a", "run_b", "required_rows", "evidence_status"}
    _expect_keys(config, fields, fields, context)
    _require(config["dataset"] in manifest["datasets"], f"{context} references unknown dataset {config['dataset']!r}")
    _require(config["evidence_status"] in EVIDENCE_STATUSES, f"{context} has invalid evidence_status {config['evidence_status']!r}")
    _require(isinstance(config["label"], str) and config["label"], f"{context}.label must be non-empty")

    endpoints = {}
    endpoint_statuses = []
    for endpoint in ("run_a", "run_b"):
        value = config[endpoint]
        _expect_keys(value, {"source", "seed"}, {"source", "seed"}, f"{context}.{endpoint}")
        source_id = value["source"]
        _require(source_id in resolved["sources"], f"{context}.{endpoint} references unknown source {source_id!r}")
        source = resolved["sources"][source_id]
        _require(source["config"]["dataset"] == config["dataset"], f"{context}.{endpoint} source uses a different dataset")
        seed = _integer(value["seed"], f"{context}.{endpoint}.seed")
        by_seed = {item["seed"]: item for item in source["reports"]}
        _require(seed in by_seed, f"{context}.{endpoint} seed {seed} is not in source {source_id}")
        endpoints[endpoint] = by_seed[seed]
        endpoint_statuses.append(source["config"]["evidence_status"])
    expected_status = _combined_status(endpoint_statuses)
    _require(config["evidence_status"] == expected_status, f"{context} evidence_status must be {expected_status!r} for its endpoints")

    required_rows = config["required_rows"]
    _require(isinstance(required_rows, list) and required_rows, f"{context}.required_rows must be non-empty")
    _require(len(required_rows) == len(set(required_rows)), f"{context}.required_rows contains duplicates")
    unknown_tests = set(required_rows) - set(MCNEMAR_TEST_LABELS)
    _require(not unknown_tests, f"{context}.required_rows has unknown table rows: {sorted(unknown_tests)}")

    relative_path = _relative_path(config["path"], f"{context}.path")
    path = root / relative_path
    data = _load_json(path, context)
    _require({"run_a", "run_b", "rows"} <= set(data), f"{context} artifact is missing run_a, run_b, or rows")
    for endpoint in ("run_a", "run_b"):
        expected_run = endpoints[endpoint]["relative_path"].parent.as_posix()
        actual_run = Path(data[endpoint]).as_posix()
        _require(actual_run == expected_run, f"{context}.{endpoint} is {actual_run!r}, expected registered source {expected_run!r}")

    rows = data["rows"]
    _require(isinstance(rows, list) and rows, f"{context}.rows must be a non-empty list")
    row_names = [row.get("name") for row in rows if isinstance(row, dict)]
    _require(len(row_names) == len(rows), f"{context}.rows must contain objects with names")
    _require(len(row_names) == len(set(row_names)), f"{context}.rows contains duplicate names")
    rows_by_name = {row["name"]: row for row in rows}
    missing_rows = [name for name in required_rows if name not in rows_by_name]
    _require(not missing_rows, f"{context} is missing required rows: {missing_rows}")
    _require("overall" in rows_by_name, f"{context} is missing integrity row 'overall'")

    dataset = manifest["datasets"][config["dataset"]]
    pooled_n = endpoints["run_a"]["report"]["object_identity"]["pooled"]["n"]
    for row_name, row in rows_by_name.items():
        row_context = f"{context}.rows[{row_name!r}]"
        required = {"name", "n", "acc_a", "acc_b", "b", "c", "p_value"}
        _require(required <= set(row), f"{row_context} is missing fields: {sorted(required - set(row))}")
        n = _integer(row["n"], f"{row_context}.n")
        b = _integer(row["b"], f"{row_context}.b")
        c = _integer(row["c"], f"{row_context}.c")
        _require(b + c <= n, f"{row_context} has b+c greater than n")
        _finite_number(row["acc_a"], f"{row_context}.acc_a", rate=True)
        _finite_number(row["acc_b"], f"{row_context}.acc_b", rate=True)
        p_value = _finite_number(row["p_value"], f"{row_context}.p_value", rate=True)
        expected_p = _exact_binomial_p(b, c)
        _require(_same_number(p_value, expected_p), f"{row_context}.p_value is {p_value}, expected exact-binomial {expected_p}")

    overall = rows_by_name["overall"]
    _require(overall["n"] == dataset["expected_val_n"], f"{context}.overall n is {overall['n']}, expected {dataset['expected_val_n']}")
    for endpoint, rate_key in (("run_a", "acc_a"), ("run_b", "acc_b")):
        expected = endpoints[endpoint]["report"]["val_accuracy"]
        _require(_same_number(overall[rate_key], expected), f"{context}.overall.{rate_key} does not match {endpoint} val_accuracy")

    for row_name in ("pooled", "pooled_confusion_event", "pooled_cross_verb_event"):
        if row_name in rows_by_name:
            _require(rows_by_name[row_name]["n"] == pooled_n, f"{context}.{row_name} n does not match pooled report n {pooled_n}")
    event_metrics = {
        "pooled_confusion_event": "object_confusion_rate",
        "pooled_cross_verb_event": "cross_verb_rate",
    }
    for row_name, metric in event_metrics.items():
        if row_name not in rows_by_name:
            continue
        row = rows_by_name[row_name]
        for endpoint, rate_key in (("run_a", "acc_a"), ("run_b", "acc_b")):
            expected = endpoints[endpoint]["report"]["object_identity"]["pooled"][metric]
            actual = 1.0 - row[rate_key]
            _require(_same_number(actual, expected), f"{context}.{row_name}.{rate_key} does not match {endpoint} {metric}")

    return {
        "config": config,
        "path": path,
        "relative_path": relative_path,
        "data": data,
        "rows": rows_by_name,
        "endpoints": endpoints,
    }


def validate_manifest(manifest, root=REPO_ROOT):
    """Validate the manifest and all declared artifacts, returning resolved data."""
    root = Path(root)
    top_fields = {"schema_version", "datasets", "seed_sets", "sources", "comparisons", "tables"}
    _expect_keys(manifest, top_fields, top_fields, "manifest")
    _require(manifest["schema_version"] == 1, "manifest.schema_version must be 1")

    datasets = manifest["datasets"]
    _require(isinstance(datasets, dict) and datasets, "manifest.datasets must be non-empty")
    dataset_fields = {"label", "split", "data", "expected_val_n"}
    for dataset_id, dataset in datasets.items():
        context = f"dataset {dataset_id}"
        _expect_keys(dataset, dataset_fields, dataset_fields, context)
        for key in ("label", "split", "data"):
            _require(isinstance(dataset[key], str) and dataset[key], f"{context}.{key} must be non-empty")
        _integer(dataset["expected_val_n"], f"{context}.expected_val_n", minimum=1)

    seed_sets = manifest["seed_sets"]
    _require(isinstance(seed_sets, dict) and seed_sets, "manifest.seed_sets must be non-empty")
    for seed_set_id, seeds in seed_sets.items():
        context = f"seed set {seed_set_id}"
        _require(isinstance(seeds, list) and seeds, f"{context} must be a non-empty list")
        for seed in seeds:
            _integer(seed, context)
        _require(len(seeds) == len(set(seeds)), f"{context} contains duplicates")

    sources = manifest["sources"]
    _require(isinstance(sources, dict) and sources, "manifest.sources must be non-empty")
    source_fields = {"kind", "dataset", "label", "report", "seed_set", "evidence_status", "evidence_record"}
    resolved = {"sources": {}, "comparisons": {}}
    dataset_fingerprints = {}
    for source_id, config in sources.items():
        context = f"source {source_id}"
        _expect_keys(config, source_fields, source_fields, context)
        _require(config["kind"] == "clip_report_set", f"{context}.kind must be 'clip_report_set' for Tables 1-3")
        _require(config["dataset"] in datasets, f"{context} references unknown dataset {config['dataset']!r}")
        _require(config["seed_set"] in seed_sets, f"{context} references unknown seed set {config['seed_set']!r}")
        _require(config["evidence_status"] in EVIDENCE_STATUSES, f"{context} has invalid evidence_status {config['evidence_status']!r}")
        _require(isinstance(config["label"], str) and config["label"], f"{context}.label must be non-empty")
        evidence_record = root / _relative_path(config["evidence_record"], f"{context}.evidence_record")
        _require(evidence_record.is_file(), f"{context}.evidence_record is missing: {evidence_record}")
        report_pattern = config["report"]
        _require(isinstance(report_pattern, str) and "{seed}" in report_pattern, f"{context}.report must contain '{{seed}}'")

        reports = []
        fingerprints = []
        for seed in seed_sets[config["seed_set"]]:
            try:
                relative_path = _relative_path(report_pattern.format(seed=seed), f"{context}.report")
            except (KeyError, ValueError) as exc:
                raise ManifestError(f"{context}.report cannot format seed {seed}: {exc}") from exc
            path = root / relative_path
            report = _load_json(path, f"{context} seed {seed} report")
            fingerprint = _validate_report(report, source_id, seed, datasets[config["dataset"]])
            reports.append({"seed": seed, "path": path, "relative_path": relative_path, "report": report})
            fingerprints.append(fingerprint)

        first = fingerprints[0]
        for seed, fingerprint in zip(seed_sets[config["seed_set"]][1:], fingerprints[1:]):
            _require(fingerprint == first, f"{context} seed {seed} class/family keys or counts differ from seed {seed_sets[config['seed_set']][0]}")
        dataset_id = config["dataset"]
        if dataset_id in dataset_fingerprints:
            _require(first == dataset_fingerprints[dataset_id], f"{context} class/family keys or counts differ from other {dataset_id} sources")
        else:
            dataset_fingerprints[dataset_id] = first
        resolved["sources"][source_id] = {"config": config, "reports": reports, "fingerprint": first}

    comparisons = manifest["comparisons"]
    _require(isinstance(comparisons, dict) and comparisons, "manifest.comparisons must be non-empty")
    for comparison_id, config in comparisons.items():
        resolved["comparisons"][comparison_id] = _validate_comparison(
            comparison_id, config, manifest, resolved, root
        )

    tables = manifest["tables"]
    _expect_keys(tables, {"main", "families", "mcnemar"}, {"main", "families", "mcnemar"}, "manifest.tables")
    _expect_keys(tables["main"], {"rows"}, {"rows"}, "manifest.tables.main")
    main_rows = tables["main"]["rows"]
    _require(isinstance(main_rows, list) and main_rows, "manifest.tables.main.rows must be non-empty")
    _require(len(main_rows) == len(set(main_rows)), "manifest.tables.main.rows contains duplicates")
    for source_id in main_rows:
        _require(source_id in resolved["sources"], f"main table references unknown source {source_id!r}")

    _expect_keys(tables["families"], {"groups"}, {"groups"}, "manifest.tables.families")
    groups = tables["families"]["groups"]
    _require(isinstance(groups, list) and groups, "manifest.tables.families.groups must be non-empty")
    group_ids = []
    group_fields = {"id", "dataset", "baseline", "concat", "factorized"}
    for group in groups:
        _expect_keys(group, group_fields, group_fields, "family table group")
        group_ids.append(group["id"])
        _require(group["dataset"] in datasets, f"family group {group['id']} references unknown dataset")
        for key in ("baseline", "concat", "factorized"):
            source_id = group[key]
            _require(source_id in resolved["sources"], f"family group {group['id']} references unknown source {source_id!r}")
            _require(resolved["sources"][source_id]["config"]["dataset"] == group["dataset"], f"family group {group['id']} source {source_id} uses a different dataset")
    _require(len(group_ids) == len(set(group_ids)), "family table group ids contain duplicates")

    _expect_keys(tables["mcnemar"], {"comparisons"}, {"comparisons"}, "manifest.tables.mcnemar")
    comparison_ids = tables["mcnemar"]["comparisons"]
    _require(isinstance(comparison_ids, list) and comparison_ids, "manifest.tables.mcnemar.comparisons must be non-empty")
    _require(len(comparison_ids) == len(set(comparison_ids)), "manifest.tables.mcnemar.comparisons contains duplicates")
    for comparison_id in comparison_ids:
        _require(comparison_id in resolved["comparisons"], f"McNemar table references unknown comparison {comparison_id!r}")
    return resolved


def _reports(resolved, source_id):
    return [item["report"] for item in resolved["sources"][source_id]["reports"]]


def _ms(values, scale=100.0, digits=1):
    values = np.asarray(values, dtype=float) * scale
    return f"{values.mean():.{digits}f} ± {values.std():.{digits}f}"


def _macc(report):
    return float(np.mean([row["accuracy"] for row in report["per_class"]]))


def _build_provenance(manifest, resolved):
    source_files = []
    for source_id, source in resolved["sources"].items():
        config = source["config"]
        dataset = manifest["datasets"][config["dataset"]]
        for item in source["reports"]:
            source_files.append({
                "kind": "clip_report",
                "source_id": source_id,
                "path": item["relative_path"].as_posix(),
                "sha256": _sha256(item["path"]),
                "dataset": config["dataset"],
                "split": dataset["split"],
                "seed": item["seed"],
                "evidence_status": config["evidence_status"],
            })
    for comparison_id, comparison in resolved["comparisons"].items():
        config = comparison["config"]
        source_files.append({
            "kind": "mcnemar_comparison",
            "comparison_id": comparison_id,
            "path": comparison["relative_path"].as_posix(),
            "sha256": _sha256(comparison["path"]),
            "dataset": config["dataset"],
            "split": manifest["datasets"][config["dataset"]]["split"],
            "seeds": [config["run_a"]["seed"], config["run_b"]["seed"]],
            "evidence_status": config["evidence_status"],
        })

    main_rows = []
    for source_id in manifest["tables"]["main"]["rows"]:
        config = resolved["sources"][source_id]["config"]
        main_rows.append({"row_id": source_id, "source_ids": [source_id], "evidence_status": config["evidence_status"]})

    family_rows = []
    for group in manifest["tables"]["families"]["groups"]:
        source_ids = [group["baseline"], group["concat"], group["factorized"]]
        statuses = {resolved["sources"][source_id]["config"]["evidence_status"] for source_id in source_ids}
        base = _reports(resolved, group["baseline"])[0]
        for family in (name for name in base["object_identity"] if name != "pooled"):
            family_rows.append({
                "row_id": f"{group['id']}:{family}",
                "source_ids": source_ids,
                "family": family,
                "evidence_status": _combined_status(statuses),
            })

    mcnemar_rows = []
    for comparison_id in manifest["tables"]["mcnemar"]["comparisons"]:
        config = resolved["comparisons"][comparison_id]["config"]
        for test in config["required_rows"]:
            mcnemar_rows.append({
                "row_id": f"{comparison_id}:{test}",
                "comparison_id": comparison_id,
                "test": test,
                "source_ids": [config["run_a"]["source"], config["run_b"]["source"]],
                "evidence_status": config["evidence_status"],
            })

    tables = {
        "main": {"columns": MAIN_COLUMNS, "rows": main_rows, "numeric_cell_count": len(MAIN_COLUMNS) * len(main_rows)},
        "families": {"columns": FAMILY_COLUMNS, "rows": family_rows, "numeric_cell_count": len(FAMILY_COLUMNS) * len(family_rows)},
        "mcnemar": {"columns": MCNEMAR_COLUMNS, "rows": mcnemar_rows, "numeric_cell_count": len(MCNEMAR_COLUMNS) * len(mcnemar_rows)},
    }
    return {
        "schema_version": 1,
        "generated_by": "scripts/make_paper_tables.py",
        "manifest": "docs/paper/results_manifest.json",
        "manifest_sha256": _canonical_manifest_hash(manifest),
        "source_files": source_files,
        "tables": tables,
    }


def render_tables(manifest, root=REPO_ROOT):
    """Validate and render the paper Markdown plus compositional provenance."""
    resolved = validate_manifest(manifest, root=root)
    out = [
        "# Results tables (generated)",
        "",
        "*Generated by `scripts/make_paper_tables.py` from `docs/paper/results_manifest.json` — do not edit numbers by hand.*",
        "*Evidence status is declared per row. Rates in %. `b`/`c` are discordant-pair counts; for the confusion-event test they are*",
        "*clips entering / leaving same-verb confusion.*",
        "",
        "## Table 1 — Main results (3 seeds, mean ± population std)",
        "",
        "| dataset | model | evidence | top-1 | mAcc | macro-F1 | verb recall | obj-acc \\| verb | same-verb conf. | cross-verb |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for source_id in manifest["tables"]["main"]["rows"]:
        source = resolved["sources"][source_id]
        config = source["config"]
        dataset = manifest["datasets"][config["dataset"]]
        reports = _reports(resolved, source_id)
        pooled = [report["object_identity"]["pooled"] for report in reports]
        out.append(
            f"| {dataset['label']} | {config['label']} | {_status_label(config['evidence_status'])} "
            f"| {_ms([report['val_accuracy'] for report in reports])} "
            f"| {_ms([_macc(report) for report in reports])} "
            f"| {_ms([report['macro_f1'] for report in reports], scale=1, digits=3)} "
            f"| {_ms([row['verb_recall'] for row in pooled])} "
            f"| {_ms([row['object_acc_given_verb'] for row in pooled])} "
            f"| {_ms([row['object_confusion_rate'] for row in pooled])} "
            f"| {_ms([row['cross_verb_rate'] for row in pooled])} |"
        )
    out.extend([
        "",
        "## Table 2 — Per verb-family same-verb object confusion (3 seeds, mean ± population std)",
        "",
        "| dataset | family | evidence | n | baseline conf. | concat conf. | factorized conf. | baseline obj-acc \\| verb | concat obj-acc \\| verb | factorized obj-acc \\| verb |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ])
    for group in manifest["tables"]["families"]["groups"]:
        base = _reports(resolved, group["baseline"])
        fusion = _reports(resolved, group["concat"])
        factorized = _reports(resolved, group["factorized"])
        source_ids = [group["baseline"], group["concat"], group["factorized"]]
        statuses = {resolved["sources"][source_id]["config"]["evidence_status"] for source_id in source_ids}
        status = _status_label(_combined_status(statuses))
        dataset = manifest["datasets"][group["dataset"]]
        for family in (name for name in base[0]["object_identity"] if name != "pooled"):
            b = [report["object_identity"][family] for report in base]
            f = [report["object_identity"][family] for report in fusion]
            c = [report["object_identity"][family] for report in factorized]
            out.append(
                f"| {dataset['label']} | {family} | {status} | {b[0]['n']} "
                f"| {_ms([row['object_confusion_rate'] for row in b])} "
                f"| {_ms([row['object_confusion_rate'] for row in f])} "
                f"| {_ms([row['object_confusion_rate'] for row in c])} "
                f"| {_ms([row['object_acc_given_verb'] for row in b])} "
                f"| {_ms([row['object_acc_given_verb'] for row in f])} "
                f"| {_ms([row['object_acc_given_verb'] for row in c])} |"
            )
    out.extend([
        "",
        "## Table 3 — Paired McNemar tests (seed-0 pairs, exact binomial)",
        "",
        "| comparison | test | evidence | n | rate A | rate B | b | c | p |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for comparison_id in manifest["tables"]["mcnemar"]["comparisons"]:
        comparison = resolved["comparisons"][comparison_id]
        config = comparison["config"]
        for test in config["required_rows"]:
            row = comparison["rows"][test]
            rate_a, rate_b = row["acc_a"], row["acc_b"]
            if test != "pooled":
                rate_a, rate_b = 1.0 - rate_a, 1.0 - rate_b
            out.append(
                f"| {config['label']} | {MCNEMAR_TEST_LABELS[test]} | {_status_label(config['evidence_status'])} "
                f"| {row['n']} | {100 * rate_a:.1f} | {100 * rate_b:.1f} "
                f"| {row['b']} | {row['c']} | {row['p_value']:.2g} |"
            )
    out.append("")
    return "\n".join(out) + "\n", _build_provenance(manifest, resolved)


def provenance_text(provenance):
    return json.dumps(provenance, indent=2, sort_keys=True) + "\n"


def main():
    manifest = load_manifest(MANIFEST_PATH)
    markdown, provenance = render_tables(manifest, root=REPO_ROOT)
    TABLES_PATH.write_text(markdown)
    PROVENANCE_PATH.write_text(provenance_text(provenance))
    print("wrote", TABLES_PATH.relative_to(REPO_ROOT))
    print("wrote", PROVENANCE_PATH.relative_to(REPO_ROOT))


if __name__ == "__main__":
    main()
