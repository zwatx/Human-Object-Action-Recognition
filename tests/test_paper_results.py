import copy
import json
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from check_paper_results import check_generated_outputs
from make_paper_tables import (
    ManifestError,
    load_manifest,
    provenance_text,
    render_tables,
)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def report(seed, data="data/demo"):
    return {
        "val_accuracy": 0.5,
        "macro_f1": 0.4,
        "per_class": [
            {"label": "action a", "n": 2, "accuracy": 0.5, "f1": 0.4},
            {"label": "action b", "n": 2, "accuracy": 0.5, "f1": 0.4},
        ],
        "object_identity": {
            "family": {
                "n": 4,
                "verb_recall": 0.8,
                "object_acc_given_verb": 0.75,
                "object_confusion_rate": 0.25,
            },
            "pooled": {
                "n": 4,
                "verb_recall": 0.8,
                "object_acc_given_verb": 0.75,
                "object_confusion_rate": 0.25,
                "cross_verb_rate": 0.1,
            },
        },
        "seed": seed,
        "data": data,
    }


def comparison():
    return {
        "run_a": "runs/base_s0",
        "run_b": "runs/concat_s0",
        "rows": [
            {"name": "overall", "n": 4, "acc_a": 0.5, "acc_b": 0.5, "b": 1, "c": 1, "p_value": 1.0},
            {"name": "pooled", "n": 4, "acc_a": 0.5, "acc_b": 0.5, "b": 1, "c": 1, "p_value": 1.0},
            {"name": "pooled_confusion_event", "n": 4, "acc_a": 0.75, "acc_b": 0.75, "b": 1, "c": 1, "p_value": 1.0},
            {"name": "pooled_cross_verb_event", "n": 4, "acc_a": 0.9, "acc_b": 0.9, "b": 1, "c": 1, "p_value": 1.0},
        ],
    }


def manifest():
    source = {
        "kind": "clip_report_set",
        "dataset": "demo",
        "report": None,
        "seed_set": "three_seed",
        "evidence_status": "confirmatory",
        "evidence_record": "docs/evidence.md",
    }
    sources = {}
    for source_id, label in (
        ("base", "baseline"),
        ("concat", "concat"),
        ("factorized", "factorized"),
    ):
        config = copy.deepcopy(source)
        config.update({"label": label, "report": f"runs/{source_id}_s{{seed}}/report.json"})
        sources[source_id] = config
    return {
        "schema_version": 1,
        "datasets": {
            "demo": {
                "label": "Demo",
                "split": "demo_split",
                "data": "data/demo",
                "expected_val_n": 4,
            }
        },
        "seed_sets": {"three_seed": [0, 1, 2]},
        "sources": sources,
        "comparisons": {
            "concat_vs_base": {
                "label": "concat vs baseline",
                "path": "runs/concat_vs_base.json",
                "dataset": "demo",
                "run_a": {"source": "base", "seed": 0},
                "run_b": {"source": "concat", "seed": 0},
                "required_rows": [
                    "pooled",
                    "pooled_confusion_event",
                    "pooled_cross_verb_event",
                ],
                "evidence_status": "confirmatory",
            }
        },
        "tables": {
            "main": {"rows": ["base", "concat", "factorized"]},
            "families": {
                "groups": [
                    {
                        "id": "demo",
                        "dataset": "demo",
                        "baseline": "base",
                        "concat": "concat",
                        "factorized": "factorized",
                    }
                ]
            },
            "mcnemar": {"comparisons": ["concat_vs_base"]},
        },
    }


@contextmanager
def paper_fixture():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "docs").mkdir()
        (root / "docs/evidence.md").write_text("evidence\n")
        for source_id in ("base", "concat", "factorized"):
            for seed in (0, 1, 2):
                write_json(root / f"runs/{source_id}_s{seed}/report.json", report(seed))
        write_json(root / "runs/concat_vs_base.json", comparison())
        manifest_path = root / "docs/paper/results_manifest.json"
        write_json(manifest_path, manifest())
        yield {
            "root": root,
            "manifest": manifest_path,
            "tables": root / "docs/paper/tables.md",
            "provenance": root / "docs/paper/tables.provenance.json",
        }


class PaperResultManifestTests(unittest.TestCase):
    def test_render_maps_every_numeric_cell(self):
        with paper_fixture() as fixture:
            markdown, provenance = render_tables(
                load_manifest(fixture["manifest"]), root=fixture["root"]
            )

        self.assertIn("| evidence |", markdown)
        self.assertNotIn("(final)", markdown)
        self.assertEqual(len(provenance["source_files"]), 10)
        self.assertEqual(
            sum(table["numeric_cell_count"] for table in provenance["tables"].values()),
            46,
        )

    def test_mcnemar_event_rows_render_event_rates(self):
        with paper_fixture() as fixture:
            path = fixture["root"] / "runs/concat_vs_base.json"
            value = json.loads(path.read_text())
            confusion = next(
                row
                for row in value["rows"]
                if row["name"] == "pooled_confusion_event"
            )
            confusion["acc_a"] = 0.8
            confusion["acc_b"] = 0.7
            write_json(path, value)
            for source_id, rate in (("base", 0.2), ("concat", 0.3)):
                report_path = fixture["root"] / f"runs/{source_id}_s0/report.json"
                report_value = json.loads(report_path.read_text())
                report_value["object_identity"]["pooled"][
                    "object_confusion_rate"
                ] = rate
                write_json(report_path, report_value)
            markdown, _ = render_tables(
                load_manifest(fixture["manifest"]), root=fixture["root"]
            )

        row = next(
            line
            for line in markdown.splitlines()
            if "same-verb confusion event" in line
        )
        self.assertIn("| 20.0 | 30.0 |", row)

    def test_required_mcnemar_row_is_not_silently_skipped(self):
        with paper_fixture() as fixture:
            path = fixture["root"] / "runs/concat_vs_base.json"
            value = json.loads(path.read_text())
            value["rows"] = [
                row for row in value["rows"]
                if row["name"] != "pooled_cross_verb_event"
            ]
            write_json(path, value)
            with self.assertRaisesRegex(
                ManifestError, "missing required rows.*pooled_cross_verb_event"
            ):
                render_tables(load_manifest(fixture["manifest"]), root=fixture["root"])

    def test_mcnemar_endpoints_match_registered_sources(self):
        for endpoint in ("run_a", "run_b"):
            with self.subTest(endpoint=endpoint), paper_fixture() as fixture:
                path = fixture["root"] / "runs/concat_vs_base.json"
                value = json.loads(path.read_text())
                value[endpoint] = "runs/not_the_registered_source"
                write_json(path, value)
                with self.assertRaisesRegex(
                    ManifestError, rf"{endpoint}.*expected registered source"
                ):
                    render_tables(load_manifest(fixture["manifest"]), root=fixture["root"])

    def test_mcnemar_overall_rates_match_endpoint_reports(self):
        with paper_fixture() as fixture:
            path = fixture["root"] / "runs/base_s0/report.json"
            value = json.loads(path.read_text())
            value["val_accuracy"] = 0.6
            write_json(path, value)
            with self.assertRaisesRegex(
                ManifestError, "overall.acc_a does not match run_a val_accuracy"
            ):
                render_tables(load_manifest(fixture["manifest"]), root=fixture["root"])

    def test_report_contract_rejects_invalid_source_mutations(self):
        mutations = {
            "seed": (lambda value: value.__setitem__("seed", 9), "report seed"),
            "data": (lambda value: value.__setitem__("data", "data/wrong"), "data is"),
            "split": (lambda value: value.__setitem__("split", "wrong"), "split is"),
            "nonfinite": (lambda value: value.__setitem__("val_accuracy", float("inf")), "must be finite"),
            "validation_n": (lambda value: value["per_class"][0].__setitem__("n", 3), "validation n is 5"),
        }
        for name, (mutate, error) in mutations.items():
            with self.subTest(name=name), paper_fixture() as fixture:
                path = fixture["root"] / "runs/base_s0/report.json"
                value = json.loads(path.read_text())
                mutate(value)
                write_json(path, value)
                with self.assertRaisesRegex(ManifestError, error):
                    render_tables(load_manifest(fixture["manifest"]), root=fixture["root"])

    def test_family_counts_match_across_sources_and_seeds(self):
        with paper_fixture() as fixture:
            path = fixture["root"] / "runs/factorized_s1/report.json"
            value = json.loads(path.read_text())
            value["object_identity"]["family"]["n"] = 3
            write_json(path, value)
            with self.assertRaisesRegex(
                ManifestError, "class/family keys or counts differ"
            ):
                render_tables(load_manifest(fixture["manifest"]), root=fixture["root"])

    def test_checker_rejects_generated_artifact_drift(self):
        with paper_fixture() as fixture:
            markdown, provenance = render_tables(
                load_manifest(fixture["manifest"]), root=fixture["root"]
            )
            fixture["tables"].parent.mkdir(parents=True, exist_ok=True)
            fixture["tables"].write_text(markdown)
            fixture["provenance"].write_text(provenance_text(provenance))
            errors, _ = check_generated_outputs(
                fixture["manifest"], fixture["tables"], fixture["provenance"], fixture["root"]
            )
            self.assertEqual(errors, [])

            fixture["tables"].write_text(markdown.replace("50.0 ± 0.0", "51.0 ± 0.0", 1))
            errors, _ = check_generated_outputs(
                fixture["manifest"], fixture["tables"], fixture["provenance"], fixture["root"]
            )
            self.assertRegex(errors[0], "stale: .*tables.md")

            fixture["tables"].write_text(markdown)
            altered = copy.deepcopy(provenance)
            altered["source_files"][0]["sha256"] = "0" * 64
            fixture["provenance"].write_text(provenance_text(altered))
            errors, _ = check_generated_outputs(
                fixture["manifest"], fixture["tables"], fixture["provenance"], fixture["root"]
            )
            self.assertRegex(errors[0], "stale: .*tables.provenance.json")


if __name__ == "__main__":
    unittest.main()
