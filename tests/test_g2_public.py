import copy
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from har import g2_public
from tests.local_evidence import require_local_evidence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG = json.loads(
    (REPOSITORY_ROOT / "configs" / "g2_public_v2.json").read_text()
)
V1_CONFIG_PATH = REPOSITORY_ROOT / "configs" / "g2_public_v1.json"
V1_CONFIG_SHA256 = "3ba1649aa701535761d0721db4e8e88f941a3cbe8a19c6eff0c4b803c944535e"
# Fetch receipts and selection claims are local-only; tests replaying them skip on a fresh clone.
SOURCE_CONTRACT_EVIDENCE = (
    "configs/g2_public_v1.json",
    "docs/model_recovery/g2_public_source_contract_v2.json",
    "outputs/g2_public_v1.selection-claim.json",
    "outputs/g2_public_v1/private/selection_bundle_complete.json",
    "g2-public-fetch-render.status",
    "g2-public-fetch-render.exit",
    "g2-public-fetch-render.finished",
    "g2-public-fetch-render.log",
    *[
        f"review_inputs/g2_public_source_contract_v2/{recording}.json"
        for recording in g2_public.RECORDINGS
    ],
)


class G2PublicTests(unittest.TestCase):
    def _write_json(self, path: Path, value) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(g2_public.canonical_json(value))

    def _copy_source_contract_evidence(self, repository_root: Path) -> None:
        require_local_evidence(self, *SOURCE_CONTRACT_EVIDENCE)
        for relative in SOURCE_CONTRACT_EVIDENCE:
            destination = repository_root / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((REPOSITORY_ROOT / relative).read_bytes())

    def _source_fixture(self, root: Path) -> dict[str, Path]:
        repository_root = root / "repository"
        self._copy_source_contract_evidence(repository_root)
        helper_path = repository_root / "scripts" / "fetch_inhard_rgb.py"
        helper_path.parent.mkdir(parents=True)
        helper_path.write_text(
            "from pathlib import Path\n"
            "RECORD = 'https://zenodo.org/records/4003541/files'\n"
            "STEM = '01-InHARD.7z'\n"
            "ARCHIVE_DIR = Path('.')\n"
            "def vol_name(index): return f'01-InHARD.7z.{index:03d}'\n"
            "def ensure_skeleton(): return None\n"
            "def locate_target(target): return (len(target), 50)\n"
            "def fetch_pack_range(start, length): return None\n"
        )
        labels = {
            2: "Take screwdriver",
            3: "Put down screwdriver",
            8: "Take component",
            9: "Put down component",
        }
        classes = [
            {"id": class_id, "label": label, "meta_num": class_id + 2}
            for class_id, label in labels.items()
        ]
        recordings = []
        csv_row = 0
        for recording in (
            "P15_R01",
            "P15_R02",
            "P16_R01",
            "P16_R02",
        ):
            segments = []
            frame = 100
            for class_id, label in labels.items():
                for _ in range(12):
                    segments.append(
                        {
                            "class_id": class_id,
                            "start": frame,
                            "end": frame + 19,
                            "duration_frames": 20,
                            "label": label,
                            "csv_row": csv_row,
                            "bvh_start": frame * 4,
                            "bvh_end": (frame + 20) * 4 - 1,
                        }
                    )
                    csv_row += 1
                    frame += 120
            recordings.append(
                {
                    "recording": recording,
                    "start": 0,
                    "stop": 1,
                    "stream": f"streams/{recording}.npz",
                    "frames": BASE_CONFIG["selection_sequence_frame_counts"][
                        recording
                    ],
                    "updates": 1,
                    "segments": segments,
                }
            )
        sequence_index = {
            "artifact_version": 1,
            "splits": {"train": recordings},
        }
        influence = {
            f"held_{subject}": {
                expert: {
                    "gradient_fit_subjects": ["P01", "P02"],
                    "checkpoint_selection_subjects": ["P13"],
                    "calibration_subjects": ["P14"],
                }
                for expert in ("skeleton", "object")
            }
            for subject in ("P15", "P16")
        }
        oof = {
            "scientific_provenance_eligible": True,
            "merger_training_justified": False,
            "protected_final_included": False,
            "expert_influence_subjects_by_fold": influence,
        }
        paths = {
            "sequence": root / "inputs" / "sequence_index.json",
            "classes": root / "inputs" / "classes.json",
            "oof": root / "inputs" / "clean_oof_manifest.json",
            "config": root / "inputs" / "g2_public_config.json",
            "bundle": root / "bundle",
            "sources": root / "sources",
            "repository_root": repository_root,
            "helper": helper_path,
        }
        self._write_json(paths["sequence"], sequence_index)
        self._write_json(paths["classes"], classes)
        self._write_json(paths["oof"], oof)
        config = copy.deepcopy(BASE_CONFIG)
        config["fetch_helper_sha256"] = g2_public.sha256_file(helper_path)
        config["source_sha256"] = {
            "sequence_index.json": g2_public.sha256_file(paths["sequence"]),
            "classes.json": g2_public.sha256_file(paths["classes"]),
            "clean_oof_manifest.json": g2_public.sha256_file(paths["oof"]),
        }
        self._write_json(paths["config"], config)
        return paths

    def _generate(self, root: Path) -> dict[str, Path]:
        paths = self._source_fixture(root)
        g2_public.generate_selection(
            paths["sequence"],
            paths["classes"],
            paths["oof"],
            paths["config"],
            paths["bundle"],
            repository_root=paths["repository_root"],
        )
        return paths

    def _validate_selection(self, paths: dict[str, Path]) -> dict:
        return g2_public.validate_selection_bundle(
            paths["bundle"],
            paths["sequence"],
            paths["classes"],
            paths["oof"],
            paths["config"],
            repository_root=paths["repository_root"],
        )

    def _synthetic_probe_payload(
        self, frames: int, tag: str = "media", **overrides
    ) -> dict:
        frame_sha256s = overrides.pop(
            "frame_sha256s",
            [
                hashlib.sha256(f"{tag}:{index}".encode()).hexdigest()
                for index in range(frames)
            ],
        )
        probe = {
            "method": "synthetic_test_probe_v2",
            "video_stream_count": 1,
            "width": 1280,
            "height": 720,
            "pixel_format": "yuv420p",
            "frames_per_second": 29.97002997002997,
            "decoded_frame_count": frames,
            "time_base": "1/30000",
            "frame_duration_ticks": 1001,
            "ordered_frame_sha256": g2_public._ordered_frame_sha256(
                frame_sha256s
            ),
            "frame_sha256s": frame_sha256s,
        }
        probe.update(overrides)
        return probe

    def _write_synthetic_media(
        self, path: Path, frames: int, tag: str, **overrides
    ) -> dict:
        probe = self._synthetic_probe_payload(frames, tag, **overrides)
        path.write_text(
            g2_public.canonical_json({"tag": tag, "probe": probe})
        )
        return probe

    def _synthetic_probe(self, path: Path, _ffmpeg: str) -> dict:
        try:
            return json.loads(path.read_text())["probe"]
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            raise g2_public.G2PublicError(
                f"synthetic test probe rejected {path.name}"
            ) from exc

    def _synthetic_source_identity(self, path: Path) -> dict:
        path = Path(path)
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            return g2_public._source_file_identity(path)
        if path.stem in g2_public.RECORDINGS and isinstance(payload.get("probe"), dict):
            contract = BASE_CONFIG["official_source_contract"]
            return {
                "sha256": contract["expected_source_sha256"][path.stem],
                "bytes": contract["expected_source_bytes"][path.stem],
            }
        return g2_public._source_file_identity(path)

    def _add_synthetic_sources(self, paths: dict[str, Path]) -> None:
        paths["sources"].mkdir()
        selection = json.loads(
            (paths["bundle"] / "private" / "selection.json").read_text()
        )
        contract = selection["selection_spec"]["official_source_contract"]
        helper_hash = selection["bindings"]["fetch_inhard_rgb.py"]
        for recording in g2_public.RECORDINGS:
            source = (paths["sources"] / f"{recording}.mp4").resolve()
            probe = self._write_synthetic_media(
                source,
                contract["expected_decoded_frames"][recording],
                f"source-{recording}",
            )
            g2_public.write_once_json(
                g2_public._source_receipt_path(paths["bundle"], recording),
                {
                    "schema": "har_g2_public_source_receipt",
                    "schema_version": 1,
                    "recording": recording,
                    "official_archive_target": f"Online/RGB/{recording}.mp4",
                    "zenodo_record": 4003541,
                    "source_path": str(source),
                    "expected_source_sha256": contract["expected_source_sha256"][
                        recording
                    ],
                    "expected_source_bytes": contract["expected_source_bytes"][
                        recording
                    ],
                    "source_sha256": contract["expected_source_sha256"][recording],
                    "source_bytes": contract["expected_source_bytes"][recording],
                    "extraction_method": "py7zr_multivolumefile",
                    "fetch_helper_sha256": helper_hash,
                    "registered_contract": contract,
                    "probe": g2_public._probe_receipt_binding(probe),
                    "training_authorized": False,
                    "merger_training_justified": False,
                },
            )

    def _render_ready(self, root: Path) -> dict[str, Path]:
        paths = self._generate(root)
        self._add_synthetic_sources(paths)

        def synthetic_runner(command, *, check):
            self.assertTrue(check)
            video_filter = command[command.index("-vf") + 1]
            self.assertIn("trim=start_frame=", video_filter)
            self.assertTrue(video_filter.endswith(",fps=30000/1001"))
            self.assertEqual(command[command.index("-map_metadata") + 1], "-1")
            self.assertEqual(command[command.index("-map_metadata:s:v") + 1], "-1")
            self.assertEqual(command[command.index("-map_chapters") + 1], "-1")
            self.assertEqual(command[command.index("-crf") + 1], "0")
            self.assertEqual(command[command.index("-preset") + 1], "medium")
            self.assertEqual(command[command.index("-threads") + 1], "1")
            source = Path(command[command.index("-i") + 1])
            destination = Path(command[-1])
            match = re.search(
                r"trim=start_frame=(\d+):end_frame=(\d+)",
                command[command.index("-vf") + 1],
            )
            self.assertIsNotNone(match)
            assert match is not None
            start = int(match.group(1))
            stop = int(match.group(2))
            source_probe = json.loads(source.read_text())["probe"]
            self._write_synthetic_media(
                destination,
                stop - start,
                destination.name,
                frame_sha256s=source_probe["frame_sha256s"][start:stop],
            )
            return subprocess.CompletedProcess(command, 0)

        media = g2_public._render_selected_clips_impl(
            paths["bundle"],
            paths["sources"],
            "/synthetic/ffmpeg",
            runner=synthetic_runner,
            probe_media=self._synthetic_probe,
            source_identity=self._synthetic_source_identity,
        )
        self.assertEqual(len(media["rows"]), 80)
        return paths

    def test_render_one_preserves_the_final_selected_frame_with_ffmpeg(self):
        try:
            ffmpeg = g2_public.discover_ffmpeg()
        except g2_public.G2PublicError:
            self.skipTest("ffmpeg is genuinely unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.mp4"
            destination = root / "rendered.mp4"
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=size=64x48:rate=30000/1001",
                    "-frames:v",
                    "121",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-crf",
                    "0",
                    "-preset",
                    "ultrafast",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "yuv420p",
                    str(source),
                ],
                check=True,
            )
            source_probe = g2_public._probe_media_ffmpeg(source, ffmpeg)
            contract = {
                "video_stream_count": 1,
                "width": 64,
                "height": 48,
                "pixel_format": "yuv420p",
                "frames_per_second": 30000 / 1001,
                "frames_per_second_tolerance": 1e-9,
            }
            output_probe = g2_public._render_one(
                ffmpeg,
                source,
                destination,
                0,
                121,
                {
                    "video_codec": "libx264",
                    "encoder_preset": "ultrafast",
                    "encoder_threads": 1,
                    "pixel_format": "yuv420p",
                },
                contract,
                source_probe["ordered_frame_sha256"],
                probe_media=g2_public._probe_media_ffmpeg,
            )
        self.assertEqual(output_probe["decoded_frame_count"], 121)
        self.assertEqual(
            output_probe["frame_sha256s"], source_probe["frame_sha256s"]
        )

    def _build_readiness(self, paths: dict[str, Path]) -> dict:
        return g2_public._build_readiness_report_impl(
            paths["bundle"],
            paths["sequence"],
            paths["classes"],
            paths["oof"],
            paths["config"],
            paths["repository_root"],
            "/synthetic/ffmpeg",
            self._synthetic_probe,
            source_identity=self._synthetic_source_identity,
        )

    def _completed_observations(
        self,
        paths: dict[str, Path],
        role: str = "primary",
        annotator_id: str | None = None,
    ) -> Path:
        assignment_name = (
            "primary_assignment.json"
            if role == "primary"
            else "secondary_qa_assignment.json"
        )
        assignment = json.loads(
            (paths["bundle"] / "public" / assignment_name).read_text()
        )
        payload = {
            "schema": "har_g2_public_observations",
            "schema_version": 1,
            "assignment_role": role,
            "training_authorized": False,
            "merger_training_justified": False,
            "annotations": [
                {
                    "review_id": row["review_id"],
                    "annotator_id": annotator_id or f"annotator_{role}",
                    "usable": "usable",
                    "object_alias": "object_a",
                    "contact_observation": {
                        "state": "no_contact",
                        "first_contact_time_seconds": None,
                        "grasp_boundary_seconds": None,
                        "release_boundary_seconds": None,
                    },
                    "visibility": {
                        "object": "visible",
                        "contact": "visible",
                        "boundary": "visible",
                        "missingness_reason": "none",
                    },
                }
                for row in assignment["rows"]
            ],
        }
        output = paths["repository_root"] / f"{role}_observations.json"
        self._write_json(output, payload)
        return output

    def test_v1_is_byte_identical_and_rejected_as_active_config(self):
        before = V1_CONFIG_PATH.read_bytes()
        self.assertEqual(g2_public.sha256_file(V1_CONFIG_PATH), V1_CONFIG_SHA256)
        with self.assertRaisesRegex(
            g2_public.G2PublicError, "active production config"
        ):
            g2_public._validate_config(json.loads(before), REPOSITORY_ROOT)
        self.assertEqual(V1_CONFIG_PATH.read_bytes(), before)

    def test_v2_replays_exact_receipt_derived_source_contract(self):
        require_local_evidence(self, *SOURCE_CONTRACT_EVIDENCE)
        validated = g2_public._validate_config(
            copy.deepcopy(BASE_CONFIG), REPOSITORY_ROOT
        )
        v1 = json.loads(V1_CONFIG_PATH.read_text())
        for field in (
            "selection_seed",
            "primary_order_seed",
            "secondary_qa_seed",
            "subjects",
            "recordings",
            "target_classes",
            "private_object_alias_by_class",
            "events_per_subject_class",
            "secondary_qa_per_subject_class",
            "minimum_recording_support_when_multiple_have_candidates",
            "clip_recipe",
            "source_sha256",
        ):
            self.assertEqual(validated[field], v1[field])
        self.assertEqual(
            validated["selection_sequence_frame_counts"],
            v1["official_source_contract"]["expected_decoded_frames"],
        )
        contract = validated["official_source_contract"]
        self.assertEqual(
            contract["expected_decoded_frames"],
            {
                "P15_R01": 10414,
                "P15_R02": 8730,
                "P16_R01": 19463,
                "P16_R02": 12137,
            },
        )
        self.assertEqual(
            contract["expected_source_bytes"]["P15_R01"], 257918740
        )
        self.assertEqual(
            contract["expected_source_sha256"]["P16_R02"],
            "faac5b4850ac9267e4227f466a752ae155d40f4ab49eee2d94aaa6a30183a969",
        )
        with self.assertRaisesRegex(
            g2_public.G2PublicError, "registered media contract"
        ):
            g2_public._validate_media_probe(
                self._synthetic_probe_payload(10342, "superseded-v1-count"),
                contract,
                contract["expected_decoded_frames"]["P15_R01"],
                "source P15_R01",
            )
        evidence = json.loads(
            (
                REPOSITORY_ROOT
                / g2_public.SOURCE_CONTRACT_EVIDENCE_PATH
            ).read_text()
        )
        self.assertFalse(evidence["training_authorized"])
        self.assertFalse(evidence["merger_training_justified"])

    def test_source_contract_evidence_path_hash_and_mapping_drift_fail(self):
        mutations = ("path", "hash", "evidence_bytes", "media_mapping")
        for mutation in mutations:
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                paths = self._source_fixture(Path(tmp))
                config = json.loads(paths["config"].read_text())
                if mutation == "path":
                    config["source_contract_evidence"]["path"] = "other.json"
                    self._write_json(paths["config"], config)
                elif mutation == "hash":
                    config["source_contract_evidence"]["sha256"] = "0" * 64
                    self._write_json(paths["config"], config)
                elif mutation == "evidence_bytes":
                    evidence_path = (
                        paths["repository_root"]
                        / g2_public.SOURCE_CONTRACT_EVIDENCE_PATH
                    )
                    evidence_path.write_text(evidence_path.read_text() + " ")
                else:
                    config["official_source_contract"]["expected_source_bytes"][
                        "P15_R01"
                    ] += 1
                    self._write_json(paths["config"], config)
                with self.assertRaises(g2_public.G2PublicError):
                    g2_public.generate_selection(
                        paths["sequence"],
                        paths["classes"],
                        paths["oof"],
                        paths["config"],
                        paths["bundle"],
                        repository_root=paths["repository_root"],
                    )

    def test_source_identity_hash_or_byte_mismatch_precedes_decode_probe(self):
        for field, wrong_value in (
            ("sha256", "0" * 64),
            ("bytes", 1),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                self._add_synthetic_sources(paths)
                recording = "P15_R01"
                source = paths["sources"] / f"{recording}.mp4"
                selection = json.loads(
                    (
                        paths["bundle"] / "private" / "selection.json"
                    ).read_text()
                )
                contract = selection["selection_spec"]["official_source_contract"]
                expected_identity = {
                    "sha256": contract["expected_source_sha256"][recording],
                    "bytes": contract["expected_source_bytes"][recording],
                }
                called = False

                def forbidden_probe(_path, _ffmpeg):
                    nonlocal called
                    called = True
                    raise AssertionError("decode probe must not run")

                def mismatched_identity(_path):
                    return {**expected_identity, field: wrong_value}

                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "official source identity mismatch"
                ):
                    g2_public._validate_source_receipt(
                        g2_public._source_receipt_path(
                            paths["bundle"], recording
                        ),
                        source,
                        recording,
                        f"Online/RGB/{recording}.mp4",
                        contract,
                        selection["bindings"]["fetch_inhard_rgb.py"],
                        "/synthetic/ffmpeg",
                        forbidden_probe,
                        mismatched_identity,
                    )
                self.assertFalse(called)

    def test_media_contract_errors_exclude_per_frame_hash_array(self):
        probe = self._synthetic_probe_payload(2, "compact-error", width=640)
        with self.assertRaises(g2_public.G2PublicError) as caught:
            g2_public._validate_media_probe(
                probe,
                BASE_CONFIG["official_source_contract"],
                2,
                "synthetic source",
            )
        message = str(caught.exception)
        self.assertNotIn("frame_sha256s", message)
        self.assertNotIn(probe["frame_sha256s"][0], message)
        self.assertIn("ordered_frame_sha256", message)

    def test_deterministic_balance_recording_support_and_exact_qa(self):
        with tempfile.TemporaryDirectory() as first_tmp, tempfile.TemporaryDirectory() as second_tmp:
            first = self._generate(Path(first_tmp))
            second = self._generate(Path(second_tmp))
            first_manifest = self._validate_selection(first)
            second_manifest = self._validate_selection(second)

        first_rows = first_manifest["rows"]
        second_rows = second_manifest["rows"]
        stable_fields = (
            "review_id",
            "recording",
            "class_id",
            "source_csv_row",
            "clip_source_frames",
        )
        self.assertEqual(
            [
                {field: row[field] for field in stable_fields}
                for row in first_rows
            ],
            [
                {field: row[field] for field in stable_fields}
                for row in second_rows
            ],
        )
        self.assertEqual(len(first_rows), 80)
        counts = Counter((row["subject"], row["class_id"]) for row in first_rows)
        self.assertEqual(set(counts.values()), {10})
        for stratum in counts:
            support = {
                row["recording"]
                for row in first_rows
                if (row["subject"], row["class_id"]) == stratum
            }
            self.assertEqual(len(support), 2)
        by_id = {row["review_id"]: row for row in first_rows}
        qa_ids = first_manifest["secondary_qa_review_ids"]
        self.assertEqual(len(qa_ids), 32)
        qa_counts = Counter(
            (by_id[review_id]["subject"], by_id[review_id]["class_id"])
            for review_id in qa_ids
        )
        self.assertEqual(set(qa_counts.values()), {4})

    def test_oof_influence_is_rejected_for_each_forbidden_role(self):
        for field in g2_public.INFLUENCE_FIELDS:
            with self.subTest(field=field), tempfile.TemporaryDirectory() as tmp:
                paths = self._source_fixture(Path(tmp))
                oof = json.loads(paths["oof"].read_text())
                oof["expert_influence_subjects_by_fold"]["held_P15"]["object"][
                    field
                ].append("P15")
                self._write_json(paths["oof"], oof)
                config = json.loads(paths["config"].read_text())
                config["source_sha256"]["clean_oof_manifest.json"] = (
                    g2_public.sha256_file(paths["oof"])
                )
                self._write_json(paths["config"], config)
                with self.assertRaisesRegex(
                    g2_public.G2PublicError, field
                ):
                    g2_public.generate_selection(
                        paths["sequence"],
                        paths["classes"],
                        paths["oof"],
                        paths["config"],
                        paths["bundle"],
                        repository_root=paths["repository_root"],
                    )

    def test_oof_missing_expert_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._source_fixture(Path(tmp))
            oof = json.loads(paths["oof"].read_text())
            del oof["expert_influence_subjects_by_fold"]["held_P15"]["object"]
            self._write_json(paths["oof"], oof)
            config = json.loads(paths["config"].read_text())
            config["source_sha256"]["clean_oof_manifest.json"] = (
                g2_public.sha256_file(paths["oof"])
            )
            self._write_json(paths["config"], config)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "expert set drift"
            ):
                g2_public.generate_selection(
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    paths["bundle"],
                    repository_root=paths["repository_root"],
                )

    def test_registered_source_hash_and_post_selection_drift_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._source_fixture(Path(tmp))
            paths["classes"].write_text(paths["classes"].read_text() + " ")
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "registered source hash drift"
            ):
                g2_public.generate_selection(
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    paths["bundle"],
                    repository_root=paths["repository_root"],
                )
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            paths["sequence"].write_text(paths["sequence"].read_text() + " ")
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "registered source hash drift"
            ):
                self._validate_selection(paths)

    def test_bound_sequence_source_frame_counts_are_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._source_fixture(Path(tmp))
            sequence = json.loads(paths["sequence"].read_text())
            sequence["splits"]["train"][0]["frames"] -= 1
            self._write_json(paths["sequence"], sequence)
            config = json.loads(paths["config"].read_text())
            config["source_sha256"]["sequence_index.json"] = (
                g2_public.sha256_file(paths["sequence"])
            )
            self._write_json(paths["config"], config)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "bound sequence frame-count drift"
            ):
                g2_public.generate_selection(
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    paths["bundle"],
                    repository_root=paths["repository_root"],
                )

    def test_fetch_helper_hash_is_checked_before_dynamic_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper = root / "scripts" / "fetch_inhard_rgb.py"
            marker = root / "executed"
            helper.parent.mkdir()
            helper.write_text(
                "from pathlib import Path\n"
                f"Path({str(marker)!r}).write_text('executed')\n"
                "RECORD = 'https://zenodo.org/records/4003541/files'\n"
            )
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "fetch-helper hash drift"
            ):
                g2_public._load_fetch_helper(root, "0" * 64)
            self.assertFalse(marker.exists())

    def test_selection_replay_rejects_fetch_helper_drift_and_arbitrary_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            paths["helper"].write_text(paths["helper"].read_text() + "\n# drift\n")
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "fetch-helper hash drift"
            ):
                self._validate_selection(paths)
            arbitrary = Path(tmp) / "arbitrary"
            (arbitrary / "scripts").mkdir(parents=True)
            (arbitrary / "scripts" / "fetch_inhard_rgb.py").write_text("pass\n")
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "source-contract evidence is missing"
            ):
                g2_public.validate_selection_bundle(
                    paths["bundle"],
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    repository_root=arbitrary,
                )

    def test_selection_is_write_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            original = (
                paths["bundle"] / "private" / "selection.json"
            ).read_bytes()
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "refusing to overwrite"
            ):
                g2_public.generate_selection(
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    paths["bundle"],
                    repository_root=paths["repository_root"],
                )
            self.assertEqual(
                (paths["bundle"] / "private" / "selection.json").read_bytes(),
                original,
            )

    def test_concurrent_selection_publication_has_exactly_one_claim_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._source_fixture(Path(tmp))
            alternate_config = paths["config"].with_name("alternate_config.json")
            alternate = json.loads(paths["config"].read_text())
            alternate["selection_seed"] += 1
            self._write_json(alternate_config, alternate)
            configs = (paths["config"], alternate_config)
            barrier = threading.Barrier(2)
            acquire = g2_public._acquire_selection_claim

            def competing_acquire(claim_path, claim):
                barrier.wait(timeout=10)
                return acquire(claim_path, claim)

            def publish(config_path):
                try:
                    g2_public.generate_selection(
                        paths["sequence"],
                        paths["classes"],
                        paths["oof"],
                        config_path,
                        paths["bundle"],
                        repository_root=paths["repository_root"],
                    )
                except g2_public.G2PublicError as exc:
                    return ("rejected", str(exc))
                return ("published", config_path.name)

            with mock.patch.object(
                g2_public,
                "_acquire_selection_claim",
                side_effect=competing_acquire,
            ):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    results = list(executor.map(publish, configs))

            self.assertEqual(
                sum(status == "published" for status, _ in results),
                1,
            )
            self.assertEqual(
                sum(
                    status == "rejected"
                    and "selection claim already exists" in detail
                    for status, detail in results
                ),
                1,
            )
            winner_name = next(
                detail for status, detail in results if status == "published"
            )
            winner_config = next(
                config for config in configs if config.name == winner_name
            )
            loser_config = next(
                config for config in configs if config != winner_config
            )
            g2_public.validate_selection_bundle(
                paths["bundle"],
                paths["sequence"],
                paths["classes"],
                paths["oof"],
                winner_config,
                repository_root=paths["repository_root"],
            )
            claim = json.loads(
                g2_public._selection_claim_path(paths["bundle"]).read_text()
            )
            self.assertEqual(
                claim["bindings"]["selection_config.json"],
                g2_public.sha256_file(winner_config),
            )
            self.assertNotEqual(
                claim["bindings"]["selection_config.json"],
                g2_public.sha256_file(loser_config),
            )
            self.assertTrue(
                (paths["bundle"] / g2_public.SELECTION_COMPLETE_PATH).is_file()
            )

    def test_preexisting_empty_destination_is_never_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._source_fixture(Path(tmp))
            paths["bundle"].mkdir()
            before = paths["bundle"].stat()
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "refusing to overwrite"
            ):
                g2_public.generate_selection(
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    paths["bundle"],
                    repository_root=paths["repository_root"],
                )
            after = paths["bundle"].stat()
            self.assertEqual(list(paths["bundle"].iterdir()), [])
            self.assertEqual(before.st_ino, after.st_ino)
            self.assertEqual(before.st_mtime_ns, after.st_mtime_ns)
            self.assertFalse(
                g2_public._selection_claim_path(paths["bundle"]).exists()
            )

    def test_preexisting_output_or_claim_is_rejected_without_byte_changes(self):
        cases = ("file", "nonempty_directory", "claim")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                paths = self._source_fixture(Path(tmp))
                claim_path = g2_public._selection_claim_path(paths["bundle"])
                if case == "file":
                    paths["bundle"].write_bytes(b"existing-output")
                    evidence_path = paths["bundle"]
                elif case == "nonempty_directory":
                    paths["bundle"].mkdir()
                    evidence_path = paths["bundle"] / "evidence.bin"
                    evidence_path.write_bytes(b"existing-directory")
                else:
                    claim_path.write_bytes(b"existing-claim")
                    evidence_path = claim_path
                before = evidence_path.read_bytes()
                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "refusing to overwrite"
                ):
                    g2_public.generate_selection(
                        paths["sequence"],
                        paths["classes"],
                        paths["oof"],
                        paths["config"],
                        paths["bundle"],
                        repository_root=paths["repository_root"],
                    )
                self.assertEqual(evidence_path.read_bytes(), before)
                if case == "claim":
                    self.assertFalse(paths["bundle"].exists())

    def test_partial_selection_publication_is_permanent_failed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._source_fixture(Path(tmp))
            publish = g2_public._publish_selection_artifact
            calls = 0

            def fail_during_publication(source, destination):
                nonlocal calls
                calls += 1
                if calls == 3:
                    raise OSError("simulated selection publication failure")
                publish(source, destination)

            with mock.patch.object(
                g2_public,
                "_publish_selection_artifact",
                side_effect=fail_during_publication,
            ):
                with self.assertRaisesRegex(
                    OSError, "simulated selection publication failure"
                ):
                    g2_public.generate_selection(
                        paths["sequence"],
                        paths["classes"],
                        paths["oof"],
                        paths["config"],
                        paths["bundle"],
                        repository_root=paths["repository_root"],
                    )

            claim_path = g2_public._selection_claim_path(paths["bundle"])
            complete_path = paths["bundle"] / g2_public.SELECTION_COMPLETE_PATH
            self.assertTrue(claim_path.is_file())
            self.assertTrue(paths["bundle"].is_dir())
            self.assertFalse(complete_path.exists())
            self.assertGreaterEqual(
                len([path for path in paths["bundle"].rglob("*") if path.is_file()]),
                2,
            )
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "complete marker is missing"
            ):
                self._validate_selection(paths)

            before_claim = claim_path.read_bytes()
            before_tree = {
                path.relative_to(paths["bundle"]).as_posix(): (
                    "directory" if path.is_dir() else path.read_bytes()
                )
                for path in paths["bundle"].rglob("*")
            }
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "refusing to overwrite"
            ):
                g2_public.generate_selection(
                    paths["sequence"],
                    paths["classes"],
                    paths["oof"],
                    paths["config"],
                    paths["bundle"],
                    repository_root=paths["repository_root"],
                )
            after_tree = {
                path.relative_to(paths["bundle"]).as_posix(): (
                    "directory" if path.is_dir() else path.read_bytes()
                )
                for path in paths["bundle"].rglob("*")
            }
            self.assertEqual(claim_path.read_bytes(), before_claim)
            self.assertEqual(after_tree, before_tree)

    def test_changed_but_balanced_selection_fails_deterministic_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            selection_path = paths["bundle"] / "private" / "selection.json"
            selection = json.loads(selection_path.read_text())
            selection["rows"][0], selection["rows"][1] = (
                selection["rows"][1],
                selection["rows"][0],
            )
            self._write_json(selection_path, selection)
            receipt_path = paths["bundle"] / "private" / "selection_receipt.json"
            receipt = json.loads(receipt_path.read_text())
            artifact = next(
                row
                for row in receipt["artifacts"]
                if row["path"] == "private/selection.json"
            )
            artifact["sha256"] = g2_public.sha256_file(selection_path)
            artifact["bytes"] = selection_path.stat().st_size
            self._write_json(receipt_path, receipt)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "deterministic source replay"
            ):
                self._validate_selection(paths)

    def test_selection_receipt_requires_exact_artifact_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            receipt_path = paths["bundle"] / "private" / "selection_receipt.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["artifacts"] = receipt["artifacts"][:1]
            self._write_json(receipt_path, receipt)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "receipt artifact set drift"
            ):
                self._validate_selection(paths)

    def test_public_json_html_and_filenames_do_not_leak_private_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            manifest = self._validate_selection(paths)
            public = paths["bundle"] / "public"
            private_tokens = {
                "P15",
                "P16",
                "P15_R01",
                "P15_R02",
                "P16_R01",
                "P16_R02",
                *(row["label"] for row in manifest["rows"]),
            }
            for path in public.iterdir():
                self.assertFalse(any(token in path.name for token in private_tokens))
                payload = path.read_bytes()
                g2_public.assert_no_public_leakage_bytes(path.name, payload)
                text = payload.decode()
                self.assertFalse(
                    any(token in text for token in private_tokens), path.name
                )
            primary = json.loads(
                (public / "primary_assignment.json").read_text()
            )
            self.assertTrue(
                all(set(row) == g2_public.PUBLIC_ROW_KEYS for row in primary["rows"])
            )
            self.assertNotIn("class_id", (public / "primary_annotation.html").read_text())
            export = self._completed_observations(paths)
            g2_public.assert_no_public_leakage_bytes(
                export.name, export.read_bytes()
            )
            exported = json.loads(export.read_text())
            self.assertEqual(
                {row["object_alias"] for row in exported["annotations"]},
                {"object_a"},
            )

    def test_byte_level_leakage_scan_rejects_all_registered_private_semantics(self):
        payloads = [
            b"SCREWDRIVER",
            b"Component",
            b"Take",
            b"put down",
            b"PUT_DOWN",
            b"P15",
            b"p16_r02",
            b"csv_row",
            b"class_id",
            b'<option value="2">opaque</option>',
            b'{"target": 9}',
            b'{"8": "alias"}',
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(
                g2_public.G2PublicError
            ):
                g2_public.assert_no_public_leakage_bytes(
                    "primary_observations.json", payload
                )

    def test_public_html_and_filename_leakage_is_detected(self):
        for mutation in ("html", "filename"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                public = paths["bundle"] / "public"
                if mutation == "html":
                    html = public / "primary_annotation.html"
                    html.write_text(html.read_text() + "\nP15_R01\n")
                else:
                    (public / "P15_R01_notes.txt").write_text("private")
                with self.assertRaises(g2_public.G2PublicError):
                    self._validate_selection(paths)

    def test_runtime_dependency_discovery_fails_closed(self):
        with self.assertRaisesRegex(
            g2_public.G2PublicError,
            "(runtime check failed|does not identify as ffmpeg)",
        ):
            g2_public.discover_ffmpeg(sys.executable)
        with mock.patch.object(g2_public.shutil, "which", return_value=None):
            with mock.patch.dict("sys.modules", {"imageio_ffmpeg": None}):
                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "ffmpeg unavailable"
                ):
                    g2_public.discover_ffmpeg()

        def only_curl(name):
            return "/usr/bin/curl" if name == "curl" else None

        with mock.patch.object(g2_public.shutil, "which", side_effect=only_curl):
            with mock.patch.object(
                g2_public.importlib.util, "find_spec", return_value=None
            ):
                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "py7zr, multivolumefile"
                ):
                    g2_public._discover_fetch_runtime()

    def test_production_media_paths_reject_private_hooks_and_text_blobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            text_blob = paths["repository_root"] / "renamed.mp4"
            text_blob.write_text("this is not an MP4")
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "frame-decode probe failed"
            ):
                g2_public._probe_media_ffmpeg(text_blob, sys.executable)
            with self.assertRaises(TypeError):
                g2_public.render_selected_clips(
                    paths["bundle"],
                    paths["sources"],
                    sys.executable,
                    probe_media=self._synthetic_probe,  # type: ignore[call-arg]
                )
            with self.assertRaises(TypeError):
                g2_public.fetch_official_sources(
                    paths["bundle"],
                    paths["sources"],
                    paths["repository_root"],
                    sys.executable,
                    probe_media=self._synthetic_probe,  # type: ignore[call-arg]
                )

    def test_ffmpeg_framehash_probe_parses_exact_geometry_fps_and_frames(self):
        framehash = "\n".join(
            [
                "#format: frame checksums",
                "#media_type 0: video",
                "#tb 0: 1/30000",
                "#dimensions 0: 1280x720",
                f"0, 0, 0, 1001, 1, {'a' * 64}",
                f"0, 1001, 1001, 1001, 1, {'b' * 64}",
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp) / "valid.mp4"
            media.write_bytes(b"mp4")
            completed = subprocess.CompletedProcess(
                ["ffmpeg"],
                0,
                stdout=framehash,
                stderr=(
                    "Stream #0:0: Video: h264 (High), 1 reference frame "
                    "(avc1 / 0x31637661), yuv420p(progressive, left), "
                    "1280x720\n"
                ),
            )
            with mock.patch.object(
                g2_public.subprocess, "run", return_value=completed
            ):
                probe = g2_public._probe_media_ffmpeg(media, sys.executable)
        self.assertEqual(probe["video_stream_count"], 1)
        self.assertEqual((probe["width"], probe["height"]), (1280, 720))
        self.assertAlmostEqual(
            probe["frames_per_second"], 29.97002997002997, places=12
        )
        self.assertEqual(probe["decoded_frame_count"], 2)
        self.assertEqual(probe["pixel_format"], "yuv420p")
        self.assertEqual(
            probe["ordered_frame_sha256"],
            g2_public._ordered_frame_sha256(["a" * 64, "b" * 64]),
        )

    def test_sparse_fetch_driver_uses_only_four_official_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))

            class SyntheticFetchHelper:
                STEM = "01-InHARD.7z"
                ARCHIVE_DIR = Path(tmp) / "sparse"

                def __init__(self):
                    self.located = []
                    self.fetched = []

                def ensure_skeleton(self):
                    return None

                def locate_target(self, target):
                    self.located.append(target)
                    return len(self.located) * 100, 50

                def fetch_pack_range(self, start, length):
                    self.fetched.append((start, length))

            helper = SyntheticFetchHelper()

            def synthetic_extract(_helper, target, staging):
                extracted = staging / target
                extracted.parent.mkdir(parents=True)
                recording = Path(target).stem
                frames = BASE_CONFIG["official_source_contract"][
                    "expected_decoded_frames"
                ][recording]
                self._write_synthetic_media(
                    extracted, frames, f"official-{recording}"
                )
                return extracted

            runtime = {
                "curl": "/usr/bin/curl",
                "seven_zip": None,
                "extraction": "py7zr_multivolumefile",
            }
            with mock.patch.object(
                g2_public, "_discover_fetch_runtime", return_value=runtime
            ), mock.patch.object(
                g2_public, "_load_fetch_helper", return_value=helper
            ), mock.patch.object(
                g2_public, "_extract_python", side_effect=synthetic_extract
            ):
                receipts = g2_public._fetch_official_sources_impl(
                    paths["bundle"],
                    paths["sources"],
                    paths["repository_root"],
                    "/synthetic/ffmpeg",
                    probe_media=self._synthetic_probe,
                    source_identity=self._synthetic_source_identity,
                )
            expected = [
                f"Online/RGB/{recording}.mp4"
                for recording in g2_public.RECORDINGS
            ]
            self.assertEqual(helper.located, expected)
            self.assertEqual(len(helper.fetched), 4)
            self.assertEqual(
                [receipt["official_archive_target"] for receipt in receipts],
                expected,
            )
            self.assertTrue(
                all(receipt["training_authorized"] is False for receipt in receipts)
            )
            for receipt in receipts:
                self.assertEqual(receipt["zenodo_record"], 4003541)
                self.assertEqual(
                    receipt["fetch_helper_sha256"],
                    json.loads(
                        (paths["bundle"] / "private" / "selection.json").read_text()
                    )["bindings"]["fetch_inhard_rgb.py"],
                )
                self.assertEqual(
                    receipt["registered_contract"],
                    BASE_CONFIG["official_source_contract"],
                )
                self.assertEqual(receipt["probe"]["width"], 1280)

    def test_synthetic_renderer_receipts_and_authorization_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._render_ready(Path(tmp))
            report = self._build_readiness(paths)
            media = json.loads(
                (paths["bundle"] / "private" / "media_manifest.json").read_text()
            )
            source_receipt = json.loads(
                g2_public._source_receipt_path(
                    paths["bundle"], g2_public.RECORDINGS[0]
                ).read_text()
            )
            selected = json.loads(
                (paths["bundle"] / "private" / "selection.json").read_text()
            )["rows"][0]
            clip_receipt = json.loads(
                g2_public._clip_receipt_path(
                    paths["bundle"], selected["review_id"]
                ).read_text()
            )
        self.assertEqual(len(media["rows"]), 80)
        self.assertNotIn("frame_sha256s", source_receipt["probe"])
        self.assertEqual(source_receipt["probe"]["pixel_format"], "yuv420p")
        self.assertRegex(
            source_receipt["probe"]["ordered_frame_sha256"], r"^[0-9a-f]{64}$"
        )
        self.assertEqual(
            clip_receipt["expected_source_interval_sha256"],
            clip_receipt["actual_output_ordered_frame_sha256"],
        )
        self.assertEqual(clip_receipt["clip_recipe"]["lossless_mode"], "crf_0")
        self.assertNotIn("frame_sha256s", clip_receipt["probe"])
        self.assertTrue(report["annotation_collection_authorized"])
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["merger_training_justified"])
        self.assertFalse(report["checks"]["independent_annotation_complete"])
        self.assertFalse(report["checks"]["agreement_complete"])
        self.assertFalse(report["checks"]["feature_replay_complete"])

    def test_readiness_probes_each_source_and_clip_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._render_ready(Path(tmp))
            calls = Counter()

            def counting_probe(path, ffmpeg):
                calls[Path(path).resolve()] += 1
                return self._synthetic_probe(path, ffmpeg)

            report = g2_public._build_readiness_report_impl(
                paths["bundle"],
                paths["sequence"],
                paths["classes"],
                paths["oof"],
                paths["config"],
                paths["repository_root"],
                "/synthetic/ffmpeg",
                counting_probe,
                source_identity=self._synthetic_source_identity,
            )
            expected_paths = {
                (paths["sources"] / f"{recording}.mp4").resolve()
                for recording in g2_public.RECORDINGS
            }
            expected_paths.update(
                path.resolve() for path in (paths["bundle"] / "clips").iterdir()
            )
        self.assertTrue(report["annotation_collection_authorized"])
        self.assertEqual(set(calls), expected_paths)
        self.assertEqual(set(calls.values()), {1})

    def test_source_contract_mismatches_are_rejected_before_any_render(self):
        mutations = {
            "resolution": {"width": 640},
            "fps": {"frames_per_second": 25.0},
            "frame_count": {"decoded_frame_count": 10341},
            "missing_stream": {"video_stream_count": 0},
            "extra_stream": {"video_stream_count": 2},
        }
        for name, override in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                self._add_synthetic_sources(paths)
                source = paths["sources"] / "P15_R01.mp4"
                self._write_synthetic_media(
                    source,
                    BASE_CONFIG["official_source_contract"][
                        "expected_decoded_frames"
                    ]["P15_R01"],
                    name,
                    **override,
                )
                render_called = False

                def forbidden_runner(*_args, **_kwargs):
                    nonlocal render_called
                    render_called = True
                    raise AssertionError("render must not start")

                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "registered media contract"
                ):
                    g2_public._render_selected_clips_impl(
                        paths["bundle"],
                        paths["sources"],
                        "/synthetic/ffmpeg",
                        runner=forbidden_runner,
                        probe_media=self._synthetic_probe,
                        source_identity=self._synthetic_source_identity,
                    )
                self.assertFalse(render_called)

    def test_output_contract_mismatches_and_truncation_block_authorization(self):
        mutations = {
            "resolution": {"width": 640},
            "fps": {"frames_per_second": 30.0},
            "frame_count": {"decoded_frame_count": 94},
            "missing_stream": {"video_stream_count": 0},
            "extra_stream": {"video_stream_count": 2},
        }
        for name, override in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                paths = self._render_ready(Path(tmp))
                selected = json.loads(
                    (paths["bundle"] / "private" / "selection.json").read_text()
                )["rows"][0]
                clip = paths["bundle"] / "clips" / selected["media_filename"]
                expected = (
                    selected["clip_source_frames"]["stop_exclusive"]
                    - selected["clip_source_frames"]["start"]
                )
                self._write_synthetic_media(
                    clip, expected, name, **override
                )
                report = self._build_readiness(paths)
                self.assertFalse(report["annotation_collection_authorized"])
                self.assertTrue(
                    any(
                        "registered media contract" in error
                        for error in report["validation_errors"]
                    )
                )
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._render_ready(Path(tmp))
            selected = json.loads(
                (paths["bundle"] / "private" / "selection.json").read_text()
            )["rows"][0]
            clip = paths["bundle"] / "clips" / selected["media_filename"]
            clip.write_bytes(clip.read_bytes()[:12])
            report = self._build_readiness(paths)
            self.assertFalse(report["annotation_collection_authorized"])
            self.assertTrue(
                any(
                    "synthetic test probe rejected" in error
                    for error in report["validation_errors"]
                )
            )

    def test_wrong_render_output_is_rejected_before_clip_or_receipt_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            self._add_synthetic_sources(paths)

            def wrong_renderer(command, *, check):
                self.assertTrue(check)
                destination = Path(command[-1])
                self._write_synthetic_media(
                    destination, 95, destination.name, width=640
                )
                return subprocess.CompletedProcess(command, 0)

            with self.assertRaisesRegex(
                g2_public.G2PublicError, "registered media contract"
            ):
                g2_public._render_selected_clips_impl(
                    paths["bundle"],
                    paths["sources"],
                    "/synthetic/ffmpeg",
                    runner=wrong_renderer,
                    probe_media=self._synthetic_probe,
                    source_identity=self._synthetic_source_identity,
                )
            clips = paths["bundle"] / "clips"
            self.assertEqual(list(clips.iterdir()), [])
            receipt_dir = paths["bundle"] / "private" / "receipts" / "clips"
            self.assertFalse(receipt_dir.exists())

    def test_wrong_reordered_and_duplicated_frame_content_fail_before_publish(self):
        for mutation in ("wrong", "reordered", "duplicated"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                self._add_synthetic_sources(paths)

                def adversarial_renderer(command, *, check):
                    self.assertTrue(check)
                    source = Path(command[command.index("-i") + 1])
                    destination = Path(command[-1])
                    match = re.search(
                        r"trim=start_frame=(\d+):end_frame=(\d+)",
                        command[command.index("-vf") + 1],
                    )
                    self.assertIsNotNone(match)
                    assert match is not None
                    start = int(match.group(1))
                    stop = int(match.group(2))
                    source_hashes = json.loads(source.read_text())["probe"][
                        "frame_sha256s"
                    ][start:stop]
                    if mutation == "wrong":
                        output_hashes = [
                            hashlib.sha256(
                                f"wrong:{index}".encode()
                            ).hexdigest()
                            for index in range(len(source_hashes))
                        ]
                    elif mutation == "reordered":
                        output_hashes = list(source_hashes)
                        output_hashes[0], output_hashes[1] = (
                            output_hashes[1],
                            output_hashes[0],
                        )
                    else:
                        output_hashes = list(source_hashes)
                        output_hashes[1] = output_hashes[0]
                    self._write_synthetic_media(
                        destination,
                        len(output_hashes),
                        mutation,
                        frame_sha256s=output_hashes,
                    )
                    return subprocess.CompletedProcess(command, 0)

                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "rendered clip content mismatch"
                ):
                    g2_public._render_selected_clips_impl(
                        paths["bundle"],
                        paths["sources"],
                        "/synthetic/ffmpeg",
                        runner=adversarial_renderer,
                        probe_media=self._synthetic_probe,
                        source_identity=self._synthetic_source_identity,
                    )
                self.assertEqual(list((paths["bundle"] / "clips").iterdir()), [])
                self.assertFalse(
                    (paths["bundle"] / "private" / "receipts" / "clips").exists()
                )

    def test_missing_wrong_and_duplicate_clips_fail_closed(self):
        for mutation in ("missing", "wrong", "duplicate"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                paths = self._render_ready(Path(tmp))
                manifest = json.loads(
                    (paths["bundle"] / "private" / "selection.json").read_text()
                )
                first, second = manifest["rows"][:2]
                clips = paths["bundle"] / "clips"
                if mutation == "missing":
                    (clips / first["media_filename"]).unlink()
                elif mutation == "wrong":
                    (clips / "clip_NOT_REGISTERED.mp4").write_bytes(b"wrong")
                else:
                    first_clip = clips / first["media_filename"]
                    second_clip = clips / second["media_filename"]
                    second_clip.write_bytes(first_clip.read_bytes())
                    receipt_path = g2_public._clip_receipt_path(
                        paths["bundle"], second["review_id"]
                    )
                    receipt = json.loads(receipt_path.read_text())
                    receipt["clip_sha256"] = g2_public.sha256_file(second_clip)
                    receipt["clip_bytes"] = second_clip.stat().st_size
                    self._write_json(receipt_path, receipt)
                    media_path = paths["bundle"] / "private" / "media_manifest.json"
                    media = json.loads(media_path.read_text())
                    for row in media["rows"]:
                        if row["review_id"] == second["review_id"]:
                            row["clip_sha256"] = receipt["clip_sha256"]
                            row["clip_bytes"] = receipt["clip_bytes"]
                    self._write_json(media_path, media)
                report = self._build_readiness(paths)
                self.assertFalse(report["annotation_collection_authorized"])
                self.assertFalse(report["training_authorized"])
                if mutation == "duplicate":
                    self.assertTrue(report["validation_errors"])

    def test_receipt_replay_and_source_video_hash_drift_fail_closed(self):
        for mutation in ("clip", "source"):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp:
                paths = self._render_ready(Path(tmp))
                manifest = json.loads(
                    (paths["bundle"] / "private" / "selection.json").read_text()
                )
                if mutation == "clip":
                    clip = (
                        paths["bundle"]
                        / "clips"
                        / manifest["rows"][0]["media_filename"]
                    )
                    clip.write_bytes(clip.read_bytes() + b"drift")
                else:
                    source = paths["sources"] / "P15_R01.mp4"
                    source.write_bytes(source.read_bytes() + b"drift")
                report = self._build_readiness(paths)
                self.assertFalse(report["annotation_collection_authorized"])
                self.assertFalse(report["training_authorized"])
                self.assertTrue(report["validation_errors"])

    def test_renderer_sha256_is_required_and_replayed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._render_ready(Path(tmp))
            selected = json.loads(
                (paths["bundle"] / "private" / "selection.json").read_text()
            )["rows"][0]
            receipt_path = g2_public._clip_receipt_path(
                paths["bundle"], selected["review_id"]
            )
            receipt = json.loads(receipt_path.read_text())
            receipt["renderer_sha256"] = "0" * 64
            self._write_json(receipt_path, receipt)
            report = self._build_readiness(paths)
        self.assertFalse(report["annotation_collection_authorized"])
        self.assertTrue(
            any(
                "clip receipt replay failed" in error
                for error in report["validation_errors"]
            )
        )

    def test_media_receipt_requires_exact_artifact_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._render_ready(Path(tmp))
            receipt_path = (
                paths["bundle"] / "private" / "receipts" / "media_bundle.json"
            )
            receipt = json.loads(receipt_path.read_text())
            receipt["artifacts"] = receipt["artifacts"][:-1]
            self._write_json(receipt_path, receipt)
            report = self._build_readiness(paths)
        self.assertFalse(report["annotation_collection_authorized"])
        self.assertFalse(report["training_authorized"])
        self.assertTrue(
            any(
                "receipt artifact set drift" in error
                for error in report["validation_errors"]
            )
        )

    def test_completed_observation_validation_and_write_once_registration(self):
        for role in ("primary", "secondary_qa"):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                observations = self._completed_observations(paths, role)
                validated = g2_public.validate_completed_observations(
                    paths["bundle"], observations, role
                )
                expected = 80 if role == "primary" else 32
                self.assertEqual(len(validated["annotations"]), expected)
                registered_path = g2_public.register_completed_observations(
                    paths["bundle"], observations, role
                )
                claim = json.loads(registered_path.read_text())
                registered = claim["observations"]
                receipt = claim["receipt"]
                self.assertEqual(registered, validated)
                self.assertEqual(
                    g2_public.validate_registered_completed_observations(
                        paths["bundle"], role
                    ),
                    validated,
                )
                self.assertFalse(receipt["training_authorized"])
                self.assertFalse(receipt["merger_training_justified"])
                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "already registered"
                ):
                    g2_public.register_completed_observations(
                        paths["bundle"], observations, role
                    )

    def test_cross_role_registration_rejects_same_annotator_in_both_orders(self):
        for first_role in ("primary", "secondary_qa"):
            second_role = (
                "secondary_qa" if first_role == "primary" else "primary"
            )
            with self.subTest(first_role=first_role), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                first = self._completed_observations(
                    paths, first_role, "shared_annotator"
                )
                second = self._completed_observations(
                    paths, second_role, "shared_annotator"
                )
                first_registered = g2_public.register_completed_observations(
                    paths["bundle"], first, first_role
                )
                before = first_registered.read_bytes()
                with self.assertRaisesRegex(
                    g2_public.G2PublicError, "different annotator IDs"
                ):
                    g2_public.register_completed_observations(
                        paths["bundle"], second, second_role
                    )
                self.assertEqual(first_registered.read_bytes(), before)
                self.assertFalse(
                    (
                        paths["bundle"]
                        / "private"
                        / "completed_observations"
                        / f"{second_role}.json"
                    ).exists()
                )

    def test_cross_role_registration_accepts_distinct_annotators_and_replays(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            primary = self._completed_observations(
                paths, "primary", "primary_annotator"
            )
            secondary = self._completed_observations(
                paths, "secondary_qa", "secondary_annotator"
            )
            g2_public.register_completed_observations(
                paths["bundle"], secondary, "secondary_qa"
            )
            g2_public.register_completed_observations(
                paths["bundle"], primary, "primary"
            )
            self.assertEqual(
                g2_public.validate_registered_completed_observations(
                    paths["bundle"], "primary"
                )["annotations"][0]["annotator_id"],
                "primary_annotator",
            )
            self.assertEqual(
                g2_public.validate_registered_completed_observations(
                    paths["bundle"], "secondary_qa"
                )["annotations"][0]["annotator_id"],
                "secondary_annotator",
            )

    def test_cross_role_registration_rejects_existing_receipt_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            primary = self._completed_observations(
                paths, "primary", "primary_annotator"
            )
            secondary = self._completed_observations(
                paths, "secondary_qa", "secondary_annotator"
            )
            primary_path = g2_public.register_completed_observations(
                paths["bundle"], primary, "primary"
            )
            registered = json.loads(primary_path.read_text())
            registered["receipt"]["annotator_id"] = "secondary_annotator"
            self._write_json(primary_path, registered)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "annotator binding drifted"
            ):
                g2_public.register_completed_observations(
                    paths["bundle"], secondary, "secondary_qa"
                )
            self.assertFalse(
                (
                    paths["bundle"]
                    / "private"
                    / "completed_observations"
                    / "secondary_qa.json"
                ).exists()
            )

    def test_cross_role_replay_rejects_receipted_annotator_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            primary = self._completed_observations(
                paths, "primary", "primary_annotator"
            )
            secondary = self._completed_observations(
                paths, "secondary_qa", "secondary_annotator"
            )
            g2_public.register_completed_observations(
                paths["bundle"], primary, "primary"
            )
            secondary_path = g2_public.register_completed_observations(
                paths["bundle"], secondary, "secondary_qa"
            )
            registered = json.loads(secondary_path.read_text())
            for annotation in registered["observations"]["annotations"]:
                annotation["annotator_id"] = "primary_annotator"
            observation_bytes = g2_public.canonical_json(
                registered["observations"]
            ).encode()
            registered["receipt"]["annotator_id"] = "primary_annotator"
            registered["receipt"]["observations_sha256"] = hashlib.sha256(
                observation_bytes
            ).hexdigest()
            registered["receipt"]["observations_bytes"] = len(observation_bytes)
            self._write_json(secondary_path, registered)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "different annotator IDs"
            ):
                g2_public.validate_registered_completed_observations(
                    paths["bundle"], "primary"
                )

    def test_registered_observation_receipt_replay_rejects_byte_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            observations = self._completed_observations(paths)
            registered_path = g2_public.register_completed_observations(
                paths["bundle"], observations, "primary"
            )
            claim = json.loads(registered_path.read_text())
            claim["observations"]["annotations"][0]["usable"] = "unusable"
            self._write_json(registered_path, claim)
            with self.assertRaisesRegex(
                g2_public.G2PublicError, "receipt replay failed"
            ):
                g2_public.validate_registered_completed_observations(
                    paths["bundle"], "primary"
                )

    def test_completed_observation_publish_failure_is_retryable_and_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            observations = self._completed_observations(paths)
            destination = (
                paths["bundle"]
                / "private"
                / "completed_observations"
                / "primary.json"
            )
            with mock.patch.object(
                g2_public.os, "link", side_effect=OSError("simulated link failure")
            ):
                with self.assertRaisesRegex(OSError, "simulated link failure"):
                    g2_public.register_completed_observations(
                        paths["bundle"], observations, "primary"
                    )
            self.assertFalse(destination.exists())
            self.assertEqual(
                g2_public.register_completed_observations(
                    paths["bundle"], observations, "primary"
                ).resolve(),
                destination.resolve(),
            )

    def test_completed_observation_validator_rejects_adversarial_exports(self):
        mutations = {
            "id_order": lambda value: value["annotations"].__setitem__(
                slice(0, 2),
                [value["annotations"][1], value["annotations"][0]],
            ),
            "annotator": lambda value: value["annotations"][0].__setitem__(
                "annotator_id", "different_annotator"
            ),
            "alias": lambda value: value["annotations"][0].__setitem__(
                "object_alias", "object_c"
            ),
            "label_leak": lambda value: value["annotations"][0].__setitem__(
                "object_alias", "Screwdriver"
            ),
            "missingness": lambda value: value["annotations"][0][
                "visibility"
            ].__setitem__("missingness_reason", "blur"),
            "boundary_range": lambda value: value["annotations"][0][
                "contact_observation"
            ].update(
                {
                    "state": "contact",
                    "first_contact_time_seconds": 999.0,
                }
            ),
            "boundary_state": lambda value: value["annotations"][0][
                "contact_observation"
            ].__setitem__("first_contact_time_seconds", 0.25),
            "training": lambda value: value.__setitem__(
                "training_authorized", True
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                paths = self._generate(Path(tmp))
                observations = self._completed_observations(paths)
                value = json.loads(observations.read_text())
                mutate(value)
                self._write_json(observations, value)
                with self.assertRaises(g2_public.G2PublicError):
                    g2_public.validate_completed_observations(
                        paths["bundle"], observations, "primary"
                    )

    def test_no_media_readiness_never_authorizes_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = self._generate(Path(tmp))
            report = self._build_readiness(paths)
        self.assertFalse(report["annotation_collection_authorized"])
        self.assertFalse(report["training_authorized"])
        self.assertFalse(report["merger_training_justified"])


if __name__ == "__main__":
    unittest.main()
