import csv
from fractions import Fraction
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock


SCRIPT = Path(__file__).parents[1] / "scripts" / "audit_inhard_video_quality.py"
SPEC = importlib.util.spec_from_file_location("audit_inhard_video_quality", SCRIPT)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)

CSV_FIELDS = [
    "Action_start_rgb_sec",
    "Action_end_rgb_sec",
    "File",
    "Meta_action_class_number",
    "Meta_action_label",
    "Subject",
]


def recording_names():
    return [f"P01_R{index:02d}" for index in range(1, 24)] + [
        "P13_R01",
        "P13_R02",
    ]


def readiness(recordings=None):
    names = recording_names() if recordings is None else recordings
    return {
        "status": "ready",
        "recording_count": 25,
        "recordings": names,
        "subjects": {
            "fit": list(audit.FIT_SUBJECTS),
            "calibration": list(audit.CALIBRATION_SUBJECTS),
        },
        "tolerances": {"rgb_fps": 30_000 / 1_001},
    }


def target_rows(recording):
    return [
        {
            "Action_start_rgb_sec": "0",
            "Action_end_rgb_sec": "0.3",
            "File": recording,
            "Meta_action_class_number": str(class_id),
            "Meta_action_label": label,
            "Subject": recording[:3],
        }
        for class_id, label in audit.TARGETS.items()
    ]


def make_fixture(root, fake_mode="success"):
    rgb = root / "Online" / "RGB"
    rgb.mkdir(parents=True)
    names = recording_names()
    for name in names:
        (rgb / f"{name}.mp4").write_bytes(b"media placeholder")
    readiness_path = root / "readiness.json"
    readiness_path.write_text(json.dumps(readiness()), encoding="utf-8")
    with (root / "Online" / "InHARD.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        for name in names:
            writer.writerows(target_rows(name))
    fake = root / "fake-gst"
    modes = {
        "success": (
            "#!/usr/bin/env python3\n"
            "import os\n"
            f"os.write(1, bytes([10]) * {audit.FRAME_BYTES})\n"
            f"os.write(1, bytes([240]) * {audit.FRAME_BYTES})\n"
        ),
        "failure": (
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "sys.stderr.write('decode failed safely')\n"
            "raise SystemExit(7)\n"
        ),
        "partial": (
            "#!/usr/bin/env python3\n"
            "import os\n"
            f"os.write(1, bytes([10]) * {audit.FRAME_BYTES + 1})\n"
        ),
    }
    fake.write_text(modes[fake_mode], encoding="utf-8")
    fake.chmod(0o700)
    return readiness_path, fake


def rewrite_csv(root, mutate):
    path = root / "Online" / "InHARD.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    mutate(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


class InputValidationTests(unittest.TestCase):
    def test_readiness_rejects_protected_unknown_missing_and_extra_recordings(self):
        cases = {
            "protected": recording_names()[:-1] + ["P15_R01"],
            "unknown": recording_names()[:-1] + ["P99_R01"],
            "missing": recording_names()[:-1],
            "extra": recording_names() + ["P01_R99"],
        }
        for name, names in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "readiness.json"
                value = readiness(names)
                value["recording_count"] = len(names)
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(audit.AuditError):
                    audit.validate_readiness(path)

    def test_inventory_rejects_symlink_unexpected_missing_and_extra(self):
        for case in ("symlink", "unexpected", "missing", "extra"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                readiness_path, _ = make_fixture(root)
                rgb = root / "Online" / "RGB"
                original = rgb / "P01_R01.mp4"
                if case == "symlink":
                    original.unlink()
                    original.symlink_to(rgb / "P01_R02.mp4")
                elif case == "unexpected":
                    original.rename(rgb / "P99_R01.mp4")
                elif case == "missing":
                    original.unlink()
                else:
                    (rgb / "P01_R99.mp4").write_bytes(b"x")
                _, names = audit.validate_readiness(readiness_path)
                with self.assertRaises(audit.AuditError):
                    audit.inventory_mp4s(root, names)

    def test_readiness_status_cadence_and_subject_lists_are_exact(self):
        mutations = (
            lambda value: value.update(status="almost"),
            lambda value: value["tolerances"].update(rgb_fps=30),
            lambda value: value["subjects"]["fit"].reverse(),
        )
        for mutate in mutations:
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "readiness.json"
                value = readiness()
                mutate(value)
                path.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaises(audit.AuditError):
                    audit.validate_readiness(path)

    def test_target_label_and_subject_alignment_are_exact(self):
        cases = (
            (lambda rows: rows[0].update(Meta_action_label="wrong"), "target label"),
            (lambda rows: rows[0].update(Subject="P13"), "recording/subject"),
            (lambda rows: rows[0].update(File="P15_R01"), "recording/subject"),
        )
        for mutate, message in cases:
            with tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                make_fixture(root)
                rewrite_csv(root, mutate)
                with self.assertRaisesRegex(audit.AuditError, message):
                    audit.read_target_intervals(root, recording_names())


class MetricTests(unittest.TestCase):
    def test_raw_frame_metrics_and_near_duplicate_thresholds(self):
        dark = bytes([10]) * audit.FRAME_BYTES
        close = bytes([11]) * audit.FRAME_BYTES
        bright = bytes([240]) * audit.FRAME_BYTES
        first, previous = audit.frame_metrics(dark, None)
        second, previous = audit.frame_metrics(close, previous)
        third, _ = audit.frame_metrics(bright, previous)
        self.assertEqual(first["luma_mean"], 10)
        self.assertEqual(first["luma_min"], 10)
        self.assertEqual(first["luma_max"], 10)
        self.assertEqual(first["dark"], 1)
        self.assertEqual(first["low_contrast"], 1)
        self.assertEqual(first["near_duplicate"], 0)
        self.assertEqual(second["near_duplicate"], 1)
        self.assertEqual(third["bright"], 1)
        self.assertEqual(third["near_duplicate"], 0)

    def test_stream_interval_attribution(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            result = audit.audit_recording(
                "P01_R01",
                root / "Online/RGB/P01_R01.mp4",
                17,
                [
                    {"class_id": 4, "start_seconds": 0, "end_seconds": 0},
                    {"class_id": 5, "start_seconds": 0.25, "end_seconds": 0.25},
                    {"class_id": 10, "start_seconds": 9, "end_seconds": 10},
                ],
                Fraction(4),
                str(fake),
            )
            self.assertEqual(result["sampled_frame_count"], 2)
            self.assertEqual(result["duration_proxy_seconds"], 0.5)
            self.assertEqual(result["dark_frame_count"], 1)
            self.assertEqual(result["bright_frame_count"], 1)
            self.assertEqual(result["targets"]["4"]["sampled_frame_count"], 1)
            self.assertEqual(result["targets"]["5"]["sampled_frame_count"], 1)
            self.assertEqual(result["targets"]["10"]["sampled_frame_count"], 0)
            self.assertEqual(result["targets"]["4"]["segments_with_sampled_frame"], 1)

    def test_target_near_duplicate_resets_across_unmatched_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import os\n"
                f"os.write(1, bytes([10]) * {audit.FRAME_BYTES * 3})\n",
                encoding="utf-8",
            )
            result = audit.audit_recording(
                "P01_R01",
                root / "Online/RGB/P01_R01.mp4",
                17,
                [
                    {"class_id": 4, "start_seconds": 0, "end_seconds": 0},
                    {"class_id": 4, "start_seconds": 0.5, "end_seconds": 0.5},
                ],
                Fraction(4),
                str(fake),
            )
            target = result["targets"]["4"]
            self.assertEqual(target["sampled_frame_count"], 2)
            self.assertEqual(target["consecutive_near_duplicate_count"], 0)

    def test_command_is_argument_array_and_popen_never_uses_a_shell(self):
        command = audit.gst_command(
            "gst-launch-1.0", Path("/tmp/video name.mp4"), Fraction(4)
        )
        self.assertIsInstance(command, list)
        self.assertIn("location=/tmp/video name.mp4", command)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            make_fixture(root)
            process = mock.Mock()
            process.stdout.read.side_effect = [bytes([1]) * audit.FRAME_BYTES, b""]
            process.wait.return_value = 0
            with mock.patch.object(audit.subprocess, "Popen", return_value=process) as popen:
                audit.audit_recording(
                    "P01_R01",
                    root / "Online/RGB/P01_R01.mp4",
                    1,
                    [],
                    Fraction(4),
                    "gst",
                )
            self.assertIsInstance(popen.call_args.args[0], list)
            self.assertNotIn("shell", popen.call_args.kwargs)


class StreamingAndResumeTests(unittest.TestCase):
    def run_fixture(self, root, fake, output=None):
        output = output or root / "quality.json"
        return audit.run_audit(
            root,
            root / "readiness.json",
            output,
            Fraction(4),
            1,
            str(fake),
        )

    def test_successful_fake_stream_and_atomic_cleanup(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            report = self.run_fixture(root, fake)
            output = root / "quality.json"
            self.assertEqual(report["status"], "complete")
            self.assertEqual(len(report["recordings"]), 25)
            self.assertTrue(output.is_file())
            self.assertFalse(
                output.with_name(output.name + audit.PARTIAL_SUFFIX).exists()
            )
            self.assertFalse(list(root.glob(".quality.json.*.tmp")))
            forbidden = ("sha", "hash", "checksum")
            self.assertFalse(
                any(
                    term in json.dumps(report["config"]).lower()
                    or term in output.read_text(encoding="utf-8").lower()
                    for term in forbidden
                )
            )

    def test_nonzero_and_partial_frame_fail_safely(self):
        for mode, message in (("failure", "code 7"), ("partial", "partial raw frame")):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                _, fake = make_fixture(root, mode)
                with self.assertRaisesRegex(audit.AuditError, message):
                    self.run_fixture(root, fake)
                self.assertFalse((root / "quality.json").exists())

    def test_resume_reuses_only_matching_completed_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            original = audit.audit_recording
            calls = []

            def interrupt(recording, *args, **kwargs):
                calls.append(recording)
                if len(calls) == 2:
                    raise audit.AuditError("interrupted")
                return original(recording, *args, **kwargs)

            with mock.patch.object(audit, "audit_recording", side_effect=interrupt):
                with self.assertRaisesRegex(audit.AuditError, "interrupted"):
                    self.run_fixture(root, fake)
            partial = root / ("quality.json" + audit.PARTIAL_SUFFIX)
            state = json.loads(partial.read_text())
            self.assertEqual(set(state["results"]), {"P01_R01"})

            resumed_calls = []

            def observe(recording, *args, **kwargs):
                resumed_calls.append(recording)
                return original(recording, *args, **kwargs)

            with mock.patch.object(audit, "audit_recording", side_effect=observe):
                self.run_fixture(root, fake)
            self.assertNotIn("P01_R01", resumed_calls)
            self.assertFalse(partial.exists())

    def test_parallel_failure_saves_later_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            output = root / "quality.json"
            original = audit.audit_recording
            failure_returned = __import__("threading").Event()

            def controlled(recording, *args, **kwargs):
                if recording == "P01_R01":
                    failure_returned.set()
                    raise audit.AuditError("parallel failure")
                if recording == "P01_R02":
                    self.assertTrue(failure_returned.wait(5))
                return original(recording, *args, **kwargs)

            with mock.patch.object(audit, "audit_recording", side_effect=controlled):
                with self.assertRaisesRegex(audit.AuditError, "parallel failure"):
                    audit.run_audit(
                        root,
                        root / "readiness.json",
                        output,
                        Fraction(4),
                        2,
                        str(fake),
                    )
            partial = output.with_name(output.name + audit.PARTIAL_SUFFIX)
            state = json.loads(partial.read_text(encoding="utf-8"))
            self.assertIn("P01_R02", state["results"])
            self.assertFalse(output.exists())

    def test_malformed_resume_metrics_are_rejected(self):
        cases = {
            "string count": lambda result: result.update(sampled_frame_count="2"),
            "not finite": lambda result: result.update(luma_mean=float("nan")),
            "negative count": lambda result: result.update(dark_frame_count=-1),
            "impossible coverage": lambda result: result["targets"]["4"].update(
                segment_count=0, segments_with_sampled_frame=1
            ),
        }
        for name, mutate in cases.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                _, fake = make_fixture(root)
                output = root / "quality.json"
                original = audit.audit_recording
                calls = 0

                def interrupt(recording, *args, **kwargs):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise audit.AuditError("interrupted")
                    return original(recording, *args, **kwargs)

                with mock.patch.object(audit, "audit_recording", side_effect=interrupt):
                    with self.assertRaises(audit.AuditError):
                        self.run_fixture(root, fake, output)
                partial = output.with_name(output.name + audit.PARTIAL_SUFFIX)
                state = json.loads(partial.read_text(encoding="utf-8"))
                mutate(state["results"]["P01_R01"])
                partial.write_text(json.dumps(state), encoding="utf-8")
                with self.assertRaisesRegex(audit.AuditError, "partial state"):
                    self.run_fixture(root, fake, output)

    def test_mismatched_resume_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            output = root / "quality.json"
            partial = output.with_name(output.name + audit.PARTIAL_SUFFIX)
            partial.write_text(json.dumps({"config": {}, "results": {}}))
            with self.assertRaisesRegex(audit.AuditError, "does not match"):
                self.run_fixture(root, fake)

    def test_completed_output_is_immutable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            output = root / "quality.json"
            output.write_text("keep", encoding="utf-8")
            with self.assertRaisesRegex(audit.AuditError, "already exists"):
                self.run_fixture(root, fake)
            self.assertEqual(output.read_text(), "keep")

    def test_atomic_promotion_failure_preserves_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, fake = make_fixture(root)
            output = root / "quality.json"
            with mock.patch.object(
                audit.os, "link", side_effect=OSError("promotion failure")
            ):
                with self.assertRaisesRegex(OSError, "promotion failure"):
                    self.run_fixture(root, fake)
            self.assertFalse(output.exists())
            self.assertTrue(
                output.with_name(output.name + audit.PARTIAL_SUFFIX).exists()
            )


if __name__ == "__main__":
    unittest.main()
