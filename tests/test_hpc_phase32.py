import hashlib
import io
import json
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import hpc_phase32
from build_hpc_bundle import build_bundle, phase32_payload_files
from har.protocol import (
    CALIBRATION_SUBJECTS,
    FINAL_SUBJECTS,
    FIT_SUBJECTS,
    SELECTION_SUBJECTS,
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sequence_index():
    train_subjects = [
        *sorted(FIT_SUBJECTS),
        *sorted(CALIBRATION_SUBJECTS),
        *sorted(SELECTION_SUBJECTS),
    ]
    return {
        "splits": {
            "train": [
                {
                    "recording": f"{subject}_R01",
                    "start": index,
                    "stop": index + 1,
                    "stream": f"streams/{subject}_R01.npz",
                }
                for index, subject in enumerate(train_subjects)
            ],
            "val": [
                {
                    "recording": f"{subject}_R01",
                    "start": index,
                    "stop": index + 1,
                    "stream": f"streams/{subject}_R01.npz",
                }
                for index, subject in enumerate(sorted(FINAL_SUBJECTS))
            ],
        }
    }


class HPCPhase32Tests(unittest.TestCase):
    def _payload(self, root):
        root = Path(root)
        (root / "streams").mkdir(parents=True)
        for name in ("train.npz", "classes.json", "parents.json", "verb_groups.json"):
            (root / name).write_bytes(name.encode())
        (root / "sequence_index.json").write_text(json.dumps(_sequence_index()))
        (root / "phase16_config.json").write_text(
            json.dumps({"window": 45, "stride": 15})
        )
        for subject in SELECTION_SUBJECTS:
            (root / "streams" / f"{subject}_R01.npz").write_bytes(subject.encode())
        files = [
            path
            for path in root.rglob("*")
            if path.is_file() and path.name != "payload_manifest.json"
        ]
        manifest = {
            "artifact_version": 1,
            "protected_final_arrays_included": False,
            "files": [
                {
                    "path": path.relative_to(root).as_posix(),
                    "bytes": path.stat().st_size,
                    "sha256": _sha(path),
                }
                for path in files
            ],
        }
        (root / "payload_manifest.json").write_text(json.dumps(manifest))
        return root

    def test_default_paths_use_requested_lustre_roots(self):
        paths = hpc_phase32.default_paths(Path("/home-root"), Path("/scratch-root"))
        self.assertEqual(paths["project"], Path("/home-root/har_hpc"))
        self.assertEqual(paths["data"], Path("/scratch-root/har/phase32_stride15"))

    def test_registered_pipeline_runs_directly(self):
        paths = {"results": Path("/results")}
        with patch.object(hpc_phase32, "_run_pipeline") as pipeline:
            hpc_phase32.run_seed(paths, 2)
        pipeline.assert_called_once_with(paths, 2)

    def test_notebook_honors_server_path_environment(self):
        notebook = json.loads(
            (Path(__file__).resolve().parents[1] / "hpc" / "main.ipynb").read_text()
        )
        source = "".join(
            line
            for cell in notebook["cells"]
            for line in cell.get("source", [])
        )
        self.assertIn("HAR_HPC_HOME_ROOT", source)
        self.assertIn("HAR_HPC_SCRATCH_ROOT", source)
        self.assertNotIn("smoke", source.lower())

    def test_payload_validation_hashes_files_and_excludes_final_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self._payload(temporary)
            contract = hpc_phase32.validate_payload(data)
            self.assertEqual(contract["checkpoint_role"], "calibration")
            (data / "val.npz").write_bytes(b"forbidden")
            with self.assertRaisesRegex(ValueError, "protected-final arrays"):
                hpc_phase32.validate_payload(data, verify_hashes=False)

    def test_payload_builder_selects_only_selection_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = self._payload(temporary)
            (data / "streams" / "P02_R01.npz").write_bytes(b"final")
            files = phase32_payload_files(data)
            stream_subjects = {
                path.stem[:3] for path in files if path.parent.name == "streams"
            }
            self.assertEqual(stream_subjects, set(SELECTION_SUBJECTS))
            self.assertNotIn(data / "val.npz", files)

    def test_upload_bundle_has_no_markdown_checksum_or_phase_references(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = self._payload(root / "data")
            output = root / "HAR_HPC_TRAINING_TEST.zip"
            build_bundle(data, output)
            self.assertFalse(output.with_suffix(".zip.sha256").exists())
            with zipfile.ZipFile(output) as archive:
                names = archive.namelist()
                self.assertFalse(any(name.lower().endswith(".md") for name in names))
                self.assertFalse(any("phase" in name.lower() for name in names))
                self.assertFalse(any("smoke" in name.lower() for name in names))
                self.assertFalse(any("instruction" in name.lower() for name in names))
                for name in names:
                    if Path(name).suffix.lower() in {
                        ".ipynb",
                        ".json",
                        ".py",
                        ".sh",
                        ".txt",
                    }:
                        text = archive.read(name).decode().lower()
                        self.assertNotIn("phase", text)
                        self.assertNotIn("smoke", text)
                notebook = json.loads(archive.read("main.ipynb"))
                notebook_source = "".join(
                    line
                    for cell in notebook["cells"]
                    for line in cell.get("source", [])
                )
                self.assertIn("training_runner.py", notebook_source)
                self.assertIn(
                    "har_hpc/repo/scripts/training_runner.py",
                    names,
                )
                payload = io.BytesIO(archive.read("har_hpc/data_payload.tar.gz"))
            with tarfile.open(fileobj=payload, mode="r:gz") as data_archive:
                self.assertFalse(
                    any("phase" in name.lower() for name in data_archive.getnames())
                )
                self.assertFalse(
                    any("smoke" in name.lower() for name in data_archive.getnames())
                )
                for member in data_archive.getmembers():
                    if member.isfile() and member.name.lower().endswith(".json"):
                        extracted = data_archive.extractfile(member)
                        self.assertIsNotNone(extracted)
                        self.assertNotIn(
                            "phase",
                            extracted.read().decode().lower(),
                        )

    def test_safe_extract_rejects_parent_escape(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "bad.tar.gz"
            with tarfile.open(archive, "w:gz") as handle:
                info = tarfile.TarInfo("../escape.txt")
                content = b"bad"
                info.size = len(content)
                handle.addfile(info, io.BytesIO(content))
            with self.assertRaisesRegex(ValueError, "escapes scratch root"):
                hpc_phase32._safe_extract(archive, root / "scratch")


if __name__ == "__main__":
    unittest.main()
