"""Validate paper result sources and detect stale generated table artifacts.

By default this also requires every declared result JSON to be tracked by Git,
so the check can run outside the machine that produced the experiments. During
the local freeze, use ``--allow-untracked-sources`` to run the full content
check while reporting the known portability gap separately.

Usage: PYTHONPATH=src:scripts .venv/bin/python scripts/check_paper_results.py
"""

import argparse
import subprocess
from pathlib import Path

from make_paper_tables import (
    MANIFEST_PATH,
    PROVENANCE_PATH,
    REPO_ROOT,
    TABLES_PATH,
    load_manifest,
    provenance_text,
    render_tables,
)


def check_generated_outputs(
    manifest_path=MANIFEST_PATH,
    tables_path=TABLES_PATH,
    provenance_path=PROVENANCE_PATH,
    root=REPO_ROOT,
):
    """Return output-drift errors and the freshly resolved provenance."""
    root = Path(root)
    manifest = load_manifest(manifest_path)
    expected_tables, provenance = render_tables(manifest, root=root)
    expected_provenance = provenance_text(provenance)
    errors = []
    for path, expected in (
        (Path(tables_path), expected_tables),
        (Path(provenance_path), expected_provenance),
    ):
        if not path.is_file():
            errors.append(f"generated artifact is missing: {path}")
        elif path.read_text() != expected:
            errors.append(
                f"generated artifact is stale: {path}; rerun scripts/make_paper_tables.py"
            )
    return errors, provenance


def untracked_source_paths(provenance, root=REPO_ROOT):
    """Return declared source paths that are not present in the Git index."""
    root = Path(root)
    paths = sorted({item["path"] for item in provenance["source_files"]})
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--", *paths],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return paths, f"could not inspect tracked sources: {result.stderr.strip()}"
    tracked = {line.strip() for line in result.stdout.splitlines() if line.strip()}
    return [path for path in paths if path not in tracked], None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--allow-untracked-sources",
        action="store_true",
        help="validate local source files but do not fail solely because outputs/ is untracked",
    )
    args = parser.parse_args()

    errors, provenance = check_generated_outputs()
    if errors:
        for error in errors:
            print("FAIL:", error)
        raise SystemExit(1)

    untracked, tracking_error = untracked_source_paths(provenance)
    if tracking_error:
        print("PORTABILITY FAIL:", tracking_error)
        raise SystemExit(2)
    if untracked:
        print(
            "PORTABILITY FAIL:",
            f"{len(untracked)} declared result JSON files are not tracked; "
            "the paper check currently depends on machine-local outputs.",
        )
        for path in untracked:
            print("  ", path)
        if not args.allow_untracked_sources:
            raise SystemExit(2)
        print("WARNING: continuing because --allow-untracked-sources was provided")

    total_cells = sum(
        table["numeric_cell_count"] for table in provenance["tables"].values()
    )
    print(
        "PASS:",
        f"validated {len(provenance['source_files'])} source files and "
        f"mapped {total_cells} numeric table cells",
    )


if __name__ == "__main__":
    main()
