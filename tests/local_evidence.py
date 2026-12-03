"""Skip tests whose inputs are local-only artifacts kept out of git.

Checkpoints, processed data, campaign outputs, and participant media live in
git-ignored directories. Tests that replay them run on a full working copy and
skip with the missing paths named on a fresh clone such as CI.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def require_local_evidence(testcase: unittest.TestCase, *paths: Path | str) -> None:
    """Skip ``testcase`` unless every path exists, relative to the repository root."""

    missing = [
        str(path) for path in paths if not (REPOSITORY_ROOT / path).exists()
    ]
    if missing:
        testcase.skipTest("local-only evidence not in checkout: " + ", ".join(missing))
