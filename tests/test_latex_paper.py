"""Structural checks for the venue-neutral LaTeX paper source."""

from __future__ import annotations

import unittest

from check_latex_paper import validate_source


class LatexPaperSourceTest(unittest.TestCase):
    def test_preprint_source_is_structurally_complete(self) -> None:
        errors, _ = validate_source()
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
