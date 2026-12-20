"""Pytest entry point for the current Part E API acceptance suite.

The former tests targeted a retired API contract. The current serving
contract and release checks are maintained in tests/api_checks.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"
for path in (ROOT, TESTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from api_checks import main


def test_current_api_acceptance():
    """Run API, online/offline parity, validation and support checks."""
    main()
