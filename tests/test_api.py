"""Pytest entry point for the current Part E API acceptance suite.

The older tests in this file targeted a retired API contract (_features,
/eta, /cancellation and /support). The serving API now exposes
/predict/eta, /predict/cancel-risk and /support/ask. Keep one source of
truth for the current contract checks in tests/api_checks.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.api_checks import main


def test_current_api_acceptance():
    """Run the same API, parity, validation and support checks used for release."""
    main()
