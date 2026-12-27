"""Runs the real Streamlit script headlessly. Skipped if Streamlit is not installed."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_the_dashboard_runs_without_an_exception() -> None:
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.metric) > 0  # the overview KPIs are drawn
