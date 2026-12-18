"""Replay measured CLINC150 decisions without running a local language model."""

import json
from pathlib import Path

import pytest

from routebench.evaluation import paired_interval
from routebench.routing import Decision


@pytest.mark.parametrize("baseline", ["local", "gated"])
def test_seeded_interval_is_invariant_to_paired_row_order(baseline):
    report = Path(__file__).parents[1] / "reports" / "clinc150-cpu.json"
    rows = json.loads(report.read_text(encoding="utf-8"))["paired_sample"]["rows"]

    def replay(records):
        return paired_interval(
            [row["gold"] for row in records],
            [Decision(**row[baseline]) for row in records],
            [Decision(**row["cascade"]) for row in records],
        )

    original = replay(rows)
    assert original["low95"] < original["delta_candidate_minus_baseline"] < original["high95"]
    assert original == replay(rows[::-1])
