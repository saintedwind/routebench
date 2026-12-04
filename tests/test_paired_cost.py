"""Independent cost examples for the paired, stratified interval contract."""

import pytest

from routebench.data import OUTSIDE
from routebench.evaluation import paired_interval
from routebench.routing import Decision


@pytest.mark.parametrize("reverse,expected", [(False, 2.75), (True, -2.75)])
def test_cost_direction_and_unequal_stratum_weights(reverse, expected):
    # Three in-scope reviews cost 1 each; one false OOS acceptance costs 8.
    # Candidate-minus-baseline sample mean is (3 * 1 + 8) / 4, not a
    # macro average of the two strata. Constant within-stratum differences
    # make every bootstrap replicate equal to that independently known mean.
    labels = ["banking"] * 3 + [OUTSIDE]
    correct = [Decision(label, "linear") for label in labels]
    costly = [Decision(None, "review")] * 3 + [Decision("banking", "local")]
    baseline, candidate = (costly, correct) if reverse else (correct, costly)
    result = paired_interval(labels, baseline, candidate, resamples=31)
    assert result["delta_candidate_minus_baseline"] == expected
    assert result["low95"] == expected
    assert result["high95"] == expected


def test_pairing_preserves_zero_difference_for_identical_imperfect_predictions():
    labels = ["banking", "banking", OUTSIDE, OUTSIDE]
    predictions = [
        Decision(None, "review"),
        Decision("travel", "linear"),
        Decision("banking", "local"),
        Decision(OUTSIDE, "linear"),
    ]
    result = paired_interval(labels, predictions, predictions, resamples=31)
    assert result["delta_candidate_minus_baseline"] == 0
    assert result["low95"] == result["high95"] == 0
