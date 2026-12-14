"""Regression tests for empty-side bias in matching one-sided events."""

import pytest

from experiments.run_experiments import _event_similarity, score_events_detailed


def ev(kind, before=(), after=(), ts=10):
    return {
        "type": kind,
        "time": ts,
        "before": [set(before)] if before else [],
        "after": [set(after)] if after else [],
    }


@pytest.mark.parametrize("kind,side", [("birth", "after"), ("death", "before")])
def test_one_sided_jaccard(kind, side):
    ref = ev(kind, **{side: range(10)})
    disjoint = ev(kind, **{side: range(10, 20)})
    equal = ev(kind, **{side: range(10)})
    borderline = ev(kind, ts=8, **{side: range(3)})
    weak = ev(kind, **{side: range(2)})
    far = ev(kind, ts=13, **{side: range(10)})
    assert _event_similarity(ref, disjoint) == 0
    assert _event_similarity(ref, equal) == 1
    assert _event_similarity(ref, borderline) == pytest.approx(0.30)
    assert _event_similarity(ev(kind), ev(kind)) == 0
    for pred in (disjoint, weak, far):
        assert score_events_detailed([pred], [ref])["tp"] == 0
    result = score_events_detailed([borderline], [ref])
    assert (result["tp"], result["mean_delay"]) == (1, 2)
    assert score_events_detailed([borderline, equal], [ref])["mean_delay"] == 0


@pytest.mark.parametrize("kind", ["split", "merge", "shrink"])
def test_two_sided_jaccard_and_type(kind):
    a, b = ev(kind, (1, 2), (3, 4)), ev(kind, (1,), (3, 5))
    assert _event_similarity(a, b) == pytest.approx((1 / 2 + 1 / 3) / 2)
    assert _event_similarity(a, ev("birth", after=(3, 4))) == 0
