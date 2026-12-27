from copy import deepcopy

import pytest

from scripts.benchmark_dependency_updates import compare


@pytest.fixture
def baseline():
    return {
        "platform": "macOS-arm64",
        "python": "3.12.7",
        "backend": "parakeet",
        "model": "parakeet-tdt",
        "revision": "test-revision",
        "first_ms": 550,
        "peak_rss_mib": 800,
        "clips": [{"clip": "speech.wav", "sha256": "unchanged", "warm_ms": [98, 100, 102]}],
    }


@pytest.mark.parametrize(
    ("candidate_samples", "candidate_rss", "expected"),
    [
        ([95, 97, 101], 810, 0),
        ([111, 115, 117], 810, 0),
        ([123, 130, 132], 810, 1),
        ([100, 101, 102], 900, 1),
    ],
)
def test_compare_applies_latency_and_memory_budgets(
    baseline, candidate_samples, candidate_rss, expected
):
    candidate = deepcopy(baseline)
    candidate["clips"][0]["warm_ms"] = candidate_samples
    candidate["peak_rss_mib"] = candidate_rss

    assert compare(baseline, candidate, max_percent=10, min_ms=20) == expected


def test_compare_requires_the_same_audio(baseline):
    candidate = deepcopy(baseline)
    candidate["clips"][0]["sha256"] = "different"

    with pytest.raises(ValueError, match="PCM differs"):
        compare(baseline, candidate, max_percent=10, min_ms=20)
