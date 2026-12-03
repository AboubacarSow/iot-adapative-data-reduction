import os
from pathlib import Path

import pytest

from iot_reduction.domain.models import Recording, Sample
from iot_reduction.ingestion.skab import SKABDataSource
from iot_reduction.preprocessing.gaps import detect_gaps


@pytest.fixture
def make_recording():
    """Factory for creating synthetic single-channel recordings."""

    def _make(timestamps):
        samples = tuple(
            Sample(timestamp=float(timestamp), values=(20.0 + index,))
            for index, timestamp in enumerate(timestamps)
        )
        return Recording(name="test/recording", channels=("Temperature",), samples=samples)

    return _make


# Basic detection

def test_detect_gaps_with_regular_timestamps(make_recording):
    report = detect_gaps(make_recording([0, 1, 2, 3, 4]))

    assert report.nominal_interval == 1.0
    assert report.gaps == ()
    assert report.total_gaps == 0
    assert report.total_missing_samples == 0
    assert report.large_gaps == ()
    assert report.missing_ratio == 0.0


def test_detect_single_missing_sample(make_recording):
    report = detect_gaps(make_recording([0, 1, 2, 4, 5]))

    assert report.total_gaps == 1
    assert report.total_missing_samples == 1
    gap = report.gaps[0]
    assert gap.position == 2
    assert gap.start_time == 3.0
    assert gap.duration == 1.0
    assert gap.missing_samples == 1
    assert gap.observed_interval == 2.0
    assert not gap.is_large


def test_detect_multiple_missing_samples(make_recording):
    report = detect_gaps(make_recording([0, 1, 5, 6]))

    assert report.total_gaps == 1
    assert report.total_missing_samples == 3
    gap = report.gaps[0]
    assert gap.position == 1
    assert gap.start_time == 2.0
    assert gap.duration == 3.0
    assert gap.missing_samples == 3
    assert gap.observed_interval == 4.0


def test_several_gaps_are_summed(make_recording):
    report = detect_gaps(make_recording([0, 1, 3, 4, 7, 8]))

    assert report.total_gaps == 2
    assert report.total_missing_samples == 1 + 2


# Nominal interval

def test_nominal_interval_uses_median(make_recording):
    report = detect_gaps(make_recording([0, 1, 2, 4, 5, 6, 16, 17]))

    assert report.nominal_interval == 1.0
    assert report.total_gaps == 2
    assert report.total_missing_samples == 10


def test_explicit_nominal_interval_overrides_the_estimate(make_recording):
    # More than half of the intervals are gaps, so the median (2.0) is wrong.
    timestamps = [0, 2, 4, 6, 7]

    assert detect_gaps(make_recording(timestamps)).total_gaps == 0

    report = detect_gaps(make_recording(timestamps), nominal_interval=1.0)
    assert report.nominal_interval == 1.0
    assert report.total_gaps == 3
    assert report.total_missing_samples == 3


# Tolerance: jitter and short intervals are not gaps

def test_timing_jitter_is_not_a_gap(make_recording):
    report = detect_gaps(make_recording([0, 1.02, 1.98, 3.05, 4.0, 5.01]))

    assert report.gaps == ()


def test_interval_shorter_than_nominal_is_not_a_gap(make_recording):
    report = detect_gaps(make_recording([0, 1, 2, 2.4, 3.4, 4.4]))

    assert report.gaps == ()


def test_tolerance_boundary(make_recording):
    assert detect_gaps(make_recording([0, 1, 2, 3.4])).gaps == ()
    assert detect_gaps(make_recording([0, 1, 2, 3.5])).gaps == ()  # exactly 1.5x: not a gap

    report = detect_gaps(make_recording([0, 1, 2, 3.6]))
    assert report.total_gaps == 1
    assert report.gaps[0].missing_samples == 1


def test_half_way_ratio_rounds_up(make_recording):
    # An interval of 2.5 nominal steps is counted as 2 missing samples (no banker's rounding).
    report = detect_gaps(make_recording([0, 1, 2, 4.5, 5.5]))

    assert report.gaps[0].missing_samples == 2


# Large gaps

def test_detect_large_gap(make_recording):
    report = detect_gaps(make_recording([0, 1, 2, 10, 11]))

    assert report.total_gaps == 1
    assert len(report.large_gaps) == 1
    assert report.gaps[0].is_large


def test_large_gap_threshold_is_configurable(make_recording):
    report = detect_gaps(make_recording([0, 1, 2, 10, 11]), large_gap_factor=10.0)

    assert report.total_gaps == 1
    assert report.large_gaps == ()
    assert report.large_gap_factor == 10.0


def test_large_gap_boundary_is_strict(make_recording):
    exactly_5x = detect_gaps(make_recording([0, 1, 2, 7, 8]))
    six_x = detect_gaps(make_recording([0, 1, 2, 8, 9]))

    assert exactly_5x.total_gaps == 1 and exactly_5x.large_gaps == ()
    assert len(six_x.large_gaps) == 1


# Counts and ratios

def test_missing_ratio(make_recording):
    report = detect_gaps(make_recording([0, 1, 3, 4]))

    assert report.observed_samples == 4
    assert report.total_missing_samples == 1
    assert report.missing_ratio == pytest.approx(1 / 5)


def test_summary_preserves_recording_name(make_recording):
    recording = make_recording([0, 1, 3])

    assert detect_gaps(recording).recording_name == recording.name


# Degenerate recordings

def test_single_sample_recording_has_no_gaps(make_recording):
    report = detect_gaps(make_recording([0]))

    assert report.nominal_interval is None
    assert report.observed_samples == 1
    assert report.gaps == ()


def test_single_sample_recording_keeps_explicit_nominal_interval(make_recording):
    report = detect_gaps(make_recording([0]), nominal_interval=1.0)

    assert report.nominal_interval == 1.0
    assert report.gaps == ()


def test_single_sample_recording_has_no_gaps():
    recording = Recording(name="test/empty", channels=("Temperature",), samples=(Sample(timestamp=0, values=(20.0,)),))

    report = detect_gaps(recording)

    assert report.nominal_interval is None
    assert report.observed_samples == 1
    assert report.gaps == ()
    assert report.missing_ratio == 0.0


# Invalid parameters

@pytest.mark.parametrize("factor", [1.0, 0.0, -1.0, float("inf"), float("-inf"), float("nan")])
def test_invalid_large_gap_factor_raises_error(make_recording, factor):
    with pytest.raises(ValueError, match="large_gap_factor"):
        detect_gaps(make_recording([0, 1, 2, 10]), large_gap_factor=factor)


@pytest.mark.parametrize("tolerance", [0.0, 0.49, -1.0, float("inf"), float("nan")])
def test_invalid_tolerance_raises_error(make_recording, tolerance):
    with pytest.raises(ValueError, match="tolerance"):
        detect_gaps(make_recording([0, 1, 2, 10]), tolerance=tolerance)


def test_tolerance_larger_than_large_gap_threshold_raises_error(make_recording):
    with pytest.raises(ValueError, match="tolerance"):
        detect_gaps(make_recording([0, 1, 2, 10]), large_gap_factor=2.0, tolerance=1.5)


@pytest.mark.parametrize("nominal", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_nominal_interval_raises_error(make_recording, nominal):
    with pytest.raises(ValueError, match="nominal_interval"):
        detect_gaps(make_recording([0, 1, 2, 10]), nominal_interval=nominal)


# Real data (skipped when the dataset is not available)

REAL_ROOT = Path(os.environ.get("SKAB_DATA_DIR", "data/raw/skab"))


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="SKAB dataset not found (set SKAB_DATA_DIR).")
def test_real_skab_gap_statistics_match_the_dataset_profile():
    source = SKABDataSource(REAL_ROOT)
    labelled = [name for name in source.list_recordings() if not name.startswith("anomaly-free")]
    summaries = [detect_gaps(source.load(name)[0]) for name in labelled]

    assert len(summaries) == 34
    assert {s.nominal_interval for s in summaries} == {1.0}
    assert sum(s.total_gaps for s in summaries) == 1993
    assert sum(s.total_missing_samples for s in summaries) == 2667
    assert sum(len(s.large_gaps) for s in summaries) == 9
    assert all(s.total_gaps > 0 for s in summaries)  # every labelled file has gaps

    observed = sum(s.observed_samples for s in summaries)
    assert 2667 / (observed + 2667) == pytest.approx(0.0666, abs=1e-3)


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="SKAB dataset not found (set SKAB_DATA_DIR).")
def test_real_anomaly_free_recording_has_only_single_sample_gaps():
    report = detect_gaps(SKABDataSource(REAL_ROOT).load("anomaly-free/anomaly-free")[0])

    assert report.total_gaps == 556
    assert report.total_missing_samples == 556
    assert report.large_gaps == ()