
import pytest

from iot_reduction.domain.models import Recording, Sample
from iot_reduction.preprocessing.gaps import detect_gaps


@pytest.fixture
def make_recording():
    """Factory for creating synthetic recordings."""

    def _make(timestamps):
        samples = tuple(
            Sample(timestamp=float(timestamp), values=(20.0 + index,))
            for index, timestamp in enumerate(timestamps)
        )

        return Recording(
            name="test/recording",
            channels=("Temperature",),
            samples=samples,
        )

    return _make


def test_detect_gaps_with_regular_timestamps(make_recording):
    recording = make_recording([0, 1, 2, 3, 4])

    report = detect_gaps(recording)

    assert report.nominal_interval == 1.0
    assert report.gaps == ()
    assert report.total_gaps == 0
    assert report.total_missing_samples == 0
    assert report.large_gaps == ()


def test_detect_single_missing_sample(make_recording):
    recording = make_recording([0, 1, 2, 4, 5])

    report = detect_gaps(recording)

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
    recording = make_recording([0, 1, 5, 6])

    report = detect_gaps(recording)

    assert report.total_gaps == 1
    assert report.total_missing_samples == 3

    gap = report.gaps[0]

    assert gap.position == 1
    assert gap.start_time == 2.0
    assert gap.duration == 3.0
    assert gap.missing_samples == 3
    assert gap.observed_interval == 4.0


def test_detect_large_gap(make_recording):
    recording = make_recording([0, 1, 2, 10, 11])

    report = detect_gaps(recording)

    assert report.nominal_interval == 1.0
    assert report.total_gaps == 1
    assert len(report.large_gaps) == 1
    assert report.gaps[0].is_large


def test_large_gap_threshold_is_configurable(make_recording):
    recording = make_recording([0, 1, 2, 10, 11])

    report = detect_gaps(recording, large_gap_factor=10.0)

    assert report.total_gaps == 1
    assert report.large_gaps == ()


def test_nominal_interval_uses_median(make_recording):
    recording = make_recording([0, 1, 2, 4, 5, 6, 16, 17])

    report = detect_gaps(recording)

    assert report.nominal_interval == 1.0
    assert report.total_gaps == 2
    assert report.total_missing_samples == 10


def test_single_sample_recording_has_no_gaps(make_recording):
    recording = make_recording([0])

    report = detect_gaps(recording)

    assert report.nominal_interval is None
    assert report.gaps == ()
    assert report.total_gaps == 0
    assert report.total_missing_samples == 0


@pytest.mark.parametrize(
    "factor",
    [
        1.0,
        0.0,
        -1.0,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_large_gap_factor_raises_error(make_recording, factor):
    recording = make_recording([0, 1, 2, 10])

    with pytest.raises(ValueError, match="large_gap_factor"):
        detect_gaps(recording, large_gap_factor=factor)


def test_gap_summary_preserves_recording_name(make_recording):
    recording = make_recording([0, 1, 3])

    report = detect_gaps(recording)

    assert report.recording_name == recording.name


def test_gap_detection_does_not_modify_recording(make_recording):
    recording = make_recording([0, 1, 2, 4, 5])

    original_samples = recording.samples

    detect_gaps(recording)

    assert recording.samples is original_samples
