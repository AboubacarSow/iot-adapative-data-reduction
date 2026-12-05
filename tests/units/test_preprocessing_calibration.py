import os
from pathlib import Path

import pytest

from iot_reduction.domain.models import GroundTruth, Recording, Sample
from iot_reduction.ingestion.skab import SKABDataSource
from iot_reduction.preprocessing.calibration import (
    ContaminatedCalibrationError,
    DetectorCalibrationSplit,
    check_calibration_is_normal,
    split_detector_calibration,
    streaming_ground_truth,
)


@pytest.fixture
def recording():
    return Recording(
        name="test/recording",
        channels=("Temperature", "Pressure"),
        samples=tuple(
            Sample(timestamp=float(i), values=(20.0 + i, 1.0 + i)) for i in range(10)
        ),
    )


@pytest.fixture
def ground_truth():
    return GroundTruth(
        recording_name="test/recording",
        labels=(False, False, False, False, True, True, False, False, False, False),
    )


# ===========================================================================
# split_detector_calibration
# ===========================================================================

def test_split_uses_a_fixed_number_of_calibration_samples(recording):
    result = split_detector_calibration(recording, calibration_samples=3)

    assert isinstance(result, DetectorCalibrationSplit)
    assert len(result.calibration.samples) == 3
    assert len(result.streaming.samples) == 7


def test_calibration_length_does_not_depend_on_recording_length(recording):
    longer = Recording(
        name="test/longer",
        channels=recording.channels,
        samples=tuple(Sample(float(i), (1.0, 2.0)) for i in range(50)),
    )

    assert len(split_detector_calibration(recording, 4).calibration.samples) == 4
    assert len(split_detector_calibration(longer, 4).calibration.samples) == 4


def test_split_preserves_name_and_channels(recording):
    result = split_detector_calibration(recording, 3)

    for part in (result.calibration, result.streaming):
        assert part.name == recording.name
        assert part.channels == recording.channels


def test_split_preserves_order_and_every_sample(recording):
    result = split_detector_calibration(recording, 3)

    assert result.calibration.samples == recording.samples[:3]
    assert result.streaming.samples == recording.samples[3:]
    assert result.calibration.samples + result.streaming.samples == recording.samples


def test_streaming_part_keeps_the_original_timestamps(recording):
    result = split_detector_calibration(recording, 3)

    assert result.calibration.samples[-1].timestamp == 2.0
    assert result.streaming.samples[0].timestamp == 3.0


def test_streaming_part_can_hold_a_single_sample(recording):
    result = split_detector_calibration(recording, calibration_samples=9)

    assert len(result.streaming.samples) == 1


@pytest.mark.parametrize("calibration_samples", [10, 11, 1000])
def test_rejects_a_calibration_that_leaves_no_streaming_part(recording, calibration_samples):
    with pytest.raises(ValueError, match="needs more than"):
        split_detector_calibration(recording, calibration_samples)


@pytest.mark.parametrize("calibration_samples", [0, -1])
def test_rejects_non_positive_calibration_samples(recording, calibration_samples):
    with pytest.raises(ValueError, match="at least 1"):
        split_detector_calibration(recording, calibration_samples)


@pytest.mark.parametrize("calibration_samples", [2.5, 3.0, "3", None, True])
def test_rejects_non_integer_calibration_samples(recording, calibration_samples):
    with pytest.raises(TypeError, match="integer"):
        split_detector_calibration(recording, calibration_samples)


# ===========================================================================
# streaming_ground_truth
# ===========================================================================

def test_streaming_ground_truth_drops_the_calibration_labels(ground_truth):
    result = streaming_ground_truth(ground_truth, 3)

    assert result.recording_name == ground_truth.recording_name
    assert result.labels == ground_truth.labels[3:]


def test_streaming_ground_truth_is_aligned_with_the_streaming_recording(recording, ground_truth):
    split = split_detector_calibration(recording, 3)

    assert len(streaming_ground_truth(ground_truth, 3).labels) == len(split.streaming.samples)


def test_streaming_ground_truth_needs_more_labels_than_calibration_samples(ground_truth):
    with pytest.raises(ValueError, match="more than"):
        streaming_ground_truth(ground_truth, 10)


# ===========================================================================
# check_calibration_is_normal
# ===========================================================================

def test_accepts_a_normal_calibration_part(ground_truth):
    check_calibration_is_normal(ground_truth, calibration_samples=4)


def test_the_first_anomaly_is_the_boundary_of_a_clean_calibration(ground_truth):
    # The first anomaly is at index 4: 4 calibration samples are clean, 5 are not.
    check_calibration_is_normal(ground_truth, calibration_samples=4)

    with pytest.raises(ContaminatedCalibrationError):
        check_calibration_is_normal(ground_truth, calibration_samples=5)


def test_contamination_error_names_the_recording_the_count_and_the_first_index(ground_truth):
    with pytest.raises(ContaminatedCalibrationError) as error:
        check_calibration_is_normal(ground_truth, calibration_samples=6)

    message = str(error.value)
    assert "test/recording" in message
    assert "2 anomalous samples" in message
    assert "index 4" in message


def test_contamination_error_is_a_value_error():
    assert issubclass(ContaminatedCalibrationError, ValueError)


def test_calibration_larger_than_the_labels_is_a_plain_value_error(ground_truth):
    with pytest.raises(ValueError, match="exceeds") as error:
        check_calibration_is_normal(ground_truth, calibration_samples=11)

    assert not isinstance(error.value, ContaminatedCalibrationError)


def test_check_rejects_invalid_calibration_samples(ground_truth):
    with pytest.raises(ValueError, match="at least 1"):
        check_calibration_is_normal(ground_truth, 0)
    with pytest.raises(TypeError, match="integer"):
        check_calibration_is_normal(ground_truth, 2.0)


# ===========================================================================
# Real data (skipped when the dataset is not available)
# ===========================================================================

REAL_ROOT = Path(os.environ.get("SKAB_DATA_DIR", "data/raw/skab"))
needs_dataset = pytest.mark.skipif(
    not REAL_ROOT.is_dir(), reason="SKAB dataset not found (set SKAB_DATA_DIR)."
)


def _contaminated_recordings(calibration_samples):
    source = SKABDataSource(REAL_ROOT)
    found = []
    for name in source.list_recordings():
        if name.startswith("anomaly-free"):
            continue
        recording, truth = source.load(name)
        split_detector_calibration(recording, calibration_samples)  # long enough
        try:
            check_calibration_is_normal(truth, calibration_samples)
        except ContaminatedCalibrationError:
            found.append(name)
    return found


@needs_dataset
def test_real_skab_a_calibration_of_100_samples_is_clean_for_every_recording():
    assert _contaminated_recordings(100) == []


@needs_dataset
def test_real_skab_a_calibration_of_300_samples_is_contaminated_only_for_other_2():
    assert _contaminated_recordings(300) == ["other/2"]