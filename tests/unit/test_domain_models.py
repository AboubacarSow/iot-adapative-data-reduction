
from dataclasses import FrozenInstanceError, fields
import math

import pytest

from iot_reduction.domain.models import (
    GroundTruth,
    Recording,
    Sample,
)



# Fixtures


@pytest.fixture
def valid_samples():
    return (
        Sample(timestamp=0.0, values=(20.1, 35.2)),
        Sample(timestamp=1.0, values=(20.3, 35.4)),
        Sample(timestamp=2.0, values=(20.5, 35.6)),
    )


@pytest.fixture
def valid_recording(valid_samples):
    return Recording(
        name="recording-001",
        channels=("temperature", "humidity"),
        samples=valid_samples,
    )



# Sample tests

def test_sample_creation():
    sample = Sample(
        timestamp=1.5,
        values=(20.1, 35.2, 101.3),
    )

    assert sample.timestamp == 1.5
    assert sample.values == (20.1, 35.2, 101.3)


def test_sample_accepts_single_channel():
    sample = Sample(timestamp=0.0, values=(20.1,))

    assert len(sample.values) == 1



def test_sample_requires_at_least_one_channel():
    with pytest.raises(ValueError, match="at least one channel"):
        Sample(timestamp=1.0, values=())


@pytest.mark.parametrize(
    "timestamp",
    [math.nan, math.inf, -math.inf],
)
def test_sample_rejects_non_finite_timestamp(timestamp):
    with pytest.raises(ValueError, match="Timestamp must be finite"):
        Sample(timestamp=timestamp, values=(20.1,))


@pytest.mark.parametrize(
    "value",
    [math.nan, math.inf, -math.inf],
)
def test_sample_rejects_non_finite_channel_values(value):
    with pytest.raises(ValueError, match="Channel values must be finite"):
        Sample(timestamp=1.0, values=(20.1, value))


def test_sample_is_immutable():
    sample = Sample(timestamp=1.0, values=(20.1,))
    with pytest.raises(FrozenInstanceError):
        sample.timestamp = 2.0


def test_sample_values_are_immutable():
    sample = Sample(timestamp=1.0, values=(20.1, 35.2))

    assert isinstance(sample.values, tuple)
    with pytest.raises(TypeError):
        sample.values[0] = 99.0
   
   

def test_sample_has_no_label_field():
    assert {f.name for f in fields(Sample)} == {"timestamp", "values"}

# Recording tests


def test_recording_creation(valid_samples):
    recording = Recording(
        name="recording-001",
        channels=("temperature", "humidity"),
        samples=valid_samples,
    )

    assert recording.name == "recording-001"
    assert recording.channels == ("temperature", "humidity")
    assert recording.samples == valid_samples


def test_recording_rejects_empty_sample_sequence():
    with pytest.raises(ValueError, match="Recording must have at least one sample"):
        Recording(
            name="empty-recording",
            channels=("temperature",),
            samples=(),
        )


def test_recording_requires_non_empty_name(valid_samples):
    with pytest.raises(ValueError, match="Recording name cannot be empty"):
        Recording(
            name="",
            channels=("temperature", "humidity"),
            samples=valid_samples,
        )


def test_recording_rejects_whitespace_name(valid_samples):
    with pytest.raises(ValueError, match="Recording name cannot be empty"):
        Recording(
            name="   ",
            channels=("temperature", "humidity"),
            samples=valid_samples,
        )


def test_recording_requires_at_least_one_channel(valid_samples):
    with pytest.raises(ValueError, match="Channel names"):
        Recording(
            name="recording-001",
            channels=(),
            samples=valid_samples,
        )


def test_recording_requires_unique_channel_names(valid_samples):
    with pytest.raises(ValueError, match="Channel names"):
        Recording(
            name="recording-001",
            channels=("temperature", "temperature"),
            samples=valid_samples,
        )


def test_recording_rejects_empty_channel_names(valid_samples):
    with pytest.raises(ValueError, match="Channel names"):
        Recording(
            name="recording-001",
            channels=("temperature", ""),
            samples=valid_samples,
        )


def test_recording_rejects_whitespace_channel_names(valid_samples):
    with pytest.raises(ValueError, match="Channel names"):
        Recording(
            name="recording-001",
            channels=("temperature", "   "),
            samples=valid_samples,
        )


def test_recording_rejects_sample_with_incorrect_width():
    sample = Sample(timestamp=0.0, values=(20.1,))

    with pytest.raises(ValueError, match="Sample width"):
        Recording(
            name="recording-001",
            channels=("temperature", "humidity"),
            samples=(sample,),
        )


def test_recording_rejects_sample_with_too_many_values():
    sample = Sample(timestamp=0.0, values=(20.1, 35.2, 101.3))

    with pytest.raises(ValueError, match="Sample width"):
        Recording(
            name="recording-001",
            channels=("temperature", "humidity"),
            samples=(sample,),
        )


def test_recording_requires_strictly_increasing_timestamps():
    samples = (
        Sample(timestamp=0.0, values=(20.1,)),
        Sample(timestamp=1.0, values=(20.2,)),
        Sample(timestamp=1.0, values=(20.3,)),
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        Recording(
            name="recording-001",
            channels=("temperature",),
            samples=samples,
        )


def test_recording_rejects_decreasing_timestamps():
    samples = (
        Sample(timestamp=2.0, values=(20.1,)),
        Sample(timestamp=1.0, values=(20.2,)),
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        Recording(
            name="recording-001",
            channels=("temperature",),
            samples=samples,
        )


def test_recording_accepts_strictly_increasing_timestamps():
    samples = (
        Sample(timestamp=0.0, values=(20.1,)),
        Sample(timestamp=0.5, values=(20.2,)),
        Sample(timestamp=1.0, values=(20.3,)),
    )

    recording = Recording(
        name="recording-001",
        channels=("temperature",),
        samples=samples,
    )

    assert len(recording.samples) == 3


def test_recording_is_immutable(valid_recording):
    with pytest.raises(FrozenInstanceError):
        valid_recording.name = "modified-recording"


def test_recording_channels_are_immutable(valid_recording):
    with pytest.raises(FrozenInstanceError):
        valid_recording.channels = ("pressure",)



# GroundTruth tests


def test_ground_truth_creation():
    ground_truth = GroundTruth(
        recording_name="recording-001",
        labels=(False, False, True, False),
    )

    assert ground_truth.recording_name == "recording-001"
    assert ground_truth.labels == (False, False, True, False)


def test_ground_truth_accepts_all_normal_labels():
    ground_truth = GroundTruth(
        recording_name="recording-001",
        labels=(False, False, False),
    )

    assert all(label is False for label in ground_truth.labels)


def test_ground_truth_accepts_all_anomalous_labels():
    ground_truth = GroundTruth(
        recording_name="recording-001",
        labels=(True, True, True),
    )

    assert all(label is True for label in ground_truth.labels)


def test_ground_truth_accepts_empty_labels():
    with pytest.raises(ValueError):
        GroundTruth(
            recording_name="empty-recording",
            labels=(),
        )


def test_ground_truth_is_immutable():
    ground_truth = GroundTruth(
        recording_name="recording-001",
        labels=(False, True),
    )

    with pytest.raises(FrozenInstanceError):
        ground_truth.recording_name = "modified-recording"


def test_ground_truth_labels_are_immutable():
    ground_truth = GroundTruth(
        recording_name="recording-001",
        labels=(False, True),
    )

    with pytest.raises(FrozenInstanceError):
        ground_truth.labels = (True, False)



