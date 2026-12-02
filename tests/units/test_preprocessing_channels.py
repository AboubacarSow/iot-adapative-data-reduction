
import pytest

from iot_reduction.domain.models import Recording, Sample
from iot_reduction.preprocessing.channels import select_channels


@pytest.fixture
def recording():
    return Recording(
        name="test/recording",
        channels=("Temperature", "Pressure", "Voltage"),
        samples=(
            Sample(timestamp=1.0, values=(20.5, 1.2, 220.0)),
            Sample(timestamp=2.0, values=(21.0, 1.3, 221.0)),
            Sample(timestamp=3.0, values=(21.5, 1.4, 222.0)),
        ),
    )


def test_selects_requested_channels(recording):
    result = select_channels(
        recording,
        ("Temperature", "Voltage"),
    )

    assert result.channels == ("Temperature", "Voltage")
    assert result.samples == (
        Sample(timestamp=1.0, values=(20.5, 220.0)),
        Sample(timestamp=2.0, values=(21.0, 221.0)),
        Sample(timestamp=3.0, values=(21.5, 222.0)),
    )


def test_preserves_requested_channel_order(recording):
    result = select_channels(
        recording,
        ("Voltage", "Temperature"),
    )

    assert result.channels == ("Voltage", "Temperature")
    assert result.samples[0].values == (220.0, 20.5)


def test_preserves_recording_name_and_timestamps(recording):
    result = select_channels(recording, ("Pressure",))

    assert result.name == recording.name
    assert tuple(s.timestamp for s in result.samples) == (
        1.0, 2.0, 3.0
    )


def test_selecting_all_channels_preserves_measurements(recording):
    result = select_channels(
        recording,
        recording.channels,
    )

    assert result == recording


def test_rejects_empty_selection(recording):
    with pytest.raises(ValueError, match="At least one channel"):
        select_channels(recording, ())


def test_rejects_duplicate_channels(recording):
    with pytest.raises(ValueError, match="duplicates"):
        select_channels(
            recording,
            ("Temperature", "Temperature"),
        )


def test_rejects_unknown_channels(recording):
    with pytest.raises(ValueError, match="Unknown channels"):
        select_channels(
            recording,
            ("Temperature", "Humidity"),
        )


def test_does_not_modify_original_recording(recording):
    original_channels = recording.channels
    original_samples = recording.samples

    select_channels(recording, ("Temperature",))

    assert recording.channels == original_channels
    assert recording.samples == original_samples
