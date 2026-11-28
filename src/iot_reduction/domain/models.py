import math
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Sample:
    """One multichannel measurement produced by the sensor node.

    It deliberately has no label field: this is the only object the edge receives.
    """

    timestamp: float              # seconds since the first sample of the recording
    values: tuple[float, ...]     # one value per channel, in the recording's channel order

    def __post_init__(self) -> None:
        if not math.isfinite(self.timestamp):
            raise ValueError("Timestamp must be finite.")
        if self.timestamp < 0:
            raise ValueError("Timestamp must be non-negative.")
        if len(self.values) == 0:
            raise ValueError("A sample needs at least one channel.")
        if not all(math.isfinite(v) for v in self.values):
            raise ValueError("Channel values must be finite.")


@dataclass(frozen=True, slots=True)
class Recording:
    """An ordered sequence of samples with its channel names."""

    name: str
    channels: tuple[str, ...]
    samples: tuple[Sample, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Recording name cannot be empty.")
        if (
            not self.channels
            or any(not channel.strip() for channel in self.channels)
            or len(set(self.channels)) != len(self.channels)
        ):
            raise ValueError("Channel names must be non-empty and unique.")
        if len(self.samples) == 0:
            raise ValueError("Recording must have at least one sample.")
        previous = -math.inf
        for sample in self.samples:
            if len(sample.values) != len(self.channels):
                raise ValueError("Sample width does not match the channel list.")
            if sample.timestamp <= previous:
                raise ValueError("Timestamps must be strictly increasing.")
            previous = sample.timestamp


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """Anomaly labels for one recording, one per sample. Used by evaluation only."""

    recording_name: str
    labels: tuple[bool, ...]

    def __post_init__(self) -> None:
        if not self.recording_name.strip():
            raise ValueError("Recording name cannot be empty.")
        if len(self.labels) == 0:
            raise ValueError("Ground truth must have at least one label.")
        if not all(isinstance(label, bool) for label in self.labels):
            raise ValueError("Labels must be boolean values.")