
"""Detection and description of missing observations in recordings."""

import math
from dataclasses import dataclass
from statistics import median

from iot_reduction.domain.models import Recording


@dataclass(frozen=True, slots=True)
class Gap:
    """A sequence of expected but unobserved samples."""

    position: int
    start_time: float
    duration: float
    missing_samples: int
    observed_interval: float
    is_large: bool


@dataclass(frozen=True, slots=True)
class GapSummary:
    """Gap detection report for one recording."""

    recording_name: str
    nominal_interval: float | None
    gaps: tuple[Gap, ...]

    @property
    def total_gaps(self) -> int:
        return len(self.gaps)

    @property
    def total_missing_samples(self) -> int:
        return sum(gap.missing_samples for gap in self.gaps)

    @property
    def large_gaps(self) -> tuple[Gap, ...]:
        return tuple(gap for gap in self.gaps if gap.is_large)


def detect_gaps(
    recording: Recording,
    large_gap_factor: float = 5.0,
) -> GapSummary:
    """Detect missing observations without modifying the recording.

    The nominal interval is estimated using the median difference
    between consecutive timestamps.

    A gap is detected when the observed interval is greater than
    the nominal interval.

    A gap is considered large when its observed interval is strictly
    greater than large_gap_factor * nominal_interval.

    The position identifies the sample immediately preceding the gap.
    start_time identifies the expected timestamp of the first missing
    sample. duration represents the total duration of missing samples.
    """

    if not math.isfinite(large_gap_factor) or large_gap_factor <= 1:
        raise ValueError("large_gap_factor must be finite and greater than 1.")

    timestamps = tuple(sample.timestamp for sample in recording.samples)

    if len(timestamps) < 2:
        return GapSummary(
            recording_name=recording.name,
            nominal_interval=None,
            gaps=(),
        )

    intervals = tuple(
        current - previous
        for previous, current in zip(timestamps, timestamps[1:])
    )

    nominal_interval = median(intervals)
    gaps: list[Gap] = []

    for position, observed_interval in enumerate(intervals):
        if math.isclose(
            observed_interval,
            nominal_interval,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            continue

        missing_samples = max(
            1,
            round(observed_interval / nominal_interval) - 1,
        )

        gaps.append(
            Gap(
                position=position,
                start_time=timestamps[position] + nominal_interval,
                duration=missing_samples * nominal_interval,
                missing_samples=missing_samples,
                observed_interval=observed_interval,
                is_large=(
                    observed_interval > large_gap_factor * nominal_interval
                ),
            )
        )

    return GapSummary(
        recording_name=recording.name,
        nominal_interval=nominal_interval,
        gaps=tuple(gaps),
    )
