"""Detection and description of missing observations in recordings.

Gaps are only detected and reported. They are never filled, interpolated or removed: a sample
that the source never produced must not be confused with a sample the edge chose not to transmit.
"""
import math
from dataclasses import dataclass
from statistics import median

from iot_reduction.domain.models import Recording


# Below 0.5 an interval flagged as a gap could round to zero missing samples.
MIN_TOLERANCE = 0.5

@dataclass(frozen=True, slots=True)
class Gap:
    """A sequence of expected but unobserved samples.
    
    position: index of the observed sample immediately preceding the gap.
    start_time: expected timestamp of the first missing sample.
    duration: total duration covered by the missing samples.
    observed_interval: time between the two observed samples surrounding the gap.
    
    """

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
    observed_samples: int
    large_gap_factor: float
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

    @property
    def missing_ratio(self) -> float:
        """Missing samples as a share of the samples that should have existed."""
        expected = self.observed_samples + self.total_missing_samples
        return self.total_missing_samples / expected if expected else 0.0


def detect_gaps(
    recording: Recording,
    large_gap_factor: float = 5.0,
    tolerance: float = 0.5,
    nominal_interval: float | None = None,
) -> GapSummary:
    """Detect missing observations without modifying the recording.

        nominal_interval: expected time between samples. If None, it is estimated as the median of
        the intervals between consecutive timestamps (robust to gaps, unless more than half of
        the intervals are gaps; pass it explicitly in that case).

        tolerance: an interval is a gap only if it is strictly greater than
        nominal_interval * (1 + tolerance). This absorbs timing jitter and ignores intervals
        shorter than nominal.

        large_gap_factor: a gap is large if its observed interval is strictly greater than
        large_gap_factor * nominal_interval.
    """

    if not math.isfinite(large_gap_factor) or large_gap_factor <= 1:
        raise ValueError("large_gap_factor must be finite and greater than 1.")

    if not math.isfinite(tolerance) or tolerance < MIN_TOLERANCE:
        raise ValueError(f"tolerance must be finite and at least {MIN_TOLERANCE}.")
    
    if tolerance > large_gap_factor - 1:
        raise ValueError("tolerance must not exceed large_gap_factor - 1.")
    
    if nominal_interval is not None and (
        not math.isfinite(nominal_interval) or nominal_interval <= 0
    ):
        raise ValueError("nominal_interval must be finite and positive.")

    timestamps = tuple(sample.timestamp for sample in recording.samples)

    intervals = tuple(
        current - previous
        for previous, current in zip(timestamps, timestamps[1:])
    )

    if nominal_interval is None and intervals:
        nominal_interval = median(intervals)

    gaps: list[Gap] = []
    if nominal_interval is not None:
        for position, observed_interval in enumerate(intervals):
            if observed_interval <= nominal_interval * (1 + tolerance):
                continue

            missing_samples = int(observed_interval / nominal_interval + 0.5) - 1

            gaps.append(
                Gap(
                    position=position,
                    start_time=timestamps[position] + nominal_interval,
                    duration=missing_samples * nominal_interval,
                    missing_samples=missing_samples,
                    observed_interval=observed_interval,
                    is_large=observed_interval > large_gap_factor * nominal_interval,
                )
            )

    return GapSummary(
        recording_name=recording.name,
        observed_samples=len(timestamps),
        large_gap_factor=large_gap_factor,
        nominal_interval=nominal_interval,
        gaps=tuple(gaps),
    )
