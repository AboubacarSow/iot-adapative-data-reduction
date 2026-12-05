"""Detector calibration: the initial part of a recording used to fit the cloud-side detector.

Three different things are called "calibration" in this project. This module is only the second:

1. Edge warm-up (N_ısınma, proposal section 2.5). Online, on the device: the first samples of the
   stream build the running mean and std, with regular-interval transmission. It lives in
   `edge/`. The edge always receives the whole stream, never a separate calibration recording.
2. Detector calibration (this module). Offline and label-free: the first `calibration_samples`
   samples of a recording are set apart to fit the cloud detector and its alarm threshold. The
   rest is the streaming part, on which detection is evaluated.
3. Parameter tuning. Choosing weights, thresholds and hysteresis on the validation recordings.
   It belongs to the experiments layer.

Labels play no part in the split itself. They are only used to check, afterwards, that the
calibration part really is normal. They never reach the edge.
"""

from dataclasses import dataclass

from iot_reduction.domain.models import GroundTruth, Recording


class ContaminatedCalibrationError(ValueError):
    """Raised when the calibration part of a recording contains labelled anomalies."""


@dataclass(frozen=True, slots=True)
class DetectorCalibrationSplit:
    """A recording split into its detector-calibration part and its streaming part."""

    calibration: Recording
    streaming: Recording


def _check_calibration_samples(calibration_samples: int) -> None:
    if isinstance(calibration_samples, bool) or not isinstance(calibration_samples, int):
        raise TypeError("calibration_samples must be an integer.")

    if calibration_samples < 1:
        raise ValueError("calibration_samples must be at least 1.")


def split_detector_calibration(
    recording: Recording,
    calibration_samples: int,
) -> DetectorCalibrationSplit:
    """Split a recording after its first `calibration_samples` samples.

    The calibration length is a fixed number of samples (set in the configuration), not a share
    of the recording, so it does not depend on the recording's length. Both parts keep the
    original name, channels and timestamps. The recording must be longer than the calibration
    part, so that the streaming part is never empty.
    """
    _check_calibration_samples(calibration_samples)

    if len(recording.samples) <= calibration_samples:
        raise ValueError(
            f"{recording.name}: a recording needs more than {calibration_samples} samples "
            f"to have a streaming part (it has {len(recording.samples)})."
        )

    return DetectorCalibrationSplit(
        calibration=Recording(
            name=recording.name,
            channels=recording.channels,
            samples=recording.samples[:calibration_samples],
        ),
        streaming=Recording(
            name=recording.name,
            channels=recording.channels,
            samples=recording.samples[calibration_samples:],
        ),
    )


def streaming_ground_truth(
    ground_truth: GroundTruth,
    calibration_samples: int,
) -> GroundTruth:
    """Labels of the streaming part only, aligned with `split_detector_calibration`."""
    _check_calibration_samples(calibration_samples)

    if len(ground_truth.labels) <= calibration_samples:
        raise ValueError(
            f"{ground_truth.recording_name}: more than {calibration_samples} labels are needed."
        )

    return GroundTruth(
        recording_name=ground_truth.recording_name,
        labels=ground_truth.labels[calibration_samples:],
    )


def check_calibration_is_normal(
    ground_truth: GroundTruth,
    calibration_samples: int,
) -> None:
    """Raise ContaminatedCalibrationError if the calibration part contains an anomaly.

    This is a check of the data selection, done after the fact with the labels. The split itself
    never looks at them.
    """
    _check_calibration_samples(calibration_samples)

    if calibration_samples > len(ground_truth.labels):
        raise ValueError(
            f"{ground_truth.recording_name}: calibration_samples ({calibration_samples}) exceeds "
            f"the number of labels ({len(ground_truth.labels)})."
        )

    labels = ground_truth.labels[:calibration_samples]
    anomalous = sum(labels)

    if anomalous:
        raise ContaminatedCalibrationError(
            f"{ground_truth.recording_name}: the calibration part (first {calibration_samples} "
            f"samples) contains {anomalous} anomalous samples, the first at index "
            f"{labels.index(True)}."
        )