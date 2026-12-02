
from iot_reduction.domain.models import Recording, Sample


def select_channels(
    recording: Recording,
    selected_channels: tuple[str, ...],
) -> Recording:
    if not selected_channels:
        raise ValueError("At least one channel must be selected.")

    if len(set(selected_channels)) != len(selected_channels):
        raise ValueError("Selected channels cannot contain duplicates.")

    channel_indices = {
        channel: index
        for index, channel in enumerate(recording.channels)
    }

    unknown_channels = set(selected_channels) - channel_indices.keys()

    if unknown_channels:
        raise ValueError(
            f"Unknown channels: {sorted(unknown_channels)}"
        )

    selected_indices = tuple(
        channel_indices[channel]
        for channel in selected_channels
    )

    samples = tuple(
        Sample(
            timestamp=sample.timestamp,
            values=tuple(
                sample.values[index]
                for index in selected_indices
            ),
        )
        for sample in recording.samples
    )

    return Recording(
        name=recording.name,
        channels=selected_channels,
        samples=samples,
    )
