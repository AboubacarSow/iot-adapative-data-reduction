
from dataclasses import dataclass
import math

from numpy import random


@dataclass(frozen=True, slots=True)
class DatasetSplit:
    recordings: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(set(self.recordings)) != len(self.recordings):
            raise ValueError("A split cannot contain duplicate recordings.")

        if any(not name.strip() for name in self.recordings):
            raise ValueError("Recording names cannot be empty.")


@dataclass(frozen=True, slots=True)
class DataSplits:
    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit

    def __post_init__(self) -> None:
        train = set(self.train.recordings)
        validation = set(self.validation.recordings)
        test = set(self.test.recordings)

        if train & validation:
            raise ValueError("Train and validation sets must be disjoint.")

        if train & test:
            raise ValueError("Train and test sets must be disjoint.")

        if validation & test:
            raise ValueError("Validation and test sets must be disjoint.")

@dataclass(frozen=True, slots=True)
class AcquisitionGroup:
    name: str
    recordings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Group name cannot be empty.")

        if not self.recordings:
            raise ValueError("An acquisition group cannot be empty.")

        if len(set(self.recordings)) != len(self.recordings):
            raise ValueError("A group cannot contain duplicate recordings.")

def validate_groups(groups: tuple[AcquisitionGroup, ...]) -> None:
    names = [group.name for group in groups]

    if len(set(names)) != len(names):
        raise ValueError("Acquisition group names must be unique.")

    recordings = [
        recording
        for group in groups
        for recording in group.recordings
    ]

    if len(set(recordings)) != len(recordings):
        raise ValueError(
            "A recording cannot belong to multiple acquisition groups."
        )

def create_splits(
    train: tuple[str, ...],
    validation: tuple[str, ...],
    test: tuple[str, ...],
) -> DataSplits:
    return DataSplits(
        train=DatasetSplit(train),
        validation=DatasetSplit(validation),
        test=DatasetSplit(test),
    )

def split_by_groups(
    groups: tuple[AcquisitionGroup, ...],
    train_groups: tuple[str, ...],
    validation_groups: tuple[str, ...],
    test_groups: tuple[str, ...],
) -> DataSplits:
    validate_groups(groups)

    assignments = (
        train_groups,
        validation_groups,
        test_groups,
    )

    assigned_names = [
        name
        for assignment in assignments
        for name in assignment
    ]

    if len(set(assigned_names)) != len(assigned_names):
        raise ValueError(
            "An acquisition group cannot appear in multiple splits."
        )

    known_groups = {group.name for group in groups}
    unknown_groups = set(assigned_names) - known_groups

    if unknown_groups:
        raise ValueError(
            f"Unknown acquisition groups: {sorted(unknown_groups)}"
        )

    group_lookup = {group.name: group for group in groups}

    def collect_recordings(
        group_names: tuple[str, ...],
    ) -> tuple[str, ...]:
        return tuple(
            recording
            for group_name in group_names
            for recording in group_lookup[group_name].recordings
        )

    return create_splits(
        train=collect_recordings(train_groups),
        validation=collect_recordings(validation_groups),
        test=collect_recordings(test_groups),
    )


def random_group_split(
    groups: tuple[AcquisitionGroup, ...],
    train_ratio: float,
    validation_ratio: float,
    test_ratio: float,
    random_state: int | None = None,
) -> DataSplits:
    validate_groups(groups)

    ratios = (train_ratio, validation_ratio, test_ratio)

    if any(not 0 < ratio < 1 for ratio in ratios):
        raise ValueError("All split ratios must be between 0 and 1.")

    if not math.isclose(sum(ratios), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1.")

    if len(groups) < 3:
        raise ValueError("At least three groups are required.")

    shuffled_groups = list(groups)
    random.default_rng(random_state).shuffle(shuffled_groups)

    total = len(shuffled_groups)

    train_count = round(total * train_ratio)
    validation_count = round(total * validation_ratio)

    train_count = max(1, train_count)
    validation_count = max(1, validation_count)

    if train_count + validation_count >= total:
        train_count = total - 2
        validation_count = 1

    train_groups = tuple(
        group.name for group in shuffled_groups[:train_count]
    )

    validation_groups = tuple(
        group.name
        for group in shuffled_groups[
            train_count:train_count + validation_count
        ]
    )

    test_groups = tuple(
        group.name
        for group in shuffled_groups[train_count + validation_count:]
    )

    return split_by_groups(
        groups=groups,
        train_groups=train_groups,
        validation_groups=validation_groups,
        test_groups=test_groups,
    )




def generate_grouped_splits(
    groups: tuple[AcquisitionGroup, ...],
) -> tuple[DataSplits, ...]:
    validate_groups(groups)

    if len(groups) < 3:
        raise ValueError(
            "At least three acquisition groups are required."
        )

    splits = []

    for test_group in groups:
        for validation_group in groups:
            if validation_group.name == test_group.name:
                continue

            train_groups = tuple(
                group.name
                for group in groups
                if group.name not in {
                    test_group.name,
                    validation_group.name,
                }
            )

            splits.append(
                split_by_groups(
                    groups=groups,
                    train_groups=train_groups,
                    validation_groups=(validation_group.name,),
                    test_groups=(test_group.name,),
                )
            )

    return tuple(splits)
