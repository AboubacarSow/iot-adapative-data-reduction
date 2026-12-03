"""Dataset splits defined at the level of acquisition groups.

A group is a set of recordings acquired in the same session. Whole groups are assigned to a set,
so recordings of one session never appear on both sides of a split.

This module is pure: it only manipulates recording names. Reading the frozen protocol file
(configs/splits.yaml) is the job of the experiments layer.
"""

from collections.abc import Iterable
from dataclasses import dataclass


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
    """Train, validation and test sets of recording names.

    The train set may be empty: while each recording is calibrated on its own first part, no
    recordings are used for training. Validation and test must never be empty.
    """

    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit

    def __post_init__(self) -> None:
        train = set(self.train.recordings)
        validation = set(self.validation.recordings)
        test = set(self.test.recordings)

        if not validation:
            raise ValueError("The validation set cannot be empty.")

        if not test:
            raise ValueError("The test set cannot be empty.")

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
        raise ValueError("A recording cannot belong to multiple acquisition groups.")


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
    """Assign whole groups to the train, validation and test sets."""
    validate_groups(groups)

    assigned_names = [
        name
        for assignment in (train_groups, validation_groups, test_groups)
        for name in assignment
    ]

    if len(set(assigned_names)) != len(assigned_names):
        raise ValueError("An acquisition group cannot appear in multiple splits.")

    unknown_groups = set(assigned_names) - {group.name for group in groups}

    if unknown_groups:
        raise ValueError(f"Unknown acquisition groups: {sorted(unknown_groups)}")

    group_lookup = {group.name: group for group in groups}

    def collect_recordings(group_names: tuple[str, ...]) -> tuple[str, ...]:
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


def leave_one_group_out(
    groups: tuple[AcquisitionGroup, ...],
) -> dict[str, DataSplits]:
    """One fold per group: that group is the test set, all other groups are the validation set.

    The result maps the held-out group name to its splits, in the order of `groups`. The train
    set is empty in every fold (see DataSplits).
    """
    validate_groups(groups)

    if len(groups) < 2:
        raise ValueError("At least two acquisition groups are required.")

    return {
        held_out.name: split_by_groups(
            groups=groups,
            train_groups=(),
            validation_groups=tuple(g.name for g in groups if g.name != held_out.name),
            test_groups=(held_out.name,),
        )
        for held_out in groups
    }


def check_coverage(splits: DataSplits, recordings: Iterable[str]) -> None:
    """Check that every available recording is in exactly one set and no unknown one is."""
    available = set(recordings)
    assigned = {
        *splits.train.recordings,
        *splits.validation.recordings,
        *splits.test.recordings,
    }

    unknown = assigned - available
    if unknown:
        raise ValueError(f"Unknown recordings in the splits: {sorted(unknown)}")

    missing = available - assigned
    if missing:
        raise ValueError(f"Recordings missing from the splits: {sorted(missing)}")