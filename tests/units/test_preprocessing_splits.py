import csv
import os
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from iot_reduction.preprocessing.splits import (
    AcquisitionGroup,
    DatasetSplit,
    DataSplits,
    check_coverage,
    create_splits,
    leave_one_group_out,
    split_by_groups,
    validate_groups,
)


# Fixtures

@pytest.fixture
def acquisition_groups():
    return (
        AcquisitionGroup("G1", ("other/1", "other/2")),
        AcquisitionGroup("G2", ("other/3",)),
        AcquisitionGroup("G3", ("valve1/0", "valve1/1")),
        AcquisitionGroup("G4", ("valve2/0",)),
    )


# DatasetSplit

def test_dataset_split_accepts_unique_recordings():
    split = DatasetSplit(("other/1", "other/2"))

    assert split.recordings == ("other/1", "other/2")


def test_dataset_split_accepts_no_recordings():
    assert DatasetSplit(()).recordings == ()


def test_dataset_split_rejects_duplicate_recordings():
    with pytest.raises(ValueError, match="duplicate"):
        DatasetSplit(("other/1", "other/1"))


def test_dataset_split_rejects_empty_names():
    with pytest.raises(ValueError, match="empty"):
        DatasetSplit(("other/1", " "))


# DataSplits

def test_data_splits_accepts_disjoint_sets():
    splits = DataSplits(
        train=DatasetSplit(("other/1", "other/2")),
        validation=DatasetSplit(("other/3",)),
        test=DatasetSplit(("valve1/0",)),
    )

    assert len(splits.train.recordings) == 2
    assert len(splits.validation.recordings) == 1
    assert len(splits.test.recordings) == 1


def test_data_splits_accepts_empty_train_set():
    splits = DataSplits(
        train=DatasetSplit(()),
        validation=DatasetSplit(("other/3",)),
        test=DatasetSplit(("valve1/0",)),
    )

    assert splits.train.recordings == ()


def test_data_splits_rejects_empty_validation_set():
    with pytest.raises(ValueError, match="validation set cannot be empty"):
        DataSplits(
            train=DatasetSplit(("other/1",)),
            validation=DatasetSplit(()),
            test=DatasetSplit(("valve1/0",)),
        )


def test_data_splits_rejects_empty_test_set():
    with pytest.raises(ValueError, match="test set cannot be empty"):
        DataSplits(
            train=DatasetSplit(("other/1",)),
            validation=DatasetSplit(("other/2",)),
            test=DatasetSplit(()),
        )


def test_data_splits_rejects_train_validation_overlap():
    with pytest.raises(ValueError, match="Train and validation"):
        DataSplits(
            train=DatasetSplit(("other/1",)),
            validation=DatasetSplit(("other/1",)),
            test=DatasetSplit(("valve1/0",)),
        )


def test_data_splits_rejects_train_test_overlap():
    with pytest.raises(ValueError, match="Train and test"):
        DataSplits(
            train=DatasetSplit(("other/1",)),
            validation=DatasetSplit(("other/2",)),
            test=DatasetSplit(("other/1",)),
        )


def test_data_splits_rejects_validation_test_overlap():
    with pytest.raises(ValueError, match="Validation and test"):
        DataSplits(
            train=DatasetSplit(("other/1",)),
            validation=DatasetSplit(("other/2",)),
            test=DatasetSplit(("other/2",)),
        )


# create_splits

def test_create_splits_returns_three_disjoint_sets():
    splits = create_splits(
        train=("other/1", "other/2"),
        validation=("other/3",),
        test=("valve1/0",),
    )

    assert splits.train.recordings == ("other/1", "other/2")
    assert splits.validation.recordings == ("other/3",)
    assert splits.test.recordings == ("valve1/0",)


def test_create_splits_rejects_train_validation_overlap():
    with pytest.raises(ValueError, match="Train and validation"):
        create_splits(("other/1",), ("other/1",), ("valve1/0",))


def test_create_splits_rejects_train_test_overlap():
    with pytest.raises(ValueError, match="Train and test"):
        create_splits(("other/1",), ("other/2",), ("other/1",))


def test_create_splits_rejects_validation_test_overlap():
    with pytest.raises(ValueError, match="Validation and test"):
        create_splits(("other/1",), ("other/2",), ("other/2",))


# AcquisitionGroup and validate_groups

def test_acquisition_group_accepts_valid_data():
    group = AcquisitionGroup("G1", ("other/1", "other/2"))

    assert group.name == "G1"
    assert len(group.recordings) == 2


def test_acquisition_group_rejects_empty_name():
    with pytest.raises(ValueError, match="Group name"):
        AcquisitionGroup(" ", ("other/1",))


def test_acquisition_group_rejects_empty_recordings():
    with pytest.raises(ValueError, match="cannot be empty"):
        AcquisitionGroup("G1", ())


def test_acquisition_group_rejects_duplicate_recordings():
    with pytest.raises(ValueError, match="duplicate"):
        AcquisitionGroup("G1", ("other/1", "other/1"))


def test_validate_groups_accepts_unique_groups(acquisition_groups):
    validate_groups(acquisition_groups)


def test_validate_groups_rejects_duplicate_group_names():
    groups = (
        AcquisitionGroup("G1", ("other/1",)),
        AcquisitionGroup("G1", ("other/2",)),
    )

    with pytest.raises(ValueError, match="unique"):
        validate_groups(groups)


def test_validate_groups_rejects_recordings_in_multiple_groups():
    groups = (
        AcquisitionGroup("G1", ("other/1",)),
        AcquisitionGroup("G2", ("other/1",)),
    )

    with pytest.raises(ValueError, match="multiple acquisition groups"):
        validate_groups(groups)


# split_by_groups

def test_split_by_groups_assigns_recordings_correctly(acquisition_groups):
    splits = split_by_groups(
        groups=acquisition_groups,
        train_groups=("G1", "G2"),
        validation_groups=("G3",),
        test_groups=("G4",),
    )

    assert splits.train.recordings == ("other/1", "other/2", "other/3")
    assert splits.validation.recordings == ("valve1/0", "valve1/1")
    assert splits.test.recordings == ("valve2/0",)


def test_split_by_groups_supports_the_two_set_form(acquisition_groups):
    splits = split_by_groups(
        acquisition_groups,
        train_groups=(),
        validation_groups=("G1", "G2"),
        test_groups=("G3", "G4"),
    )

    assert splits.train.recordings == ()
    assert splits.validation.recordings == ("other/1", "other/2", "other/3")
    assert splits.test.recordings == ("valve1/0", "valve1/1", "valve2/0")


def test_split_by_groups_rejects_group_assigned_twice(acquisition_groups):
    with pytest.raises(ValueError, match="multiple splits"):
        split_by_groups(acquisition_groups, ("G1",), ("G1",), ("G4",))


def test_split_by_groups_rejects_unknown_group(acquisition_groups):
    with pytest.raises(ValueError, match="Unknown acquisition groups"):
        split_by_groups(acquisition_groups, ("G1",), ("G5",), ("G4",))


def test_split_by_groups_rejects_empty_validation_assignment(acquisition_groups):
    with pytest.raises(ValueError, match="validation set cannot be empty"):
        split_by_groups(acquisition_groups, ("G1", "G2"), (), ("G3", "G4"))


def test_split_by_groups_rejects_empty_test_assignment(acquisition_groups):
    with pytest.raises(ValueError, match="test set cannot be empty"):
        split_by_groups(acquisition_groups, ("G1",), ("G2", "G3", "G4"), ())


# leave_one_group_out

def test_leave_one_group_out_returns_one_fold_per_group(acquisition_groups):
    folds = leave_one_group_out(acquisition_groups)

    assert list(folds) == ["G1", "G2", "G3", "G4"]


def test_leave_one_group_out_uses_the_held_out_group_as_test(acquisition_groups):
    folds = leave_one_group_out(acquisition_groups)

    for group in acquisition_groups:
        assert folds[group.name].test.recordings == group.recordings


def test_leave_one_group_out_uses_the_other_groups_as_validation(acquisition_groups):
    folds = leave_one_group_out(acquisition_groups)

    assert set(folds["G3"].validation.recordings) == {
        "other/1", "other/2", "other/3", "valve2/0",
    }


def test_leave_one_group_out_has_no_train_set(acquisition_groups):
    folds = leave_one_group_out(acquisition_groups)

    assert all(fold.train.recordings == () for fold in folds.values())


def test_leave_one_group_out_covers_every_recording_in_every_fold(acquisition_groups):
    everything = [r for g in acquisition_groups for r in g.recordings]

    for fold in leave_one_group_out(acquisition_groups).values():
        check_coverage(fold, everything)


def test_leave_one_group_out_tests_each_recording_exactly_once(acquisition_groups):
    folds = leave_one_group_out(acquisition_groups)

    tested = [r for fold in folds.values() for r in fold.test.recordings]

    assert sorted(tested) == sorted(r for g in acquisition_groups for r in g.recordings)


def test_leave_one_group_out_works_with_two_groups():
    groups = (AcquisitionGroup("G1", ("other/1",)), AcquisitionGroup("G2", ("other/2",)))

    assert list(leave_one_group_out(groups)) == ["G1", "G2"]


def test_leave_one_group_out_requires_two_groups():
    with pytest.raises(ValueError, match="At least two"):
        leave_one_group_out((AcquisitionGroup("G1", ("other/1",)),))


# check_coverage

def test_check_coverage_accepts_a_complete_split():
    splits = create_splits((), ("other/1",), ("other/2",))

    check_coverage(splits, ["other/1", "other/2"])


def test_check_coverage_rejects_missing_recordings():
    splits = create_splits((), ("other/1",), ("other/2",))

    with pytest.raises(ValueError, match="missing"):
        check_coverage(splits, ["other/1", "other/2", "other/3"])


def test_check_coverage_rejects_unknown_recordings():
    splits = create_splits((), ("other/1",), ("other/9",))

    with pytest.raises(ValueError, match="Unknown recordings"):
        check_coverage(splits, ["other/1", "other/2"])


# Frozen protocol file (configs/splits.yaml)

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "splits.yaml"


@pytest.fixture(scope="module")
def frozen_config():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


@pytest.fixture(scope="module")
def frozen_groups(frozen_config):
    return tuple(
        AcquisitionGroup(name, tuple(recordings))
        for name, recordings in frozen_config["groups"].items()
    )


def test_frozen_groups_have_the_expected_sizes(frozen_groups):
    validate_groups(frozen_groups)

    assert {g.name: len(g.recordings) for g in frozen_groups} == {
        "G1": 10, "G2": 4, "G3": 16, "G4": 4,
    }


def _protocol(frozen_config, frozen_groups, name):
    protocol = frozen_config["protocols"][name]
    return split_by_groups(
        frozen_groups, tuple(protocol["train"]), tuple(protocol["validation"]), tuple(protocol["test"]),
    )


def test_protocol_a_two_set_form(frozen_config, frozen_groups):
    splits = _protocol(frozen_config, frozen_groups, "A")

    assert len(splits.train.recordings) == 0
    assert len(splits.validation.recordings) == 14
    assert len(splits.test.recordings) == 20
    check_coverage(splits, [r for g in frozen_groups for r in g.recordings])


def test_protocol_a_three_set_form_keeps_the_same_test_set(frozen_config, frozen_groups):
    two_sets = _protocol(frozen_config, frozen_groups, "A")
    three_sets = _protocol(frozen_config, frozen_groups, "A_three_set")

    assert three_sets.test == two_sets.test
    assert len(three_sets.train.recordings) == 10
    assert len(three_sets.validation.recordings) == 4
    assert set(three_sets.train.recordings) | set(three_sets.validation.recordings) == set(
        two_sets.validation.recordings
    )


def test_protocol_b_has_four_folds(frozen_config, frozen_groups):
    assert frozen_config["protocols"]["B"]["strategy"] == "leave_one_group_out"

    folds = leave_one_group_out(frozen_groups)

    assert {name: len(fold.test.recordings) for name, fold in folds.items()} == {
        "G1": 10, "G2": 4, "G3": 16, "G4": 4,
    }


# Real data (skipped when the dataset is not available)

REAL_ROOT = Path(os.environ.get("SKAB_DATA_DIR", "data/raw/skab"))
needs_dataset = pytest.mark.skipif(
    not REAL_ROOT.is_dir(), reason="SKAB dataset not found (set SKAB_DATA_DIR)."
)


def _start_time(recording: str) -> datetime:
    folder, stem = recording.split("/")
    with (REAL_ROOT / folder / f"{stem}.csv").open(encoding="utf-8", newline="") as file:
        first_row = next(csv.DictReader(file, delimiter=";"))
    return datetime.strptime(first_row["datetime"], "%Y-%m-%d %H:%M:%S")


@needs_dataset
def test_frozen_groups_cover_exactly_the_labelled_skab_recordings(frozen_groups):
    on_disk = {
        f"{path.parent.name}/{path.stem}"
        for path in REAL_ROOT.glob("*/*.csv")
        if path.parent.name != "anomaly-free"
    }

    assert {r for g in frozen_groups for r in g.recordings} == on_disk


@needs_dataset
def test_frozen_groups_are_chronological_and_do_not_overlap_in_time(frozen_groups):
    by_name = sorted(frozen_groups, key=lambda group: group.name)  # G1 < G2 < G3 < G4
    spans = [
        (min(starts), max(starts))
        for starts in ([_start_time(r) for r in group.recordings] for group in by_name)
    ]

    for (_, previous_last), (next_first, _) in zip(spans, spans[1:]):
        assert previous_last < next_first