
import pytest

from iot_reduction.preprocessing.splits import AcquisitionGroup, DatasetSplit, DataSplits, create_splits, generate_grouped_splits, random_group_split, split_by_groups, validate_groups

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


def test_dataset_split_rejects_duplicate_recordings():
    with pytest.raises(ValueError, match="duplicate"):
        DatasetSplit(("other/1", "other/1"))


def test_dataset_split_rejects_empty_names():
    with pytest.raises(ValueError, match="empty"):
        DatasetSplit(("other/1", " "))


## DataSplits

def test_data_splits_accepts_disjoint_sets():
    splits = DataSplits(
        train=DatasetSplit(("other/1", "other/2")),
        validation=DatasetSplit(("other/3",)),
        test=DatasetSplit(("valve1/0",)),
    )

    assert len(splits.train.recordings) == 2
    assert len(splits.validation.recordings) == 1
    assert len(splits.test.recordings) == 1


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

# Create_splits
def test_create_splits_returns_three_disjoint_sets():
    splits = create_splits(
        train=("other/1", "other/2"),
        validation=("other/3",),
        test=("valve1/0",),
    )

    assert splits.train.recordings == ("other/1", "other/2")
    assert splits.validation.recordings == ("other/3",)
    assert splits.test.recordings == ("valve1/0",)


def test_create_splits_rejects_overlapping_recordings():
    with pytest.raises(ValueError, match="Train and validation"):
        create_splits(
            train=("other/1",),
            validation=("other/1",),
            test=("valve1/0",),
        )


def test_data_splits_rejects_train_test_overlap():
    with pytest.raises(ValueError, match="Train and test"):
        create_splits(
            ("other/1",),
            ("other/2",),
            ("other/1",),
        )


def test_data_splits_rejects_validation_test_overlap():
    with pytest.raises(ValueError, match="Validation and test"):
        create_splits(
            ("other/1",),
            ("other/2",),
            ("other/2",),
        )


# AcquisitionGroup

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





# validate_groups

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


def test_split_by_groups_rejects_group_assigned_twice(acquisition_groups):
    with pytest.raises(ValueError, match="multiple splits"):
        split_by_groups(
            acquisition_groups,
            ("G1",),
            ("G1",),
            ("G4",),
        )


def test_split_by_groups_rejects_unknown_group(acquisition_groups):
    with pytest.raises(ValueError, match="Unknown acquisition groups"):
        split_by_groups(
            acquisition_groups,
            ("G1",),
            ("G5",),
            ("G4",),
        )


def test_split_by_groups_accepts_empty_assignment(acquisition_groups):
    splits = split_by_groups(
        acquisition_groups,
        ("G1", "G2"),
        (),
        ("G3", "G4"),
    )

    assert splits.validation.recordings == ()


# random_group_split

def test_random_group_split_assigns_all_recordings(acquisition_groups):
    splits = random_group_split(
        acquisition_groups,
        train_ratio=0.5,
        validation_ratio=0.25,
        test_ratio=0.25,
        random_state=42,
    )

    all_split_recordings = (
        splits.train.recordings
        + splits.validation.recordings
        + splits.test.recordings
    )

    expected_recordings = tuple(
        recording
        for group in acquisition_groups
        for recording in group.recordings
    )

    assert set(all_split_recordings) == set(expected_recordings)


def test_random_group_split_is_reproducible(acquisition_groups):
    first = random_group_split(
        acquisition_groups, 0.5, 0.25, 0.25, random_state=42
    )

    second = random_group_split(
        acquisition_groups, 0.5, 0.25, 0.25, random_state=42
    )

    assert first == second


def test_random_group_split_keeps_groups_together(acquisition_groups):
    splits = random_group_split(
        acquisition_groups,
        0.5,
        0.25,
        0.25,
        random_state=42,
    )

    assignments = (
        set(splits.train.recordings),
        set(splits.validation.recordings),
        set(splits.test.recordings),
    )

    for group in acquisition_groups:
        group_recordings = set(group.recordings)

        assigned_count = 0

        for assignment in assignments:
            if group_recordings & assignment:
                assigned_count += 1

        assert assigned_count == 1


def test_random_group_split_rejects_invalid_ratios(acquisition_groups):
    with pytest.raises(ValueError, match="between 0 and 1"):
        random_group_split(acquisition_groups, 0.8, 0.3, -0.1)


def test_random_group_split_rejects_ratios_not_summing_to_one(
    acquisition_groups,
):
    with pytest.raises(ValueError, match="sum to 1"):
        random_group_split(acquisition_groups, 0.5, 0.3, 0.3)


def test_random_group_split_requires_three_groups():
    groups = (
        AcquisitionGroup("G1", ("other/1",)),
        AcquisitionGroup("G2", ("other/2",)),
    )

    with pytest.raises(ValueError, match="At least three groups"):
        random_group_split(groups, 0.5, 0.25, 0.25)


# generate_grouped_splits

def test_generates_twelve_grouped_splits(acquisition_groups):
    splits = generate_grouped_splits(acquisition_groups)

    assert len(splits) == 12



def test_each_split_has_two_training_groups(acquisition_groups):
    splits = generate_grouped_splits(acquisition_groups)

    group_lookup = {
        group.name: set(group.recordings)
        for group in acquisition_groups
    }

    for split in splits:
        training_group_count = sum(
            bool(set(split.train.recordings) & recordings)
            for recordings in group_lookup.values()
        )

        assert training_group_count == 2

def test_no_recording_is_shared_between_splits(
    acquisition_groups,
):
    splits = generate_grouped_splits(acquisition_groups)

    for split in splits:
        train = set(split.train.recordings)
        validation = set(split.validation.recordings)
        test = set(split.test.recordings)

        assert not train & validation
        assert not train & test
        assert not validation & test


def test_each_group_stays_together(
    acquisition_groups,
):
    splits = generate_grouped_splits(acquisition_groups)

    for split in splits:
        assignments = (
            set(split.train.recordings),
            set(split.validation.recordings),
            set(split.test.recordings),
        )

        for group in acquisition_groups:
            group_recordings = set(group.recordings)

            assigned_count = sum(
                bool(group_recordings & assignment)
                for assignment in assignments
            )

            assert assigned_count == 1


def test_every_ordered_test_validation_pair_is_generated(
    acquisition_groups,
):
    splits = generate_grouped_splits(acquisition_groups)

    group_lookup = {
        group.name: set(group.recordings)
        for group in acquisition_groups
    }

    generated_pairs = set()

    for split in splits:
        test_group = next(
            name
            for name, recordings in group_lookup.items()
            if set(split.test.recordings) == recordings
        )

        validation_group = next(
            name
            for name, recordings in group_lookup.items()
            if set(split.validation.recordings) == recordings
        )

        generated_pairs.add((test_group, validation_group))

    expected_pairs = {
        (test.name, validation.name)
        for test in acquisition_groups
        for validation in acquisition_groups
        if test.name != validation.name
    }

    assert generated_pairs == expected_pairs

