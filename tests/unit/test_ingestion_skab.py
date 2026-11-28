import os
from pathlib import Path

import pandas as pd
import pytest

from iot_reduction.domain.models import GroundTruth, Recording
from iot_reduction.ingestion.base import DataSource, IngestionError
from iot_reduction.ingestion.skab import SKAB_CHANNELS, SKABDataSource



# Fixtures
@pytest.fixture
def source():
    return SKABDataSource()


@pytest.fixture
def valid_dataframe():
    """A minimal valid SKAB recording (note the 2 s step: timestamps may have gaps)."""
    data = {
        "datetime": [
            "2020-03-09 10:14:33", 
            "2020-03-09 10:14:34", 
            "2020-03-09 10:14:36"
        ],
    }
    for index, channel in enumerate(SKAB_CHANNELS):
        data[channel] = [float(index + 1), float(index + 2), float(index + 3)]
    data["anomaly"] = [0, 1, 0]
    data["changepoint"] = [0, 0, 1]
    return pd.DataFrame(data)


@pytest.fixture
def write_csv(tmp_path):
    """Write a DataFrame to <tmp>/<folder>/<filename> as a SKAB CSV file."""

    def _write(dataframe, folder="valve1", filename="recording.csv"):
        directory = tmp_path / folder
        directory.mkdir(exist_ok=True)
        path = directory / filename
        dataframe.to_csv(path, sep=";", index=False)
        return path

    return _write



# load_file: valid input


def test_load_valid_recording(source, valid_dataframe, write_csv):
    recording, ground_truth = source.load_file(write_csv(valid_dataframe))

    assert isinstance(recording, Recording)
    assert isinstance(ground_truth, GroundTruth)
    assert len(recording.samples) == 3
    assert recording.channels == SKAB_CHANNELS
    assert [s.timestamp for s in recording.samples] == [0.0, 1.0, 3.0]
    assert ground_truth.labels == (False, True, False)


def test_recording_and_ground_truth_share_the_name(source, valid_dataframe, write_csv):
    recording, ground_truth = source.load_file(write_csv(valid_dataframe, folder="valve1"))

    assert recording.name == "valve1/recording"
    assert ground_truth.recording_name == recording.name
    assert len(ground_truth.labels) == len(recording.samples)


def test_changepoint_column_is_ignored(source, valid_dataframe, write_csv):
    recording, ground_truth = source.load_file(write_csv(valid_dataframe))

    assert "changepoint" not in recording.channels
    assert ground_truth.labels == (False, True, False)  # changepoint is 1 only on the last row



# load_file: labels


def test_missing_anomaly_column_raises_error_by_default(source, valid_dataframe, write_csv):
    path = write_csv(valid_dataframe.drop(columns=["anomaly", "changepoint"]))

    with pytest.raises(IngestionError, match="missing 'anomaly' column"):
        source.load_file(path)


def test_anomaly_free_recording_gets_all_false_labels(source, valid_dataframe, write_csv):
    path = write_csv(valid_dataframe.drop(columns=["anomaly", "changepoint"]))

    recording, ground_truth = source.load_file(path, expect_labels=False)

    assert len(recording.samples) == 3
    assert ground_truth.labels == (False, False, False)


def test_anomaly_column_is_used_when_present_even_if_labels_not_expected(
    source, valid_dataframe, write_csv
):
    _, ground_truth = source.load_file(write_csv(valid_dataframe), expect_labels=False)

    assert ground_truth.labels == (False, True, False)


def test_invalid_anomaly_label_raises_error(source, valid_dataframe, write_csv):
    valid_dataframe.loc[1, "anomaly"] = 2

    with pytest.raises(IngestionError, match="Anomaly labels"):
        source.load_file(write_csv(valid_dataframe))


def test_non_numeric_anomaly_label_raises_error(source, valid_dataframe, write_csv):
    valid_dataframe["anomaly"] = ["x", "y", "z"]

    with pytest.raises(IngestionError, match="Anomaly labels"):
        source.load_file(write_csv(valid_dataframe))


def test_missing_anomaly_label_raises_error(source, valid_dataframe, write_csv):
    valid_dataframe.loc[1, "anomaly"] = float("nan")

    with pytest.raises(IngestionError, match="Missing anomaly labels"):
        source.load_file(write_csv(valid_dataframe))



# load_file: file and column problems


def test_missing_file_raises_error(source, tmp_path):
    with pytest.raises(FileNotFoundError):
        source.load_file(tmp_path / "missing.csv")


def test_missing_required_column_raises_error(source, valid_dataframe, write_csv):
    path = write_csv(valid_dataframe.drop(columns=["Pressure"]))

    with pytest.raises(IngestionError, match="Missing required columns"):
        source.load_file(path)


def test_empty_file_raises_ingestion_error_not_a_pandas_error(source, tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("", encoding="utf-8")

    with pytest.raises(IngestionError, match="empty") as error:
        source.load_file(path)

    assert not isinstance(error.value, pd.errors.EmptyDataError)


def test_file_with_header_only_raises_error(source, valid_dataframe, write_csv):
    path = write_csv(valid_dataframe.iloc[0:0])

    with pytest.raises(IngestionError, match="no data rows"):
        source.load_file(path)



# load_file: sensor values


def test_missing_sensor_value_raises_error(source, valid_dataframe, write_csv):
    valid_dataframe.loc[1, "Temperature"] = float("nan")

    with pytest.raises(IngestionError, match="Missing sensor values"):
        source.load_file(write_csv(valid_dataframe))


def test_non_numeric_sensor_value_raises_error(source, valid_dataframe, write_csv):
    valid_dataframe["Current"] = ["a", "b", "c"]

    with pytest.raises(IngestionError, match="Non-numeric sensor values"):
        source.load_file(write_csv(valid_dataframe))


def test_infinite_sensor_value_raises_error_with_file_name(source, valid_dataframe, write_csv):
    valid_dataframe.loc[1, "Voltage"] = float("inf")

    with pytest.raises(IngestionError, match=r"recording\.csv: .*finite"):
        source.load_file(write_csv(valid_dataframe))



# load_file: timestamps


@pytest.mark.parametrize(
    "timestamps",
    [
        ["2020-03-09 10:14:33", "2020-03-09 10:14:33", "2020-03-09 10:14:34"],  # duplicate
        ["2020-03-09 10:14:33", "2020-03-09 10:14:35", "2020-03-09 10:14:34"],  # decreasing
    ],
)
def test_invalid_timestamp_order_raises_error_with_file_name(
    source, valid_dataframe, write_csv, timestamps
):
    valid_dataframe["datetime"] = timestamps

    with pytest.raises(IngestionError, match=r"recording\.csv: .*strictly increasing"):
        source.load_file(write_csv(valid_dataframe))


def test_missing_timestamp_raises_error_with_csv_line(source, valid_dataframe, write_csv):
    valid_dataframe.loc[1, "datetime"] = None

    with pytest.raises(IngestionError, match=r"invalid or missing timestamps.*\[3\]"):
        source.load_file(write_csv(valid_dataframe))


@pytest.mark.parametrize(
    "bad_value",
    ["not a date", "2020-03-09T10:14:34", "09/03/2020 10:14:34", "2020-03-09 10:14:34+03:00"],
)
def test_timestamp_in_unexpected_format_raises_error(source, valid_dataframe, write_csv, bad_value):
    valid_dataframe.loc[1, "datetime"] = bad_value

    with pytest.raises(IngestionError, match="invalid or missing timestamps"):
        source.load_file(write_csv(valid_dataframe))



# Dataset level: list_recordings / load


@pytest.fixture
def dataset_root(tmp_path, valid_dataframe):
    """A tiny SKAB-like folder tree: two labelled recordings and one anomaly-free one."""
    for folder, stem in (("valve1", "0"), ("valve1", "1"), ("other", "3")):
        (tmp_path / folder).mkdir(exist_ok=True)
        valid_dataframe.to_csv(tmp_path / folder / f"{stem}.csv", sep=";", index=False)
    (tmp_path / "anomaly-free").mkdir()
    valid_dataframe.drop(columns=["anomaly", "changepoint"]).to_csv(
        tmp_path / "anomaly-free" / "anomaly-free.csv", sep=";", index=False
    )
    return tmp_path


def test_skab_source_implements_the_data_source_interface(dataset_root):
    assert isinstance(SKABDataSource(dataset_root), DataSource)


def test_data_source_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        DataSource()


def test_list_recordings_is_sorted_and_uses_folder_names(dataset_root):
    names = SKABDataSource(dataset_root).list_recordings()

    assert names == ("anomaly-free/anomaly-free", "other/3", "valve1/0", "valve1/1")


def test_load_by_name_returns_labelled_recording(dataset_root):
    recording, ground_truth = SKABDataSource(dataset_root).load("valve1/0")

    assert recording.name == "valve1/0"
    assert ground_truth.labels == (False, True, False)


def test_load_anomaly_free_recording_by_name_needs_no_labels(dataset_root):
    recording, ground_truth = SKABDataSource(dataset_root).load("anomaly-free/anomaly-free")

    assert recording.name == "anomaly-free/anomaly-free"
    assert ground_truth.labels == (False, False, False)


def test_labelled_folder_without_anomaly_column_is_rejected_by_name_loader(
    dataset_root, valid_dataframe
):
    broken = dataset_root / "valve1" / "0.csv"
    valid_dataframe.drop(columns=["anomaly", "changepoint"]).to_csv(broken, sep=";", index=False)

    with pytest.raises(IngestionError, match="missing 'anomaly' column"):
        SKABDataSource(dataset_root).load("valve1/0")


@pytest.mark.parametrize("name", ["valve1", "valve1/0/extra", "../valve1/0", "valve1/..", "/0", ""])
def test_invalid_recording_name_raises_error(dataset_root, name):
    with pytest.raises(IngestionError, match="Invalid recording name"):
        SKABDataSource(dataset_root).load(name)


def test_unknown_recording_raises_file_not_found(dataset_root):
    with pytest.raises(FileNotFoundError):
        SKABDataSource(dataset_root).load("valve1/99")


def test_source_without_root_cannot_list_or_load():
    with pytest.raises(IngestionError, match="root directory"):
        SKABDataSource().list_recordings()


def test_missing_root_directory_raises_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        SKABDataSource(tmp_path / "does-not-exist").list_recordings()



# Real data (skipped when the dataset is not available)

REAL_ROOT = Path(os.environ.get("SKAB_DATA_DIR", "data/raw/skab"))


@pytest.mark.skipif(not REAL_ROOT.is_dir(), reason="SKAB dataset not found (set SKAB_DATA_DIR).")
def test_every_real_skab_recording_loads_consistently():
    print(REAL_ROOT.resolve())
    source = SKABDataSource(REAL_ROOT)
    files = source.list_recordings()
    
    assert len(files) == 35  # 34 labelled recordings + 1 anomaly-free recording
    for file in files:
        recording, ground_truth = source.load(file)
        assert len(recording.samples) == len(ground_truth.labels) > 0
        assert recording.samples[0].timestamp == 0.0