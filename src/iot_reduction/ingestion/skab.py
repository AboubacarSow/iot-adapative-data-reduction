"""Loader for the SKAB (Skoltech Anomaly Benchmark) CSV files."""

from pathlib import Path

import pandas as pd

from iot_reduction.domain.models import GroundTruth, Recording, Sample
from iot_reduction.ingestion.base import DataSource, IngestionError

SKAB_CHANNELS = (
    "Accelerometer1RMS",
    "Accelerometer2RMS",
    "Current",
    "Pressure",
    "Temperature",
    "Thermocouple",
    "Voltage",
    "Volume Flow RateRMS",
)

TIMESTAMP_COLUMN = "datetime"
TIMESTAMP_FORMAT = "%Y-%m-%d %H:%M:%S"
ANOMALY_COLUMN = "anomaly"
ANOMALY_FREE_FOLDER = "anomaly-free"


class SKABDataSource(DataSource):
    """Loads SKAB CSV files into domain objects.

    Each CSV file is an independent recording named "<folder>/<file stem>", for example
    "valve1/0". Only the anomaly-free folder is allowed to have no anomaly column.
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else None

    # ------------------------------------------------------------------ dataset level

    def list_recordings(self) -> tuple[str, ...]:
        root = self._require_root()
        paths = root.glob("*/*.csv")
        return tuple(sorted(f"{p.parent.name}/{p.stem}" for p in paths))

    def load(self, name: str) -> tuple[Recording, GroundTruth]:
        root = self._require_root()
        parts = name.split("/")
        if len(parts) != 2 or any(part in ("", ".", "..") for part in parts):
            raise IngestionError(f"Invalid recording name: {name!r} (expected '<folder>/<file>').")
        folder, stem = parts
        path = root / folder / f"{stem}.csv"
        return self.load_file(path, expect_labels=(folder != ANOMALY_FREE_FOLDER))

    def _require_root(self) -> Path:
        if self.root is None:
            raise IngestionError("No dataset root directory was given to SKABDataSource.")
        if not self.root.is_dir():
            raise FileNotFoundError(f"SKAB root directory not found: {self.root}")
        return self.root

    # --------------------------------------------------------------------- file level

    def load_file(self, path: Path | str, expect_labels: bool = True) -> tuple[Recording, GroundTruth]:
        """Load one SKAB CSV file.

        expect_labels=True (default) requires the anomaly column. Pass False only for recordings
        that are known to be anomaly-free; their labels are then all False.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"SKAB file not found: {path}")

        dataframe = _read_csv(path)
        _check_columns(dataframe, path)

        elapsed_seconds = _elapsed_seconds(dataframe, path)
        channel_values = _channel_values(dataframe, path)
        labels = _labels(dataframe, path, expect_labels)

        name = f"{path.parent.name}/{path.stem}"
        try:
            samples = tuple(
                Sample(timestamp=float(t), values=tuple(float(v) for v in values))
                for t, values in zip(elapsed_seconds, channel_values)
            )
            recording = Recording(name=name, channels=SKAB_CHANNELS, samples=samples)
            ground_truth = GroundTruth(recording_name=name, labels=labels)
        except ValueError as exc:  # domain validation errors, reported with the file name
            raise IngestionError(f"{path.name}: {exc}") from exc
        return recording, ground_truth


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        dataframe = pd.read_csv(path, sep=";")
    except pd.errors.EmptyDataError as exc:
        raise IngestionError(f"{path.name}: file is empty (no columns).") from exc
    except pd.errors.ParserError as exc:
        raise IngestionError(f"{path.name}: cannot parse CSV ({exc}).") from exc
    if dataframe.empty:
        raise IngestionError(f"{path.name}: file has no data rows.")
    return dataframe


def _check_columns(dataframe: pd.DataFrame, path: Path) -> None:
    missing = {TIMESTAMP_COLUMN, *SKAB_CHANNELS} - set(dataframe.columns)
    if missing:
        raise IngestionError(f"Missing required columns in {path.name}: {sorted(missing)}")


def _elapsed_seconds(dataframe: pd.DataFrame, path: Path) -> pd.Series:
    """Timestamps as seconds since the first row. The format is strict on purpose."""
    timestamps = pd.to_datetime(dataframe[TIMESTAMP_COLUMN], format=TIMESTAMP_FORMAT, errors="coerce")
    invalid = timestamps.isna()
    if invalid.any():
        lines = (invalid[invalid].index[:3] + 2).tolist()  # +2: header line, then 1-based rows
        raise IngestionError(
            f"{path.name}: invalid or missing timestamps (expected '{TIMESTAMP_FORMAT}') "
            f"at CSV lines {lines}."
        )
    return (timestamps - timestamps.iloc[0]).dt.total_seconds()


def _channel_values(dataframe: pd.DataFrame, path: Path):
    channel_data = dataframe.loc[:, list(SKAB_CHANNELS)]
    if not all(pd.api.types.is_numeric_dtype(channel_data[c]) for c in SKAB_CHANNELS):
        raise IngestionError(f"Non-numeric sensor values detected in {path.name}.")
    if channel_data.isna().any().any():
        raise IngestionError(f"Missing sensor values detected in {path.name}.")
    return channel_data.itertuples(index=False, name=None)


def _labels(dataframe: pd.DataFrame, path: Path, expect_labels: bool) -> tuple[bool, ...]:
    if ANOMALY_COLUMN not in dataframe.columns:
        if expect_labels:
            raise IngestionError(
                f"{path.name}: missing '{ANOMALY_COLUMN}' column. Pass expect_labels=False only "
                f"for anomaly-free recordings."
            )
        return (False,) * len(dataframe)  # anomaly-free recording: every sample is normal

    values = dataframe[ANOMALY_COLUMN]
    if values.isna().any():
        raise IngestionError(f"Missing anomaly labels detected in {path.name}.")
    if not values.isin((0, 1)).all():
        raise IngestionError(f"Anomaly labels must contain only 0 or 1: {path.name}")
    return tuple(bool(v) for v in values)