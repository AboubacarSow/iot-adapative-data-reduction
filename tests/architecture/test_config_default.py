"""Guards on configs/default.yaml: a typo in the file must fail a test, not silently change an experiment."""

from pathlib import Path

import pytest
import yaml

from iot_reduction.ingestion.skab import SKAB_CHANNELS

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"


@pytest.fixture(scope="module")
def config():
    return yaml.safe_load((CONFIG_DIR / "default.yaml").read_text(encoding="utf-8"))


def test_selected_channel_set_exists(config):
    assert config["dataset"]["channels"] in config["channel_sets"]


def test_every_channel_set_uses_known_unique_skab_channels(config):
    for name, channels in config["channel_sets"].items():
        assert len(set(channels)) == len(channels), name
        assert set(channels) <= set(SKAB_CHANNELS), name


def test_the_all_set_is_every_skab_channel_in_order(config):
    assert tuple(config["channel_sets"]["all"]) == SKAB_CHANNELS


def test_calibration_samples_is_a_positive_integer(config):
    value = config["dataset"]["calibration_samples"]

    assert isinstance(value, int) and not isinstance(value, bool)
    assert value >= 1


def test_selected_protocol_exists_in_the_frozen_splits(config):
    splits = yaml.safe_load((CONFIG_DIR / "splits.yaml").read_text(encoding="utf-8"))

    assert config["dataset"]["protocol"] in splits["protocols"]