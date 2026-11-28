"""Abstract interface shared by every data source (SKAB now, BATADAL or others later)."""

from abc import ABC, abstractmethod

from iot_reduction.domain.models import GroundTruth, Recording


class IngestionError(ValueError):
    """Raised when a data file cannot be turned into valid domain objects.

    It subclasses ValueError, so callers can catch either. Third-party exceptions (for example
    from pandas) are converted into this type, so they never leave the ingestion package.
    """


class DataSource(ABC):
    """A collection of recordings that can be listed and loaded by name."""

    @abstractmethod
    def list_recordings(self) -> tuple[str, ...]:
        """Return the names of all available recordings, in a stable (sorted) order."""

    @abstractmethod
    def load(self, name: str) -> tuple[Recording, GroundTruth]:
        """Load one recording and its ground truth by name."""