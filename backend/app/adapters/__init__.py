from typing import Any

from app.adapters.base import ChannelAdapter
from app.adapters.csv_import import CsvImportAdapter, CsvParsedRow
from app.adapters.csv_row import CsvRowAdapter
from app.adapters.email import EmailAdapter
from app.adapters.web import WebFormAdapter
from app.adapters.whatsapp import WhatsAppAdapter
from app.exceptions import DomainError
from app.schemas.ingest import NormalizedEvent
from app.schemas.lead import ChannelType

ADAPTERS: dict[ChannelType, ChannelAdapter] = {
    "web": WebFormAdapter(),
    "email": EmailAdapter(),
    "whatsapp": WhatsAppAdapter(),
    "csv": CsvRowAdapter(),
}


class ChannelNormalizationService:
    """Common normalization service dispatching raw channel payloads to registered adapters."""

    def __init__(
        self, adapters: dict[ChannelType, ChannelAdapter] | None = None
    ) -> None:
        self._adapters: dict[ChannelType, ChannelAdapter] = (
            dict(adapters) if adapters is not None else dict(ADAPTERS)
        )

    def get_adapter(self, channel: ChannelType) -> ChannelAdapter:
        """Return the normalization adapter registered for the given channel."""
        adapter = self._adapters.get(channel)
        if adapter is None:
            raise DomainError(422, "UNSUPPORTED_CHANNEL", f"Unsupported channel: {channel}")
        return adapter

    def normalize(
        self, channel: ChannelType, raw_payload: dict[str, Any]
    ) -> NormalizedEvent:
        """Normalize a raw channel payload into a canonical NormalizedEvent."""
        return self.get_adapter(channel).normalize(raw_payload)


default_normalization_service = ChannelNormalizationService()


def get_adapter(channel: ChannelType) -> ChannelAdapter:
    """Return the normalization adapter registered for the given channel."""
    return default_normalization_service.get_adapter(channel)


def normalize_channel_payload(
    channel: ChannelType, raw_payload: dict[str, Any]
) -> NormalizedEvent:
    """Normalize a raw channel payload into a canonical NormalizedEvent."""
    return default_normalization_service.normalize(channel, raw_payload)


__all__ = [
    "ADAPTERS",
    "ChannelAdapter",
    "ChannelNormalizationService",
    "CsvImportAdapter",
    "CsvParsedRow",
    "CsvRowAdapter",
    "EmailAdapter",
    "WebFormAdapter",
    "WhatsAppAdapter",
    "default_normalization_service",
    "get_adapter",
    "normalize_channel_payload",
]
