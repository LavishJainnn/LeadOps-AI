from typing import Any

from app.adapters.base import ChannelAdapter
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


def get_adapter(channel: ChannelType) -> ChannelAdapter:
    """Return the normalization adapter registered for the given channel."""
    adapter = ADAPTERS.get(channel)
    if adapter is None:
        raise DomainError(422, "UNSUPPORTED_CHANNEL", f"Unsupported channel: {channel}")
    return adapter


def normalize_channel_payload(
    channel: ChannelType, raw_payload: dict[str, Any]
) -> NormalizedEvent:
    """Normalize a raw channel payload into a canonical NormalizedEvent."""
    return get_adapter(channel).normalize(raw_payload)


__all__ = [
    "ADAPTERS",
    "ChannelAdapter",
    "CsvRowAdapter",
    "EmailAdapter",
    "WebFormAdapter",
    "WhatsAppAdapter",
    "get_adapter",
    "normalize_channel_payload",
]
