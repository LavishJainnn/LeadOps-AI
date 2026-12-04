from typing import Any, Protocol

from app.schemas.ingest import NormalizedEvent
from app.schemas.lead import ChannelType


class ChannelAdapter(Protocol):
    """Protocol implemented by every inbound channel normalization adapter."""

    channel: ChannelType

    def normalize(self, raw_payload: dict[str, Any]) -> NormalizedEvent:
        """Validate a raw channel payload and return a canonical NormalizedEvent."""
        ...
