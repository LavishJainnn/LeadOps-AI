from typing import Any

from app.schemas.ingest import NormalizedEvent, WhatsAppIngestPayload
from app.schemas.lead import ChannelType


class WhatsAppAdapter:
    """Adapter that normalizes WhatsApp fixtures into NormalizedEvent."""

    channel: ChannelType = "whatsapp"

    def normalize(self, raw_payload: dict[str, Any]) -> NormalizedEvent:
        payload = WhatsAppIngestPayload.model_validate(raw_payload)
        return NormalizedEvent(
            channel=self.channel,
            external_id=payload.message_id,
            occurred_at=payload.timestamp,  # type: ignore[arg-type]
            name=payload.profile_name,
            email=None,
            phone=payload.sender_phone,
            company=None,
            message=payload.text,
            subject=None,
        )
