from typing import Any

from app.normalization import clean_optional_str
from app.schemas.ingest import EmailIngestPayload, NormalizedEvent
from app.schemas.lead import ChannelType


class EmailAdapter:
    """Adapter that normalizes email fixtures into NormalizedEvent."""

    channel: ChannelType = "email"

    def normalize(self, raw_payload: dict[str, Any]) -> NormalizedEvent:
        payload = EmailIngestPayload.model_validate(raw_payload)
        subject = clean_optional_str(payload.subject)
        body = payload.body.strip()
        message = f"{subject}\n\n{body}" if subject is not None else body
        return NormalizedEvent(
            channel=self.channel,
            external_id=payload.message_id,
            occurred_at=payload.received_at,  # type: ignore[arg-type]
            name=payload.from_name,
            email=payload.from_email,  # type: ignore[arg-type]
            phone=None,
            company=None,
            message=message,
            subject=subject,
        )
