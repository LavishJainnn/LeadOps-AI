from typing import Any

from app.schemas.ingest import NormalizedEvent, WebIngestPayload
from app.schemas.lead import ChannelType


class WebFormAdapter:
    """Adapter that normalizes web-form submissions into NormalizedEvent."""

    channel: ChannelType = "web"

    def normalize(self, raw_payload: dict[str, Any]) -> NormalizedEvent:
        payload = WebIngestPayload.model_validate(raw_payload)
        return NormalizedEvent(
            channel=self.channel,
            external_id=payload.submission_id,
            occurred_at=payload.submitted_at,  # type: ignore[arg-type]
            name=payload.name,
            email=payload.email,  # type: ignore[arg-type]
            phone=payload.phone,
            company=payload.company,
            message=payload.message,
            subject=None,
        )
