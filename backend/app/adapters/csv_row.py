from typing import Any

from app.schemas.ingest import CsvIngestPayload, NormalizedEvent
from app.schemas.lead import ChannelType


class CsvRowAdapter:
    """Adapter that normalizes single CSV row fixtures into NormalizedEvent."""

    channel: ChannelType = "csv"

    def normalize(self, raw_payload: dict[str, Any]) -> NormalizedEvent:
        payload = CsvIngestPayload.model_validate(raw_payload)
        return NormalizedEvent(
            channel=self.channel,
            external_id=payload.row_id,
            occurred_at=payload.created_at,  # type: ignore[arg-type]
            name=payload.name,
            email=payload.email,  # type: ignore[arg-type]
            phone=payload.phone,
            company=payload.company,
            message=payload.enquiry,
            subject=None,
        )
