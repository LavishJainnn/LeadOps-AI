from datetime import datetime, timezone
import re
from typing import Any

E164_PHONE_REGEX = re.compile(r"^\+[1-9]\d{7,14}$")


def clean_optional_str(value: Any) -> Any:
    """Strip surrounding whitespace from strings and convert blank strings to None."""
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    return stripped if stripped else None


def clean_required_str(value: Any) -> Any:
    """Strip surrounding whitespace from required strings without converting to None."""
    if not isinstance(value, str):
        return value
    return value.strip()


def normalize_email_str(value: Any) -> Any:
    """Strip whitespace and lowercase email strings; blank strings become None."""
    cleaned = clean_optional_str(value)
    if cleaned is None:
        return None
    if not isinstance(cleaned, str):
        return cleaned
    return cleaned.lower()


def normalize_e164_phone(value: Any) -> Any:
    """Normalize formatting around E.164 phone numbers and validate strict E.164 format."""
    cleaned = clean_optional_str(value)
    if cleaned is None:
        return None
    if not isinstance(cleaned, str):
        return cleaned
    if cleaned.startswith("+"):
        cleaned = "+" + re.sub(r"[\s\-\(\)]+", "", cleaned[1:])
    if not E164_PHONE_REGEX.match(cleaned):
        raise ValueError("Phone number must be in E.164 format (e.g. +919876543210)")
    return cleaned


def normalize_utc_datetime(value: Any) -> datetime:
    """Parse an ISO-8601 datetime with explicit timezone and normalize it to UTC."""
    if isinstance(value, bool) or isinstance(value, (int, float)):
        raise ValueError("Timestamp must be an ISO-8601 datetime string with timezone")

    if isinstance(value, str):
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Timestamp must not be empty")
        if "T" not in trimmed and " " not in trimmed:
            raise ValueError("Timestamp must include both date and time components")
        try:
            dt = datetime.fromisoformat(trimmed)
        except ValueError as exc:
            raise ValueError("Invalid ISO-8601 timestamp") from exc
    elif isinstance(value, datetime):
        dt = value
    else:
        raise ValueError("Timestamp must be an ISO-8601 datetime string with timezone")

    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Timestamp must include timezone information (e.g. Z or +00:00)")

    return dt.astimezone(timezone.utc)
