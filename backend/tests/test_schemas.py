import pytest
from pydantic import ValidationError

from app.schemas.lead import LeadCreate, LeadUpdate


def test_lead_create_normalizes_and_strips_fields() -> None:
    lead = LeadCreate(
        name="  Demo User  ",
        email="  DEMO@Example.COM ",
        phone=" +919876543210 ",
        company="  Demo Co  ",
    )
    assert lead.name == "Demo User"
    assert lead.email == "demo@example.com"
    assert lead.phone == "+919876543210"
    assert lead.company == "Demo Co"
    assert lead.status == "new"


def test_lead_create_empty_optional_strings_become_none() -> None:
    lead = LeadCreate(name="   ", email="", phone="  ", company="")
    assert lead.name is None
    assert lead.email is None
    assert lead.phone is None
    assert lead.company is None


def test_lead_rejects_non_e164_phone() -> None:
    with pytest.raises(ValidationError):
        LeadCreate(phone="9876543210")

    with pytest.raises(ValidationError):
        LeadCreate(phone="+0123456789")


def test_lead_rejects_unexpected_fields() -> None:
    with pytest.raises(ValidationError):
        LeadCreate(name="Demo", unexpected_field="bad")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        LeadUpdate(extra_key=123)  # type: ignore[call-arg]
