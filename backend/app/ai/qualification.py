from app.schemas.extraction import LeadExtractionPayload, QualificationStatus


def compute_qualification(
    extraction: LeadExtractionPayload,
    *,
    has_valid_contact: bool,
) -> QualificationStatus:
    """Deterministically compute review qualification from extracted fields and contact availability."""
    if extraction.category == "other":
        return "out_of_scope"
    if not has_valid_contact:
        return "needs_info"
    if extraction.category == "unknown" or len(extraction.requirements) == 0:
        return "needs_info"
    return "ready"
