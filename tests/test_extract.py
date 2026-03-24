"""
Tests for extract_and_generate — makes real LLM calls (Google Gemini).
Kept minimal (3 tests) to stay within free-tier RPM limits.
Covers the core contract: schema validity, field stripping, and priority logic.
"""
import pytest
from api.extractor import extract_and_generate


@pytest.mark.asyncio
async def test_produces_all_required_api_fields():
    """Output must contain all five public fields with correct types."""
    draft = await extract_and_generate("Payment timeout after 3 seconds on checkout")
    assert draft.title
    assert draft.description
    assert draft.priority in ["LOW", "MEDIUM", "HIGH", "URGENT"]
    assert draft.status == "YET TO START"
    assert draft.due_date
    assert len(draft.title) <= 80


@pytest.mark.asyncio
async def test_to_api_fields_strips_internal_fields():
    """to_fields() must not expose internal underscore fields."""
    draft = await extract_and_generate("Checkout button broken on mobile")
    fields = draft.to_fields()
    assert "_keywords" not in fields
    assert "_component" not in fields
    assert "_extraction_notes" not in fields
    assert set(fields.keys()) == {"title", "description", "priority", "status", "due_date"}


@pytest.mark.asyncio
async def test_critical_issue_gets_high_or_urgent():
    """Complete payment failure → must be HIGH or URGENT, never LOW/MEDIUM."""
    draft = await extract_and_generate(
        "Complete payment failure — users cannot checkout at all, revenue impact"
    )
    assert draft.priority in ["HIGH", "URGENT"]
