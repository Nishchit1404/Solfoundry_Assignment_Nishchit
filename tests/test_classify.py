import pytest
from api.classifier import classify


@pytest.mark.asyncio
async def test_real_bug_is_issue():
    result = await classify("Login button crashes on Safari 17")
    assert result.is_issue is True


@pytest.mark.asyncio
async def test_question_is_not_an_issue():
    result = await classify("How does authentication work?")
    assert result.is_issue is False
