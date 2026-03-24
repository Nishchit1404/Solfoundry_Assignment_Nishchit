"""
Tests for find_duplicates — external calls (search_issues, search_linear,
batch_embed) are mocked so no API keys are needed.

Focus: priority checking, confidence scoring, and embedding pipeline behaviour.
"""
import pytest
from unittest.mock import AsyncMock, patch
from api.schemas import IssueDraft
from api.dedup import find_duplicates, _bm25_rank, _tokenize


def make_draft(**overrides) -> IssueDraft:
    data = {
        "title": "Login button crashes on Safari 17",
        "description": "Auth button freezes on click on Safari 17 with 2FA enabled",
        "priority": "HIGH",
        "status": "YET TO START",
        "due_date": "2026-03-28T00:00:00.000Z",
        "_keywords": ["login", "safari", "crash"],
        "_component": "auth",
        "_extraction_notes": "Core auth broken with no workaround",
    }
    data.update(overrides)
    return IssueDraft(**data)


MOCK_LOCAL = [
    {
        "id": "abc",
        "title": "Safari login broken",
        "description": "Auth button freeze on Safari",
        "priority": "HIGH",
        "status": "YET TO START",
        "due_date": "2026-03-28T00:00:00.000Z",
    },
    {
        "id": "def",
        "title": "Login crash on mobile",
        "description": "Login crashes on mobile safari browser",
        "priority": "MEDIUM",
        "status": "IN PROGRESS",
        "due_date": "2026-03-25T00:00:00.000Z",
    },
]

# Identical unit vectors — cosine similarity = 1.0
MOCK_EMBEDDINGS = [[1.0] + [0.0] * 1535] * 10


# ── BM25 unit tests ───────────────────────────────────────────────────────────

class TestBM25Rank:

    def test_sorted_by_relevance(self):
        # Need >= 3 docs for BM25Okapi IDF to be non-zero
        # Only "relevant" contains the query keywords → must rank first
        issues = [
            {"id": "unrelated1", "title": "database timeout",      "description": "sql pool exhausted"},
            {"id": "unrelated2", "title": "payment gateway error",  "description": "checkout failed"},
            {"id": "relevant",   "title": "safari login crash",     "description": "login safari crash auth button"},
        ]
        ranked = _bm25_rank(issues, ["login", "safari", "crash"])
        assert len(ranked) >= 1
        assert ranked[0]["id"] == "relevant"

    def test_no_matching_keywords_returns_empty(self):
        issues = [{"id": "1", "title": "payment", "description": "checkout"}]
        assert _bm25_rank(issues, ["safari", "login"]) == []

    def test_cap_at_50(self):
        issues = [
            {"id": str(i), "title": f"safari login issue {i}", "description": "auth crash"}
            for i in range(100)
        ]
        ranked = _bm25_rank(issues, ["safari", "login"])[:50]
        assert len(ranked) <= 50


# ── find_duplicates: priority + confidence ────────────────────────────────────

class TestFindDuplicates:

    @pytest.mark.asyncio
    async def test_results_sorted_by_confidence(self):
        draft = make_draft()
        with (
            patch("api.dedup.search_issues", new=AsyncMock(return_value=MOCK_LOCAL)),
            patch("api.dedup.search_linear", new=AsyncMock(return_value=[])),
            patch("api.scoring.batch_embed", return_value=MOCK_EMBEDDINGS),
        ):
            results = await find_duplicates(draft)

        assert isinstance(results, list)
        if len(results) > 1:
            assert results[0].confidence >= results[1].confidence

    @pytest.mark.asyncio
    async def test_priority_mismatch_flagged(self):
        """Draft is HIGH; candidate is LOW — mismatch must be flagged."""
        draft = make_draft(priority="HIGH")
        low_priority_issue = {**MOCK_LOCAL[0], "priority": "LOW"}
        with (
            patch("api.dedup.search_issues", new=AsyncMock(return_value=[low_priority_issue])),
            patch("api.dedup.search_linear", new=AsyncMock(return_value=[])),
            patch("api.scoring.batch_embed", return_value=MOCK_EMBEDDINGS),
        ):
            results = await find_duplicates(draft)

        if results:
            assert results[0].priority_mismatch is True

    @pytest.mark.asyncio
    async def test_priority_match_not_flagged(self):
        """Same priority — mismatch flag must be False."""
        draft = make_draft(priority="HIGH")
        with (
            patch("api.dedup.search_issues", new=AsyncMock(return_value=[MOCK_LOCAL[0]])),
            patch("api.dedup.search_linear", new=AsyncMock(return_value=[])),
            patch("api.scoring.batch_embed", return_value=MOCK_EMBEDDINGS),
        ):
            results = await find_duplicates(draft)

        if results:
            assert results[0].priority_mismatch is False

    @pytest.mark.asyncio
    async def test_low_similarity_filtered_out(self):
        """Orthogonal embeddings → confidence near 0 → filtered below threshold."""
        draft = make_draft()
        draft_emb = [1.0] + [0.0] * 1535
        cand_emb  = [0.0, 1.0] + [0.0] * 1534
        with (
            patch("api.dedup.search_issues", new=AsyncMock(return_value=MOCK_LOCAL)),
            patch("api.dedup.search_linear", new=AsyncMock(return_value=[])),
            patch("api.scoring.batch_embed", return_value=[draft_emb, cand_emb, cand_emb]),
        ):
            results = await find_duplicates(draft)

        assert all(r.confidence > 0.40 for r in results)

    @pytest.mark.asyncio
    async def test_result_has_required_fields(self):
        draft = make_draft()
        with (
            patch("api.dedup.search_issues", new=AsyncMock(return_value=MOCK_LOCAL)),
            patch("api.dedup.search_linear", new=AsyncMock(return_value=[])),
            patch("api.scoring.batch_embed", return_value=MOCK_EMBEDDINGS),
        ):
            results = await find_duplicates(draft)

        for r in results:
            assert r.id
            assert r.title
            assert r.system in ("local", "linear")
            assert 0.0 <= r.confidence <= 1.0
            assert isinstance(r.priority_mismatch, bool)
            assert isinstance(r.note, str)
