"""
Unit tests for scoring functions — no external API calls needed.
"""
import pytest
from datetime import datetime, timezone, timedelta
from api.scoring import recency_score, duplicate_note, compute_confidence, cosine_similarity
from api.schemas import IssueDraft


# ── helpers ──────────────────────────────────────────────────────────────────

def days_ago(n: int) -> str:
    dt = datetime.now(timezone.utc) - timedelta(days=n)
    return dt.isoformat()


def days_ahead(n: int) -> str:
    dt = datetime.now(timezone.utc) + timedelta(days=n)
    return dt.isoformat()


def make_candidate(status: str, due_date: str, priority: str = "HIGH") -> dict:
    return {
        "id": "test-id",
        "title": "Test issue",
        "description": "Some description",
        "status": status,
        "priority": priority,
        "due_date": due_date,
    }


def make_draft(**overrides) -> IssueDraft:
    data = {
        "title": "Login button crashes on Safari 17",
        "description": "Auth button freezes on click on Safari 17 with 2FA enabled",
        "priority": "HIGH",
        "status": "YET TO START",
        "due_date": days_ahead(7),
        "_keywords": ["login", "safari", "crash"],
        "_component": "auth",
        "_extraction_notes": "Core auth broken",
    }
    data.update(overrides)
    return IssueDraft(**data)


# ── recency_score ─────────────────────────────────────────────────────────────

class TestRecencyScore:

    def test_in_progress_always_1(self):
        c = make_candidate("IN PROGRESS", days_ago(200))
        assert recency_score(c) == 1.0

    def test_yet_to_start_always_09(self):
        c = make_candidate("YET TO START", days_ago(200))
        assert recency_score(c) == 0.9

    def test_done_due_in_future_returns_1(self):
        c = make_candidate("DONE", days_ahead(5))
        assert recency_score(c) == 1.0

    def test_done_recent_decays(self):
        c = make_candidate("DONE", days_ago(45))
        score = recency_score(c)
        assert 0.1 < score < 1.0

    def test_done_45_days_ago(self):
        c = make_candidate("DONE", days_ago(45))
        expected = round(1.0 - 45 / 90, 6)
        assert abs(recency_score(c) - expected) < 0.01

    def test_done_90_days_returns_floor(self):
        c = make_candidate("DONE", days_ago(90))
        assert recency_score(c) == pytest.approx(0.1, abs=0.01)

    def test_done_200_days_returns_floor(self):
        c = make_candidate("DONE", days_ago(200))
        assert recency_score(c) == 0.1

    def test_done_malformed_date_returns_neutral(self):
        c = make_candidate("DONE", "not-a-date")
        assert recency_score(c) == 0.5

    def test_unknown_status_returns_neutral(self):
        c = make_candidate("UNKNOWN", days_ago(10))
        assert recency_score(c) == 0.5

    def test_in_progress_beats_yet_to_start(self):
        ip = make_candidate("IN PROGRESS", days_ago(0))
        yts = make_candidate("YET TO START", days_ago(0))
        assert recency_score(ip) > recency_score(yts)

    def test_recent_done_beats_old_done(self):
        recent = make_candidate("DONE", days_ago(10))
        old = make_candidate("DONE", days_ago(89))
        assert recency_score(recent) > recency_score(old)


# ── duplicate_note ────────────────────────────────────────────────────────────

class TestDuplicateNote:

    def test_in_progress_note(self):
        c = make_candidate("IN PROGRESS", days_ago(0))
        assert "active" in duplicate_note(c).lower() or "working" in duplicate_note(c).lower()

    def test_yet_to_start_note(self):
        c = make_candidate("YET TO START", days_ago(0))
        assert "backlog" in duplicate_note(c).lower()

    def test_done_recent_regression_note(self):
        c = make_candidate("DONE", days_ago(10))
        note = duplicate_note(c)
        assert "regression" in note.lower() or "days ago" in note.lower()

    def test_done_medium_recurring_note(self):
        c = make_candidate("DONE", days_ago(60))
        note = duplicate_note(c)
        assert "days ago" in note.lower()

    def test_done_old_fresh_occurrence_note(self):
        c = make_candidate("DONE", days_ago(150))
        note = duplicate_note(c)
        assert "fresh" in note.lower() or "occurrence" in note.lower()

    def test_done_malformed_date_note(self):
        c = make_candidate("DONE", "bad-date")
        note = duplicate_note(c)
        assert note != ""

    def test_unknown_status_empty_note(self):
        c = make_candidate("UNKNOWN", days_ago(10))
        assert duplicate_note(c) == ""


# ── compute_confidence ────────────────────────────────────────────────────────

class TestComputeConfidence:

    def _identical_emb(self):
        return [1.0] + [0.0] * 1535

    def _orthogonal_emb(self):
        return [0.0, 1.0] + [0.0] * 1534

    def test_identical_embeddings_active_high_score(self):
        draft = make_draft()
        candidate = make_candidate("IN PROGRESS", days_ahead(7), priority="HIGH")
        emb = self._identical_emb()
        score, _, _, _ = compute_confidence(draft, candidate, emb, emb, system="local")
        assert score >= 0.90  # sem=1.0, recency=1.0, priority_bonus=0.10

    def test_orthogonal_embeddings_low_score(self):
        draft = make_draft()
        candidate = make_candidate("IN PROGRESS", days_ahead(7), priority="HIGH")
        score, _, _, _ = compute_confidence(
            draft, candidate, self._identical_emb(), self._orthogonal_emb(), system="local"
        )
        assert score < 0.50

    def test_priority_match_adds_bonus(self):
        draft = make_draft(priority="HIGH")
        emb = self._identical_emb()
        same = make_candidate("YET TO START", days_ahead(7), priority="HIGH")
        diff = make_candidate("YET TO START", days_ahead(7), priority="LOW")
        score_same, _, _, _ = compute_confidence(draft, same, emb, emb, system="local")
        score_diff, _, _, _ = compute_confidence(draft, diff, emb, emb, system="local")
        assert score_same > score_diff

    def test_priority_mismatch_flag(self):
        draft = make_draft(priority="HIGH")
        emb = self._identical_emb()
        candidate = make_candidate("IN PROGRESS", days_ahead(7), priority="LOW")
        _, _, p_mismatch, _ = compute_confidence(draft, candidate, emb, emb, system="local")
        assert p_mismatch is True

    def test_priority_match_no_mismatch_flag(self):
        draft = make_draft(priority="HIGH")
        emb = self._identical_emb()
        candidate = make_candidate("IN PROGRESS", days_ahead(7), priority="HIGH")
        _, _, p_mismatch, _ = compute_confidence(draft, candidate, emb, emb, system="local")
        assert p_mismatch is False

    def test_score_capped_at_1(self):
        draft = make_draft(priority="HIGH")
        emb = self._identical_emb()
        candidate = make_candidate("IN PROGRESS", days_ahead(7), priority="HIGH")
        score, _, _, _ = compute_confidence(draft, candidate, emb, emb, system="local")
        assert score <= 1.0

    def test_active_beats_stale_same_semantics(self):
        draft = make_draft()
        emb = self._identical_emb()
        active = make_candidate("IN PROGRESS", days_ahead(7), priority="HIGH")
        stale = make_candidate("DONE", days_ago(200), priority="HIGH")
        score_active, _, _, _ = compute_confidence(draft, active, emb, emb, system="local")
        score_stale, _, _, _ = compute_confidence(draft, stale, emb, emb, system="local")
        assert score_active > score_stale

    def test_note_populated(self):
        draft = make_draft()
        emb = self._identical_emb()
        candidate = make_candidate("IN PROGRESS", days_ahead(7))
        _, _, _, note = compute_confidence(draft, candidate, emb, emb, system="local")
        assert note != ""


# ── cosine_similarity ─────────────────────────────────────────────────────────

class TestCosineSimilarity:

    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-6)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-6)

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-6)
