import os
from datetime import datetime, timezone

import numpy as np
from openai import OpenAI
from google import genai

_openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
_genai_client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# EMBEDDING_PROVIDER: "openai" | "google"
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "google")


def batch_embed(texts: list[str]) -> list[list[float]]:
    """Embed multiple texts in a single API call. Returns embeddings in input order."""
    if EMBEDDING_PROVIDER == "google":
        model = os.getenv("GOOGLE_EMBEDDING_MODEL", "gemini-embedding-001")
        result = _genai_client.models.embed_content(
            model=model,
            contents=[t if t.strip() else " " for t in texts],
        )
        return [list(e.values) for e in result.embeddings]

    # default: openai
    model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    response = _openai_client.embeddings.create(
        input=[t if t.strip() else " " for t in texts],
        model=model,
    )
    return [e.embedding for e in sorted(response.data, key=lambda x: x.index)]


def cosine_similarity(a, b) -> float:
    a, b = np.array(a), np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _days_since_due(due_date_str: str) -> int:
    due = datetime.fromisoformat(due_date_str.replace("Z", "+00:00"))
    return (datetime.now(timezone.utc) - due).days


def recency_score(candidate: dict) -> float:
    status = candidate.get("status", "")

    if status == "IN PROGRESS":
        return 1.0   # actively being worked on — strongest signal

    if status == "YET TO START":
        return 0.9   # open and unassigned — strong signal

    if status == "DONE":
        try:
            days = _days_since_due(candidate["due_date"])

            if days < 0:
                return 1.0                          # resolved early — just completed

            if days <= 90:
                return max(0.1, 1.0 - days / 90)   # linear decay, never fully drops out

            return 0.1                              # 90+ days — stale but weakly relevant

        except Exception:
            return 0.5  # malformed date — neutral fallback

    return 0.5  # unknown status — neutral


def duplicate_note(candidate: dict) -> str:
    status = candidate.get("status", "")

    if status == "IN PROGRESS":
        return "Currently being worked on — filing this would duplicate active work"

    if status == "YET TO START":
        return "Open and unassigned — same problem already in the backlog"

    if status == "DONE":
        try:
            days = _days_since_due(candidate["due_date"])
            if days < 0:
                return "Recently resolved (before deadline) — possible regression"
            if days <= 30:
                return f"Resolved ~{days} days ago — likely a regression"
            if days <= 90:
                return f"Resolved ~{days} days ago — may be a recurring issue"
            return f"Resolved ~{days}+ days ago — possibly a fresh occurrence"
        except Exception:
            return "Previously resolved — timing unknown"

    return ""


def compute_confidence(
    draft,
    candidate: dict,
    draft_emb: list[float],
    candidate_emb: list[float],
    system: str,
) -> tuple[float, str, bool, str]:
    # 1. Semantic similarity — primary identity signal (80%)
    sem = cosine_similarity(draft_emb, candidate_emb)

    # 2. Recency — owns all status + timing logic (20%)
    #    Replaces separate status_weight which was redundant with this signal
    r_score = recency_score(candidate)

    # 3. Priority — additive bonus only, never penalises a genuine semantic match
    candidate_priority = candidate.get("priority", "")
    priority_match = candidate_priority == draft.priority
    priority_bonus = 0.10 if priority_match else 0.0

    score = round(
        min(
            0.70 * sem
            + 0.30 * r_score
            + priority_bonus,
            1.0,
        ),
        3,
    )

    p_mismatch = not priority_match
    reason = _build_reason(sem, r_score, p_mismatch, candidate.get("status", ""))
    note = duplicate_note(candidate)
    return score, reason, p_mismatch, note


def _build_reason(sem: float, r_score: float, priority_mismatch: bool, status: str) -> str:
    parts = []

    if sem > 0.7:
        parts.append("near-identical description")
    elif sem > 0.4:
        parts.append("descriptions are moderately similar")
    else:
        parts.append("low description similarity")

    if status == "IN PROGRESS":
        parts.append("currently active")
    elif status == "YET TO START":
        parts.append("open in backlog")
    elif status in ("DONE", "Done"):
        if r_score >= 0.7:
            parts.append("recently resolved")
        elif r_score >= 0.1:
            parts.append("resolved some time ago")
        else:
            parts.append("resolved long ago")

    if priority_mismatch:
        parts.append("Priority differs — consider reviewing severity of existing issue")

    return ". ".join(parts) if parts else "low overall similarity"
