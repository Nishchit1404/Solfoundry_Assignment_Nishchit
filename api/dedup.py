import re
import asyncio

import numpy as np
from rank_bm25 import BM25Okapi

from api.schemas import IssueDraft, DuplicateMatch
from api.linear_client import search_linear
from mcp_server.ticketing_client import search_issues
from api.scoring import batch_embed, compute_confidence


def _tokenize(text: str) -> list[str]:
    return re.findall(r'\b\w+\b', text.lower())


def _bm25_rank(issues: list[dict], keywords: list[str]) -> list[dict]:
    """
    Rank issues by BM25 relevance against draft keywords.
    Returns issues with score > 0, sorted descending. Used for retrieval only.
    """
    corpus = [
        _tokenize(issue.get("title", "") + " " + issue.get("description", ""))
        for issue in issues
    ]
    bm25 = BM25Okapi(corpus)
    query = _tokenize(" ".join(keywords))
    raw_scores = bm25.get_scores(query)

    ranked = [
        issues[i]
        for i in np.argsort(raw_scores)[::-1]
        if raw_scores[i] > 0
    ]
    return ranked


async def find_duplicates(draft: IssueDraft) -> list[DuplicateMatch]:
    keywords_query = " ".join(draft._keywords)

    # Fetch local + Linear in parallel — no priority filter
    local_raw, linear_candidates = await asyncio.gather(
        search_issues(
            query_title=keywords_query,
            query_status="YET TO START,IN PROGRESS",
            page_size=100,
        ),
        search_linear(keywords_query),
    )

    # BM25 for retrieval only — top 50, score not carried forward
    local_candidates = _bm25_rank(local_raw, draft._keywords)[:50]

    # All candidates together
    all_candidates = [
        (issue, "local") for issue in local_candidates
    ] + [
        (issue, "linear") for issue in linear_candidates
    ]

    if not all_candidates:
        return []

    # Single batch embed: draft + all candidates
    texts = [draft.description] + [c.get("description", "") for c, _ in all_candidates]
    embeddings = batch_embed(texts)
    draft_emb = embeddings[0]
    candidate_embs = embeddings[1:]

    all_matches = []
    for i, (issue, system) in enumerate(all_candidates):
        score, reason, p_mismatch, note = compute_confidence(
            draft, issue, draft_emb, candidate_embs[i], system=system,
        )
        all_matches.append(
            DuplicateMatch(
                system=system,
                id=issue["id"],
                title=issue["title"],
                status=issue.get("status", ""),
                priority=issue.get("priority", ""),
                confidence=score,
                reason=reason,
                note=note,
                priority_mismatch=p_mismatch,
            )
        )

    return sorted(
        [m for m in all_matches if m.confidence > 0.40],
        key=lambda x: x.confidence,
        reverse=True,
    )
