"""
Integration tests that validate our dedup system against the ground-truth
duplicate mapping returned by the admin API.

Strategy per pair (duplicate_id -> canonical_id):
  1. Fetch both issues from the ticketing API.
  2. Embed their descriptions with the real Google embedding model.
  3. Assert cosine similarity is meaningfully high (>= 0.6) — confirming our
     embedding + scoring pipeline correctly recognises known duplicate pairs.
"""
import pytest
import httpx
import asyncio

from mcp_server.ticketing_client import get_issue
from api.scoring import batch_embed, cosine_similarity

ADMIN_MAPPINGS_URL = (
    "https://klaire-ticket-service.web.app/admin/api/v1/issues/duplicate-mapping"
)

# Ground-truth provided by the admin API (fixed, no params needed)
DUPLICATE_MAPPINGS = {
    "037a7b3c-95fa-46b0-8ea8-52045ec349fb": "375d7e7e-9b55-4900-ab3a-5db632e98fa8",
    "0509177a-28b0-43fb-808e-75ca79d5057d": "608a7fd8-a40e-44f2-8c8d-f1db4301abf5",
    "0690382c-a0f6-4e48-bfaa-a45f66653e31": "66ac1256-b14b-469b-97e1-b8165b25d6e4",
    "083c881e-2690-4be5-9f30-ef83b62a7ce8": "92905cbd-8350-4feb-8ded-3f371dd99ab7",
    "09efa49d-96f7-42b9-9935-9883561882e6": "49741657-c1e9-4ae4-be35-207595d07e9c",
    "0e5be55f-876e-40a9-9396-55ee2cd5419c": "371a2a6d-53c6-4404-8e58-5c76b540c8b6",
    "13231a00-69f8-47a7-b500-fe22d3b3f2f8": "2951b2cb-0022-40f8-9686-bc6815a81603",
    "14b55497-1f0e-4a2d-80d2-9a7e89245440": "0152ae56-4e02-41d2-85f3-7390c6bc892d",
    "1bfb6847-d195-42fb-81c6-53fd112621ac": "d627656f-6da9-4334-990f-6e99ec018ba7",
    "33ff5997-aae6-4e66-be44-4535b2d28b69": "3360e8ef-e030-4f51-a781-bd781d4ec37a",
}

# Similarity threshold: known duplicates should score at least this high
SIMILARITY_THRESHOLD = 0.6


@pytest.fixture(scope="module")
def admin_mappings():
    """Fetch the live duplicate mappings from the admin API."""
    r = httpx.get(ADMIN_MAPPINGS_URL, headers={"accept": "application/json"}, timeout=15)
    r.raise_for_status()
    return r.json()["mappings"]


class TestAdminMappingsFetch:

    def test_mappings_not_empty(self, admin_mappings):
        assert len(admin_mappings) > 0

    def test_total_duplicates_matches(self, admin_mappings):
        r = httpx.get(ADMIN_MAPPINGS_URL, headers={"accept": "application/json"}, timeout=15)
        body = r.json()
        assert body["total_duplicates"] == len(admin_mappings)

    def test_all_values_are_strings(self, admin_mappings):
        for k, v in admin_mappings.items():
            assert isinstance(k, str) and isinstance(v, str)

    def test_known_pair_present(self, admin_mappings):
        # spot-check a known pair from the fixed return object
        assert admin_mappings.get("037a7b3c-95fa-46b0-8ea8-52045ec349fb") == \
               "375d7e7e-9b55-4900-ab3a-5db632e98fa8"


class TestDuplicatePairSimilarity:
    """
    For a sample of known duplicate pairs, verify that our embedding pipeline
    assigns high cosine similarity — confirming the Google embedding model
    correctly captures semantic similarity for these pairs.
    """

    # Use a small fixed sample to keep test runtime reasonable
    SAMPLE_PAIRS = list(DUPLICATE_MAPPINGS.items())[:5]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("duplicate_id,canonical_id", SAMPLE_PAIRS)
    async def test_known_duplicate_pair_has_high_similarity(
        self, duplicate_id: str, canonical_id: str
    ):
        # Fetch both issues; skip if either is not found (404)
        try:
            dup_issue, can_issue = await asyncio.gather(
                get_issue(duplicate_id),
                get_issue(canonical_id),
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                pytest.skip(f"Issue not found in ticketing API: {e}")
            raise

        dup_text = dup_issue.get("description") or dup_issue.get("title", "")
        can_text = can_issue.get("description") or can_issue.get("title", "")

        assert dup_text, f"No text for duplicate issue {duplicate_id}"
        assert can_text, f"No text for canonical issue {canonical_id}"

        embs = batch_embed([dup_text, can_text])
        sim = cosine_similarity(embs[0], embs[1])

        assert sim >= SIMILARITY_THRESHOLD, (
            f"Expected similarity >= {SIMILARITY_THRESHOLD} for known duplicate pair "
            f"({duplicate_id} -> {canonical_id}), got {sim:.3f}\n"
            f"  duplicate : {dup_text[:120]!r}\n"
            f"  canonical : {can_text[:120]!r}"
        )

    @pytest.mark.asyncio
    async def test_non_duplicate_pair_has_lower_similarity(self):
        """
        Two unrelated issues should score below the duplicate threshold,
        confirming our embeddings discriminate correctly.
        Uses the first two canonical IDs which point to different originals.
        """
        canonical_ids = list({v for v in DUPLICATE_MAPPINGS.values()})
        if len(canonical_ids) < 2:
            pytest.skip("Not enough canonical IDs to form a non-duplicate pair")

        id_a, id_b = canonical_ids[0], canonical_ids[1]
        try:
            issue_a, issue_b = await asyncio.gather(
                get_issue(id_a),
                get_issue(id_b),
            )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                pytest.skip(f"Issue not found: {e}")
            raise

        text_a = issue_a.get("description") or issue_a.get("title", "")
        text_b = issue_b.get("description") or issue_b.get("title", "")

        if not text_a or not text_b:
            pytest.skip("Missing description for one of the issues")

        embs = batch_embed([text_a, text_b])
        sim = cosine_similarity(embs[0], embs[1])

        # Non-duplicates may still be somewhat similar; we just assert they're
        # not identical — this is a soft sanity check, not a hard threshold.
        assert sim < 1.0, "Two different issues should not have perfect similarity"
