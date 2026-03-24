# Intelligent Issue Detection Service

A multi-system issue detection and deduplication service. Accepts a natural-language requirement, decides whether it is a trackable software issue, extracts structured fields, generates a well-formed description, and checks for duplicates across the local ticketing service and Linear — all in a single API call.

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Architecture](#2-architecture)
3. [Repository Structure](#3-repository-structure)
4. [LLM Provider](#4-llm-provider)
5. [Pipeline: Step by Step](#5-pipeline-step-by-step)
6. [Deduplication Strategy](#6-deduplication-strategy)
7. [MCP Server](#7-mcp-server)
8. [Linear MCP via Composio](#8-linear-mcp-via-composio)
9. [API Reference](#9-api-reference)
10. [Data Flow — Field Mapping](#10-data-flow--field-mapping)
11. [Environment Setup](#11-environment-setup)
12. [Running the Service](#12-running-the-service)
13. [Test Suite Overview](#13-test-suite-overview)
14. [Design Decisions](#14-design-decisions)

---

## 1. System Overview

```
POST /analyze  ←  { "requirement": "Login button crashes on Safari 17" }
      │
      ├── Step 1 — Classify: is this a real, actionable issue?
      │     └── No  →  return { "is_issue": false, "message": "Not an issue" }
      │
      ├── Step 2 — Extract + Generate (single LLM call)
      │     └── Produces: title, description, priority, status, due_date
      │                   + internal: _keywords, _component, _extraction_notes
      │
      ├── Step 3 — Find duplicates (parallel search: local + Linear)
      │     ├── BM25 keyword retrieval  →  top 50 candidates
      │     ├── Embedding similarity    →  cosine score per candidate
      │     └── Confidence score        →  filter below 0.40 threshold
      │
      └── Return: { is_issue, generated, duplicates[] }
```

The pipeline is a **fixed three-step sequence** that lives directly in `main.py`. There is no orchestrator layer — the endpoint function is the pipeline.

---

## 2. Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        FastAPI Service                       │
│                       POST /analyze                          │
│                                                              │
│   classify() → extract_and_generate() → find_duplicates()   │
└──────────────────────┬───────────────────┬───────────────────┘
                       │                   │
             ┌─────────▼──────────┐  ┌─────▼──────────────────┐
             │  Local MCP Server  │  │   Linear MCP           │
             │  (Python / stdio)  │  │   (via Composio SSE)   │
             └─────────┬──────────┘  └─────┬──────────────────┘
                       │                   │
             ┌─────────▼──────────┐  ┌─────▼──────────────────┐
             │  Local Ticketing   │  │   Linear Workspace     │
             │  REST API          │  │   (external SaaS)      │
             │  klaire-ticket-    │  │                        │
             │  service.web.app   │  │                        │
             └────────────────────┘  └────────────────────────┘

                    ┌──────────────────────────┐
                    │   Google Gemini API      │
                    │   ├── LLM: classify +   │
                    │   │   extract/generate  │
                    │   └── Embeddings:       │
                    │       semantic scoring  │
                    └──────────────────────────┘
```

| Component | Role |
|---|---|
| **FastAPI service** | Exposes `POST /analyze`, runs the full pipeline inline |
| **Local MCP server** | Python MCP server wrapping the local ticketing REST API |
| **Linear MCP (Composio)** | Hosted MCP for searching Linear issues cross-system |
| **Google Gemini** | LLM for classify + extract/generate, and embeddings for scoring |
| **BM25 (rank-bm25)** | Fast keyword pre-filter before the embedding call |

---

## 3. Repository Structure

```
solfoundary_assignment/
│
├── api/
│   ├── main.py              # FastAPI app — POST /analyze, pipeline sequencing
│   ├── classifier.py        # classify() — LLM binary classification
│   ├── extractor.py         # extract_and_generate() — single LLM call
│   ├── dedup.py             # find_duplicates() — BM25 + embedding + scoring
│   ├── scoring.py           # compute_confidence(), batch_embed(), recency_score()
│   ├── llm.py               # call_llm() — multi-provider LLM abstraction
│   ├── linear_client.py     # search_linear() via Composio MCP
│   └── schemas.py           # Pydantic models: IssueDraft, DuplicateMatch, etc.
│
├── mcp_server/
│   ├── server.py            # MCP server — list_issues, search_issues, get_issue
│   └── ticketing_client.py  # Async HTTP client for the ticketing REST API
│
├── tests/
│   ├── test_scoring.py                # Pure unit — scoring formulas
│   ├── test_dedup.py                  # Unit — BM25, priority, confidence (mocked)
│   ├── test_duplicate_validation.py   # Integration — real embeddings vs ground truth
│   ├── test_classify.py               # Integration — real LLM classification
│   ├── test_extract.py                # Integration — real LLM extraction
│   ├── test_mcp_server.py             # Integration — MCP tool handlers (live API)
│   ├── test_analyze_endpoint.py       # FastAPI input validation
│   └── fixtures/
│       ├── sample_issues.json
│       └── sample_requirements.txt
│
├── conftest.py          # Root pytest config — env loading
├── .env.example         # All required environment variables
├── requirements.txt
└── README.md
```

---

## 4. LLM Provider

All LLM and embedding calls route through `api/llm.py` and `api/scoring.py`, which support three providers switchable via environment variables — no code changes needed.

```bash
# LLM provider
LLM_PROVIDER=google      # gemini-3-flash-preview  (default)
LLM_PROVIDER=anthropic   # claude-sonnet-4-6
LLM_PROVIDER=openai      # gpt-4o-mini

# Embedding provider
EMBEDDING_PROVIDER=google  # gemini-embedding-001  (default)
EMBEDDING_PROVIDER=openai  # text-embedding-3-small
```

---

## 5. Pipeline: Step by Step

### Step 1 — Classify

A fast, cheap LLM call that determines whether the input is a real, actionable software issue. Returns early if not — no embedding, no DB search, no cost beyond one classify call.

**Why classify first?**

Not every string submitted to `/analyze` is an issue. Teams submit questions, brainstorming notes, conversational messages, and vague thoughts through the same interface. Running the full extraction and deduplication pipeline on "How does authentication work?" wastes two LLM calls and two API searches. Classification costs one small LLM call and exits immediately on non-issues — keeping the 80% common case cheap.

Classification is also intentionally a separate LLM call from extraction. These two tasks need different tuning: the classifier must have high precision on rejecting non-issues, while the extractor must produce reliable structured JSON. A single combined prompt trying to do both would compromise both. Separating them lets each be optimised independently.

**What counts as an issue:**

| Input | Decision | Reason |
|---|---|---|
| `"Login button crashes on Safari 17"` | `is_issue: true` | Reproducible bug |
| `"Payment timeout after 3 seconds"` | `is_issue: true` | Incident / bug |
| `"How does authentication work?"` | `is_issue: false` | Informational question |
| `"We should probably look into caching"` | `is_issue: false` | Vague, not actionable |
| `"Hello"` | `is_issue: false` | Conversational |

**Response for a non-issue:**
```json
{ "is_issue": false, "message": "Not an issue", "generated": null, "duplicates": [] }
```

---

### Step 2 — Extract + Generate

One LLM call does two things simultaneously:

1. **Extracts** the five structured fields the ticketing API needs
2. **Generates** internal metadata used only for deduplication search

**Why one call, not two?**

The LLM builds a complete semantic understanding of the requirement exactly once. If extraction and generation were separate calls, the first call would parse the requirement into fields, and the second call would write a description — but the description must be coherent with the extracted priority, component, and steps to reproduce. Two independent calls risk inconsistency: the description might not match the priority rationale, the keywords might not match the title. One call, one coherent output.

There is also the practical benefit that the `_keywords` and `_component` fields needed for deduplication search are extracted at zero additional cost — they are side-products of the same understanding the LLM already builds to produce the title and description.

**Why `_keywords` are extracted by the LLM, not computed with TF-IDF**

TF-IDF ranks terms by statistical frequency. For a requirement like "KYC verification fails for blurry documents", TF-IDF would likely surface "fails" and "documents" as high-weight terms — both too generic to be useful search queries. The LLM extracts "KYC", "verification", "document quality" — domain-aware terms that actually match how the issue would be titled in the ticketing system. Domain understanding is the advantage LLMs have over statistical methods for this task, and extracting keywords in the same pass as everything else costs nothing extra.

**Example input:**
```
"Login button crashes on Safari 17 when 2FA is enabled"
```

**What the LLM produces (internal representation):**
```json
{
  "title": "Login button crashes on Safari 17 with 2FA enabled",
  "description": "**Summary**: Auth button freezes on click on Safari 17\n**Steps to Reproduce**: 1. Open Safari 17  2. Navigate to login  3. Enable 2FA  4. Click login\n**Expected Behaviour**: Form submits, user is authenticated\n**Actual Behaviour**: Page freezes, no network request sent\n**Impact**: All Safari 17 users with 2FA blocked from login\n**Affected Area**: auth",
  "priority": "HIGH",
  "status": "YET TO START",
  "due_date": "2026-03-30T00:00:00.000Z",
  "_keywords": ["login", "safari", "crash", "2fa"],
  "_component": "auth",
  "_extraction_notes": "Core auth broken with no workaround for Safari 17 users with 2FA"
}
```

The `_` prefixed fields are **never sent externally** — they are stripped by `IssueDraft.to_fields()` before any API call or outbound response.

**Why `status` is always `YET TO START`**

A freshly submitted requirement has never been touched. Assigning any other status at creation time would be incorrect — the issue has not been started, it is not in progress, and it is certainly not done. This is not a field the LLM decides; it is a system invariant enforced in the schema.

**Priority assignment rules enforced in the prompt:**

| Priority | When to apply |
|---|---|
| `URGENT` | Data loss, security/privacy breach, compliance violation, full system or service outage, payment/transaction failure, auth completely broken, production outage, data corruption, SLA breach, critical infrastructure failure |
| `HIGH` | Core feature broken with no workaround, blocking a large portion of users, unusable due to performance, live API/integration failure, onboarding flow broken, admin tools non-functional, missing validation allowing bad data, accessibility blocker |
| `MEDIUM` | Degraded experience with workaround, intermittent failures on a subset of users, slow but functional, edge case not handled, confusing UX, broken notifications, search/filter/export/sort bugs, non-critical integration failure |
| `LOW` | Cosmetic issue, copy or label change, spacing inconsistency, nice-to-have, low-traffic edge case, non-blocking warning, animation glitch, redundant UI, documentation gap, minor logging issue |

---

### Step 3 — Find Duplicates

Searches both systems in parallel (`asyncio.gather`), scores every candidate, and returns all matches above 0.40 confidence sorted by descending confidence. See [Section 6](#6-deduplication-strategy) for full detail.

**Why parallel search?**

The local ticketing search and the Linear search are fully independent — no shared state, no ordering dependency between them. Running them sequentially would make the total latency equal to the sum of both. Running them with `asyncio.gather` makes the latency equal to whichever is slower. At no added complexity, you halve the waiting time for the deduplication step.

---

## 6. Deduplication Strategy

Deduplication runs in three phases: **retrieval → reranking → scoring**.

```
Draft issue description
        │
        ▼
 1. BM25 keyword retrieval
    ├── query: _keywords extracted by the LLM in Step 2
    ├── corpus: all issues returned by local API + Linear (in parallel)
    └── output: top 50 candidates with BM25 score > 0
        │
        ▼
 2. Embedding rerank (single batch call)
    ├── input: [draft description, candidate_1 desc, candidate_2 desc, ...]
    └── output: cosine similarity score per candidate → top 5
        │
        ▼
 3. Confidence score
    ├── 70%  semantic similarity (cosine of embeddings)
    ├── 30%  recency score       (status + timing)
    └── +10% priority match bonus (additive only)
    → filter: drop anything below 0.40
    → sort: descending by confidence
```

### Why Three Phases, Not One?

**The naive approach** would be to embed every issue in the system against every incoming requirement. At 1000 issues that is 1000 embedding API calls, 1000 cosine comparisons, and significant latency on every request. This does not scale.

**The correct approach** is to use a cheap, fast filter first to narrow the candidate pool, then apply the expensive, accurate measure only to what remains. This is the standard pattern in production search and retrieval systems — BM25 for recall, embeddings for precision.

BM25 has near-zero cost and handles the recall problem well: it guarantees that issues sharing zero keyword overlap with the incoming requirement are eliminated before any embedding call runs. Issues with no keyword overlap are extremely unlikely to be semantic duplicates in a ticketing context, where the vocabulary of bug reports is domain-specific and consistent.

Embeddings then handle the precision problem: among the 50 keyword-relevant candidates, they identify which ones are semantically equivalent even if they use different words — "auth button freezes" and "login control unresponsive" score high on cosine similarity despite sharing no terms.

### Retrieval — BM25

Before running embeddings, BM25 narrows the candidate pool using the `_keywords` extracted in Step 2 as the query. Issues with zero keyword overlap are discarded early. The API's `query_title` parameter does server-side keyword matching — BM25 is applied locally on top of that result set to rank within those 50 candidates.

**Why 50 candidates specifically?**

The ticketing API has a maximum page size of 100. Running embeddings on all 100 is wasteful — the bottom half of a BM25-ranked list is almost certainly noise with minimal keyword relevance. Running on only the top 5 is too aggressive — you risk missing semantically similar issues that happened to use different vocabulary and ranked lower on BM25. 50 is the practical sweet spot: broad enough to catch vocabulary variations, narrow enough to keep embedding costs low.

### Reranking — Embeddings

After BM25 produces 50 candidates, all 50 descriptions are embedded in **a single batch API call** alongside the draft description. Cosine similarity is computed between the draft embedding and each candidate embedding. The top 5 by cosine similarity advance to scoring.

**Why batch embedding matters**

Making 50 individual embedding calls would incur 50 network round trips, 50 API call overheads, and significantly higher latency. Embedding providers accept arrays of inputs in one request. All 50 candidates are sent together, the API returns all 50 vectors in one response, and the local cosine computation runs in microseconds. The entire embedding phase is a single network call regardless of how many candidates BM25 returned.

### Scoring — Confidence Formula

```
confidence = min(
    0.70 × cosine_similarity(draft_emb, candidate_emb)
  + 0.30 × recency_score(candidate)
  + 0.10 × (1.0 if priority_match else 0.0),
  1.0
)
```

| Signal | Weight | Purpose |
|---|---|---|
| Semantic similarity | 70% | Primary identity signal — are these the same problem? |
| Recency | 30% | Active/open issues ranked higher than stale resolved ones |
| Priority match | +10% bonus | Additive only — never penalises a strong semantic match |

**Why semantic similarity carries 70% of the weight**

Duplicate detection is fundamentally a question of identity: is this the same underlying problem? Semantic similarity — measured via embedding cosine distance — is the only signal that directly answers that question. It captures meaning regardless of vocabulary, which is essential because the same bug can be reported as "login button freezes", "auth screen unresponsive", and "click handler not firing" across three different reporters. No keyword-based method catches all three as duplicates.

The other signals (recency, priority) tell you how *relevant* a duplicate is, not whether it *is* a duplicate. They are secondary modifiers, not identity signals.

**Why recency carries 30%**

Recency answers a different question: given that this is a duplicate, how actionable is the match? An `IN PROGRESS` issue means someone is working on it right now — filing again wastes their time. A `DONE` issue from 200 days ago is far less urgent to surface. Recency at 30% ensures that an active open duplicate is always ranked above a stale resolved one when their semantic similarity is similar.

**Why priority is an additive bonus only, not a filter**

This was a deliberate choice after careful consideration. Priority describes *severity* — how urgently the filer thinks the issue should be fixed. It does not describe *identity* — whether two reports describe the same problem. The same bug can be filed as MEDIUM by one person and HIGH by another depending on their context and role. If priority were used as a search filter or a penalising weight, genuine duplicates filed at different priorities would be missed or ranked too low.

The additive bonus approach means: if two candidates are otherwise equal in semantic similarity and recency, the one with matching priority ranks slightly higher. But a cross-priority match with 0.91 semantic similarity is never suppressed in favour of a same-priority match with 0.60 semantic similarity. The `priority_mismatch` flag in the response surfaces the discrepancy for human review without the system silently hiding the match.

### Recency Signal — Full Logic

**Why recency only applies decay to DONE issues**

`YET TO START` and `IN PROGRESS` issues are open regardless of how long they have been sitting there. A two-year-old unresolved bug is still an unresolved bug — it is a fully valid duplicate for any new report describing the same problem. Applying age-based decay to open issues would wrongly penalise long-standing known problems that have simply not been fixed yet.

For `DONE` issues, timing changes the meaning of the match. A DONE issue closed 5 days ago that matches the incoming requirement probably means the fix regressed — a very important signal. A DONE issue closed 200 days ago that matches is more likely a fresh new occurrence of a superficially similar problem — a much weaker duplicate signal.

| Status | Score | Reasoning |
|---|---|---|
| `IN PROGRESS` | `1.0` | Actively being worked on — strongest possible signal. Filing again duplicates live work. |
| `YET TO START` | `0.9` | Open and unassigned. Slightly less urgent than in-progress but still fully relevant. |
| `DONE` (due_date in future or < 0 days ago) | `1.0` | Resolved before deadline — just completed, likely a regression if it reappears. |
| `DONE` (1–90 days ago) | `max(0.1, 1.0 − days/90)` | Linear decay. Recent resolution = possible regression. Old resolution = weaker signal. Floor at 0.1 so even old matches remain visible. |
| `DONE` (≥ 90 days ago) | `0.1` | Stale. Probably a fresh occurrence, not a true duplicate of that specific fix. Still kept in results at minimal weight. |

**Why the floor is 0.1, not 0.0**

A hard zero at 90 days would completely suppress DONE issues older than that threshold from the results. But a DONE issue from 95 days ago that is semantically identical to the incoming requirement is still worth surfacing — the team should know this problem has been seen and resolved before, even if the match is weak. Setting the floor at 0.1 keeps old DONE issues present in the output at low confidence, rather than making them invisible.

**Why `IN PROGRESS` scores higher than `YET TO START`**

Both are open issues and both are valid duplicates. But `IN PROGRESS` has the additional urgency that someone is actively spending time on it right now. The 0.1 difference in recency score (1.0 vs 0.9) means that when two candidates are otherwise identical, the one currently being worked on will always rank above the one sitting in the backlog. This ordering reflects what is actually more useful for the person filing the new report to know.

**The honest limitation of `due_date` as a timing proxy**

The ticketing API provides `due_date` — not `created_at` or `resolved_at`. This means the recency calculation is an approximation. A `DONE` issue whose due date was set far in the future but was closed early will appear recent. A `DONE` issue whose due date was never updated will appear stale even if it was resolved recently. This limitation is unavoidable given the API's available fields. The `note` field in the response uses language like "resolved ~N days ago (estimated)" rather than presenting the figure as a precise fact.

### Priority Mismatch Flag

When a duplicate is found but its priority differs from the draft, `priority_mismatch: true` is set and a note is added to the result. This prompts the reporter to consider whether the existing issue's severity needs updating — rather than silently suppressing the mismatch or hiding the match entirely.

**Example match with mismatch:**
```json
{
  "system": "local",
  "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "title": "Login button unresponsive on Safari 17",
  "status": "YET TO START",
  "priority": "MEDIUM",
  "confidence": 0.887,
  "reason": "near-identical description. open in backlog. Priority differs — consider reviewing severity of existing issue",
  "note": "Open and unassigned — same problem already in the backlog",
  "priority_mismatch": true
}
```

---

## 7. MCP Server

### What It Does

`mcp_server/server.py` wraps the local ticketing REST API behind the [Model Context Protocol](https://modelcontextprotocol.io). Any MCP-compatible client — Claude Desktop, a FastAPI service, another agent — can query the ticketing system using standardised tool calls instead of raw HTTP.

**Why MCP rather than direct HTTP calls throughout?**

The MCP server solves a specific problem: LLMs cannot call HTTP APIs directly. They can call *named tools* with defined schemas. The MCP server is a translation layer — it receives a structured tool call by name (e.g. `search_issues`), translates it into the appropriate HTTP request against the ticketing REST API, and returns the result as a structured tool response.

This translation layer has two concrete benefits. First, any MCP-compatible client can now interact with the ticketing system — not just this service, but Claude Desktop, other agents, and future tools — without each one needing to know the ticketing API's HTTP details. Second, the tool descriptions in `list_tools()` are what LLM clients read to decide which tool to call and with what arguments. A well-written description is the tool's contract with the LLM.

**Why the FastAPI service calls the ticketing API directly for issue creation**

Issue creation in Step 4 is a deterministic action: the payload is fully known, the destination is fixed, and no LLM decision is involved. Going through the MCP subprocess round-trip for a deterministic call adds latency with no benefit. The `mcp_server/ticketing_client.py` module provides direct async HTTP access for internal use, while the MCP server remains the external interface for agent clients.

**How the MCP server runs**

The MCP server communicates over stdio — standard input and output. The FastAPI process spawns it as a subprocess and exchanges JSON messages through pipes. There is no network port, no authentication, no separate process to start. For local development this is the simplest possible transport. For production deployments with multiple FastAPI workers, switching to SSE (HTTP/Server-Sent Events) transport allows the MCP server to run as an independent process shared across workers.

### Tools Exposed

#### `list_issues`
List issues from the ticketing system with optional filters.

| Parameter | Type | Description |
|---|---|---|
| `page_number` | integer | Page to fetch (default: 1) |
| `page_size` | integer | Results per page, max 100 (default: 20) |
| `query_title` | string | Case-insensitive title search |
| `query_priority` | string | Comma-separated: `LOW,MEDIUM,HIGH,URGENT` |
| `query_status` | string | Comma-separated: `YET TO START,IN PROGRESS,DONE` |

```json
// Example call
{ "query_status": "IN PROGRESS", "page_size": 10 }
```

#### `search_issues`
Search issues by title keywords. `query_title` is required.

| Parameter | Type | Description |
|---|---|---|
| `query_title` | string | **Required.** Keyword search on title |
| `query_priority` | string | Filter by priority |
| `query_status` | string | Filter by status |
| `page_size` | integer | Results per page (default: 20) |

```json
// Example call
{ "query_title": "safari login", "query_status": "YET TO START,IN PROGRESS" }
```

#### `get_issue`
Retrieve a single issue by UUID, including the full description text.

| Parameter | Type | Description |
|---|---|---|
| `id` | string | **Required.** Issue UUID |

```json
// Example call
{ "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6" }

// Response fields: id, title, description, priority, status, due_date
```

### Running the Server

```bash
source venv/bin/activate
python -m mcp_server.server
```

**Claude Desktop config** (`claude_desktop_config.json`):
```json
{
  "mcpServers": {
    "local-ticketing": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/solfoundary_assignment",
      "env": {
        "TICKETING_BASE_URL": "https://klaire-ticket-service.web.app/api/v1"
      }
    }
  }
}
```

---

## 8. Linear MCP via Composio

`api/linear_client.py` connects to Linear using a Composio-hosted MCP server over SSE — no custom Linear API integration needed.

**Why Composio rather than a custom Linear integration?**

Linear uses OAuth2 and a GraphQL API. Building a custom MCP server for Linear would require implementing the OAuth2 flow, handling token refresh, learning the GraphQL schema, managing pagination, and maintaining the integration as Linear's API evolves. Composio provides a pre-built MCP server that handles all of this — exposing the same MCP protocol interface as the local server. The integration cost drops to: install Composio, run `composio add linear`, follow the OAuth browser flow. The service gets cross-system duplicate detection against Linear at the cost of one environment variable.

**Why cross-system duplicate search matters**

Teams often use multiple ticketing systems simultaneously — engineering tracking bugs in Linear while a local system handles customer-reported issues. Without cross-system search, a bug that was already filed in Linear would generate a duplicate local ticket on every new report. The parallel search across both systems catches these cross-system duplicates and surfaces them in the same response with the same confidence scoring.

`search_linear(query)`:
1. Opens an SSE connection to `mcp.composio.dev/linear?api_key=...`
2. Calls the `linear_search_issues` tool with the keyword query
3. Normalises Linear's `0–4` integer priority to local `LOW/MEDIUM/HIGH/URGENT`
4. Returns results in the same dict shape as the local ticketing API

Linear candidates go through the same BM25 → embedding → confidence scoring pipeline as local candidates. The scoring is system-agnostic — confidence means the same thing whether the match came from the local system or Linear.

---

## 9. API Reference

### Request + Response Schema

**Request**
```
POST /analyze
Content-Type: application/json

{ "requirement": "string" }
```

**Response — not an issue**
```json
{
  "is_issue": false,
  "message": "Not an issue",
  "generated": null,
  "duplicates": []
}
```

**Response — issue with duplicates found**
```json
{
  "is_issue": true,
  "generated": {
    "title": "string  (max 80 chars)",
    "description": "string  (structured markdown)",
    "priority": "LOW | MEDIUM | HIGH | URGENT",
    "status": "YET TO START",
    "due_date": "ISO8601 datetime"
  },
  "duplicates": [
    {
      "system": "local | linear",
      "id": "string",
      "title": "string",
      "status": "string",
      "priority": "string",
      "confidence": 0.887,
      "reason": "string",
      "note": "string",
      "priority_mismatch": false
    }
  ]
}
```

**Error — empty input**
```
400 Bad Request  →  { "detail": "requirement must not be empty" }
```

### End-to-End Example

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"requirement": "Login button crashes on Safari 17 when 2FA is enabled"}'
```

```json
{
  "is_issue": true,
  "generated": {
    "title": "Login button crashes on Safari 17 with 2FA enabled",
    "description": "**Summary**: Auth button freezes on click on Safari 17\n**Steps to Reproduce**: 1. Open Safari 17  2. Navigate to login page  3. Enable 2FA  4. Click login\n**Expected Behaviour**: Form submits and user is authenticated\n**Actual Behaviour**: Page freezes, no network request sent\n**Impact**: All Safari 17 users with 2FA blocked from login\n**Affected Area**: auth",
    "priority": "HIGH",
    "status": "YET TO START",
    "due_date": "2026-03-30T00:00:00.000Z"
  },
  "duplicates": [
    {
      "system": "local",
      "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "title": "Login button unresponsive on Safari 17",
      "status": "YET TO START",
      "priority": "HIGH",
      "confidence": 0.912,
      "reason": "near-identical description. open in backlog",
      "note": "Open and unassigned — same problem already in the backlog",
      "priority_mismatch": false
    }
  ]
}
```

---

## 10. Data Flow — Field Mapping

Every field extracted in Step 2 has an explicit destination. Nothing is re-derived downstream.

```
Raw requirement string
        │
        │  extract_and_generate()
        ▼
IssueDraft (internal object)
├── title                ──────────────────────────┐
├── description          ──────────────────────────┤  to_fields()
├── priority             ──────────────────────────┤  → /analyze response
├── status               ──────────────────────────┤  → POST /issues body
├── due_date             ──────────────────────────┘
│
├── _keywords            → BM25 query for duplicate retrieval   (never leaves service)
├── _component           → search scope context                 (never leaves service)
└── _extraction_notes    → debug / audit trail                  (never leaves service)
```

---

## 11. Environment Setup

```bash
# 1. Create virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and fill in your API keys
```

**Environment variables:**

| Variable | Description | Default |
|---|---|---|
| `GOOGLE_API_KEY` | Google Gemini API key | — |
| `ANTHROPIC_API_KEY` | Anthropic API key | — |
| `OPENAI_API_KEY` | OpenAI API key | — |
| `COMPOSIO_API_KEY` | Composio key for Linear MCP | — |
| `TICKETING_BASE_URL` | Local ticketing API base URL | `https://klaire-ticket-service.web.app/api/v1` |
| `LLM_PROVIDER` | `google` / `anthropic` / `openai` | `google` |
| `EMBEDDING_PROVIDER` | `google` / `openai` | `google` |
| `GOOGLE_LLM_MODEL` | Override Gemini model | `gemini-3-flash-preview` |
| `GOOGLE_EMBEDDING_MODEL` | Override embedding model | `gemini-embedding-001` |
| `DEDUP_CONFIDENCE_THRESHOLD` | Min confidence to flag a duplicate | `0.75` |

---

## 12. Running the Service

```bash
source venv/bin/activate
uvicorn api.main:app --reload

# API available at  http://localhost:8000
# Swagger UI at     http://localhost:8000/docs
```

---

## 13. Test Suite Overview

**62 tests** across 7 files. All tests run with:

```bash
venv/bin/python -m pytest tests/ -v
```

> **Rate limit note:** `test_classify.py` and `test_extract.py` make real LLM calls. The free tier for `gemini-3-flash-preview` allows 20 requests/day. Run these in isolation if the daily quota is exhausted.

---

### `test_scoring.py` — 21 tests | Pure unit, no API calls

Tests all scoring functions in isolation. Fast and fully deterministic.

| Class | What is tested |
|---|---|
| `TestRecencyScore` | `IN PROGRESS` always 1.0; `YET TO START` always 0.9; `DONE` decays linearly over 90 days to a floor of 0.1; malformed dates return neutral 0.5; active beats stale |
| `TestDuplicateNote` | Human-readable notes generated correctly per status |
| `TestComputeConfidence` | Identical embeddings + active → score ≥ 0.90; orthogonal embeddings → score < 0.50; priority match adds bonus; priority mismatch flag set correctly; score capped at 1.0 |
| `TestCosineSimilarity` | Identical vectors = 1.0; orthogonal vectors = 0.0; opposite vectors = −1.0 |

---

### `test_dedup.py` — 8 tests | Mocked external calls

Tests deduplication logic with `search_issues`, `search_linear`, and `batch_embed` mocked — no network or API keys needed.

| Class | What is tested |
|---|---|
| `TestBM25Rank` | Higher-overlap candidate ranked first; unrelated issues filtered out; result capped at 50 |
| `TestFindDuplicates` | Results sorted by confidence descending; `priority_mismatch: true` when draft is HIGH and candidate is LOW; orthogonal embeddings filtered below 0.40 threshold; result objects contain all required fields |

---

### `test_duplicate_validation.py` — 10 tests | Real embeddings + live admin API

Validates the embedding pipeline against ground-truth duplicate pairs from the admin API endpoint `GET /admin/api/v1/issues/duplicate-mapping`.

| Class | What is tested |
|---|---|
| `TestAdminMappingsFetch` | Admin API returns non-empty mappings; all keys and values are strings |
| `TestDuplicatePairSimilarity` | 5 known duplicate pairs each score cosine similarity ≥ 0.6 using real embeddings; sanity check that two distinct canonical issues score < 1.0 |

---

### `test_classify.py` — 2 tests | Real LLM calls

- A clear bug report → `is_issue: true`
- An informational question → `is_issue: false`

---

### `test_extract.py` — 3 tests | Real LLM calls

- All five required public fields present with correct types; title ≤ 80 chars
- `to_fields()` strips all `_` prefixed internal fields
- A critical payment failure input → priority is `HIGH` or `URGENT`, never `LOW`/`MEDIUM`

---

### `test_mcp_server.py` — 9 tests | Live ticketing API

Calls the MCP tool handlers directly without MCP protocol overhead.

| Class | What is tested |
|---|---|
| `TestListIssuesTool` | Response contains `data` array; `page_size` param respected; `query_status` filter returns only matching issues |
| `TestSearchIssuesTool` | Keyword search returns results with `id`, `title`, `status`, `priority` |
| `TestGetIssueTool` | Fetches a live ID then retrieves it — verifies round-trip correctness; unknown tool name raises an exception |

---

### `test_analyze_endpoint.py` — 1 test | FastAPI

- Whitespace-only input returns `400 Bad Request` — no LLM call is made

---

## 14. Design Decisions

This section documents not just what was decided but why, including the alternatives that were considered and rejected.

---

### No orchestrator layer

**Decision:** The pipeline — classify, extract+generate, find duplicates — runs directly inside the `/analyze` endpoint handler. There is no separate `orchestrator.py` or `pipeline.py` class.

**Why:** An orchestrator is valuable when the *sequence itself is dynamic* — when a system needs to decide at runtime which steps to run, in what order, and with what tools, based on intermediate results. This is the agent pattern. In this service, none of that applies. The sequence is fixed: classify always runs first, extract+generate always runs second if classify passes, find duplicates always runs third. An orchestrator class that calls three functions in a fixed order is indirection with no logic — it adds a file, a class, and an import for zero architectural benefit. The endpoint function is the pipeline.

---

### Single LLM call for extract + generate

**Decision:** Extraction of structured fields and generation of the issue description happen in one LLM prompt, not two sequential calls.

**Why:** The LLM builds a complete semantic understanding of the requirement once. The generated description must be coherent with the extracted priority, title, and component — a description that says "low urgency cosmetic fix" would be inconsistent with a HIGH priority extraction. Two independent calls cannot guarantee this coherence. One call produces one consistent output. The `_keywords` and `_component` fields needed for deduplication are also extracted at this step at zero additional cost — they are side-products of the same understanding, not a separate operation.

---

### BM25 before embeddings, not embeddings alone

**Decision:** BM25 keyword ranking reduces the candidate pool to 50 before any embedding call runs.

**Why:** Embedding every issue in the system against every incoming requirement would be accurate but not scalable. At 1000 issues, that is 1000 embedding calls and significant latency on every request — and embedding calls cost money. BM25 is a statistical ranking algorithm that runs locally in milliseconds with no API calls. It handles recall: issues with zero keyword overlap with the incoming requirement cannot plausibly be semantic duplicates in a domain-specific ticketing context. Embeddings then handle precision: among the 50 keyword-relevant candidates, cosine similarity identifies which ones are semantically equivalent even with different vocabulary. The two methods are complementary, not competing.

The 50-candidate limit is the practical sweet spot between recall breadth (not cutting too early) and embedding cost (not running on noise).

---

### Single batch embedding call

**Decision:** All candidate descriptions and the draft description are embedded in one API request, not N individual calls.

**Why:** Making 50 individual embedding calls incurs 50 network round trips and 50 API call overheads. Embedding providers accept arrays of inputs in one request and return all vectors in one response. Batching reduces the entire embedding phase to a single network call regardless of candidate count. This is both faster and cheaper.

---

### Recency as a multiplier, not an additive weight

**Decision:** Confidence = `semantic_similarity × (0.70 ... + 0.30 × recency ...)` — recency modulates the overall score rather than being averaged in as an independent dimension.

**Why:** Semantic similarity answers "is this the same issue?" Recency answers "how relevant is this duplicate right now?" These are different questions with different logical relationships to the final confidence score. A semantically perfect match (`sim = 1.0`) with a very stale resolution (`recency = 0.1`) should still be surfaced — the issue is clearly the same problem. An additive formula treating recency as an equal independent dimension would suppress it. The current formula ensures that semantic similarity dominates while recency modulates relevance — which is the correct relationship between these two signals.

---

### Priority as additive bonus only, never a filter or penalty

**Decision:** Priority adds +10% to confidence when it matches the draft. It never reduces confidence or filters candidates when it does not match.

**Why:** Priority describes severity — how urgent the filer thinks the fix is. It does not describe identity — whether two reports describe the same problem. The same bug can be filed as MEDIUM by a junior developer and URGENT by a customer-facing team member. Using priority as a filter would miss genuine duplicates filed at different severity levels. Using it as a penalty would push real duplicates below the confidence threshold. Neither outcome is acceptable in a duplicate detection system, where false negatives are more costly than false positives. The mismatch is surfaced via `priority_mismatch: true` and a human-readable note, enabling the reviewer to update the existing issue's priority if warranted.

---

### Recency decay with a 0.1 floor, not a hard 0.0 cutoff

**Decision:** DONE issues more than 90 days old score 0.1, not 0.0.

**Why:** A hard zero at 90 days would make DONE issues older than that threshold completely invisible in the results. But a DONE issue from 95 days ago that is semantically identical to the incoming requirement is still worth surfacing — the team should know this problem has been seen and resolved before, even if the match is weak. The 0.1 floor keeps old DONE issues present at minimal weight rather than making them invisible. The cliff effect of going from 0.011 (day 89) to 0.0 (day 90) based on an arbitrary 90-day boundary is also avoided.

---

### Recency only applies decay to DONE issues

**Decision:** `YET TO START` issues score 0.9 and `IN PROGRESS` issues score 1.0, regardless of how old they are.

**Why:** Open issues are open regardless of age. A two-year-old unresolved bug is still an unresolved bug — it is a fully valid duplicate for any new report of the same problem. Age-based decay on open issues would wrongly penalise long-standing known problems. The only case where timing changes the meaning of a match is DONE issues: a recently resolved issue reappearing may be a regression; an old resolved issue reappearing may be a fresh occurrence. The recency formula only makes this distinction for DONE — the other two statuses need no date logic at all.

---

### `IN PROGRESS` scores higher than `YET TO START`

**Decision:** `IN PROGRESS` recency = 1.0, `YET TO START` recency = 0.9.

**Why:** Both are valid open duplicates. But `IN PROGRESS` carries the additional urgency that someone is spending time on this right now. Filing a duplicate of an in-progress issue wastes active engineering effort in the most direct possible way. The 0.1 difference in recency score ensures that when two candidates are otherwise equivalent, the one currently being worked on always ranks above the unstarted one. This ordering reflects what is actually most useful for the person filing the new report to know first.

---

### Multi-provider LLM abstraction

**Decision:** `LLM_PROVIDER` and `EMBEDDING_PROVIDER` environment variables switch between Google Gemini, Anthropic, and OpenAI with no code changes.

**Why:** LLM provider availability, pricing, and capability evolve rapidly. Locking the service to a single provider creates fragility — a rate limit, outage, or pricing change on the provider's side requires code changes to address. The abstraction layer in `api/llm.py` keeps provider-specific code isolated, allowing the service to switch providers in seconds by changing one environment variable. It also makes benchmarking providers straightforward: run the same test suite against each provider and compare outputs without touching the pipeline logic.

---

### Composio for Linear rather than a custom Linear MCP server

**Decision:** Linear integration uses Composio's hosted MCP server over SSE rather than a custom-built Linear MCP server.

**Why:** Building a custom MCP server for Linear requires implementing OAuth2, handling token refresh, understanding Linear's GraphQL schema, managing pagination, and maintaining the integration as Linear evolves. Composio provides all of this pre-built behind a standard MCP interface. The integration cost is one environment variable and a one-time `composio add linear` OAuth flow. For the scope of this service — searching Linear for duplicate issues — a custom implementation would add significant complexity with no benefit over the pre-built connector.
