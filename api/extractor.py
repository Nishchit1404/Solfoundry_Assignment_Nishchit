import json
from datetime import datetime
from api.llm import call_llm
from api.schemas import IssueDraft

EXTRACT_GENERATE_PROMPT = """
You are an issue analysis engine. Given a raw requirement, extract structured
fields AND generate a well-formed description in one pass.

Return ONLY valid JSON matching this exact schema. No prose outside the JSON.

{{
  "title": "Clear, specific, max 80 characters",
  "description": "Multi-section text:\\n**Summary**: one-line restatement\\n**Steps to Reproduce**: numbered list or N/A\\n**Expected Behaviour**: what should happen\\n**Actual Behaviour**: what is happening\\n**Impact**: who/what is affected\\n**Affected Area**: component or feature name",
  "priority": "Exactly one of: LOW, MEDIUM, HIGH, URGENT",
  "status": "Always exactly: YET TO START",
  "due_date": "ISO8601 datetime, infer from urgency or default to 7 days from today ({today})",
  "_keywords": ["2 to 4 short searchable terms, used only for duplicate search"],
  "_component": "Single affected area e.g. auth, payments, onboarding, mobile",
  "_extraction_notes": "One sentence: why this priority was chosen"
}}

Priority assignment rules:
- URGENT: data loss, security breach, privacy/compliance violation, system or service fully down,
          payment or transaction failure, authentication completely broken, production outage,
          data corruption, breach of SLA, critical infrastructure failure
- HIGH: core feature broken with no workaround, blocking a significant portion of users,
        performance degradation making feature unusable, integration or API failure affecting
        live traffic, onboarding flow broken, admin/ops tools non-functional, missing critical
        validation allowing bad data, accessibility blocker for key user flows
- MEDIUM: degraded experience with a workaround available, intermittent failures affecting a
          subset of users, slow performance but still functional, incomplete feature missing
          edge case handling, confusing UX causing user errors, non-critical third-party
          integration failure, broken notifications or alerts, search or filter not working
          correctly, export/import issues, pagination or sorting bugs
- LOW: cosmetic issue, minor copy or label change, colour or spacing inconsistency, nice-to-have
       improvement, low-traffic edge case, non-blocking warning or deprecation notice,
       hover state or animation glitch, redundant UI element, documentation update needed,
       minor logging or telemetry gap

Due date rules:
- "asap" / "urgent" / "critical"  -> today + 1 day
- "this week" / "by Friday"       -> infer the specific date
- "this sprint"                   -> today + 7 days
- No time mentioned               -> today + 7 days

Requirement: "{requirement}"
"""


async def extract_and_generate(requirement: str) -> IssueDraft:
    today = datetime.utcnow().strftime("%Y-%m-%d")
    prompt = EXTRACT_GENERATE_PROMPT.format(
        requirement=requirement,
        today=today,
    )
    response = await call_llm(prompt)
    # Strip markdown code fences if present
    text = response.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    data = json.loads(text.strip())
    return IssueDraft(**data)

