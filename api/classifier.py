import json
from api.llm import call_llm
from api.schemas import ClassificationResult

CLASSIFY_PROMPT = """
You are an issue classifier. Determine whether the input represents a real,
actionable software issue (bug, task, feature request, or incident).

Return ONLY valid JSON, no prose:
{{
  "is_issue": true | false,
  "reason": "one sentence explanation"
}}

NOT an issue examples:
- "How does authentication work?"          -> informational question
- "We should probably look into caching"   -> vague thought, not actionable
- "Hello"                                  -> conversational
- "What is OAuth?"                         -> question

IS an issue examples:
- "Login button crashes on Safari 17"      -> reproducible bug
- "Add export to CSV for reports page"     -> clear feature request
- "Payment timeout after 3 seconds"        -> incident/bug
- "KYC verification fails for blurry IDs" -> workflow issue

Input: "{requirement}"
"""


async def classify(requirement: str) -> ClassificationResult:
    response = await call_llm(CLASSIFY_PROMPT.format(requirement=requirement))
    # Strip markdown code fences if present
    text = response.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    data = json.loads(text.strip())
    return ClassificationResult(
        is_issue=data["is_issue"],
        reason=data["reason"],
    )
