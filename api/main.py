from fastapi import FastAPI, HTTPException
from api.classifier import classify
from api.extractor import extract_and_generate
from api.dedup import find_duplicates
from api.schemas import AnalyzeRequest, AnalyzeResponse

app = FastAPI(title="Issue Detection Service", version="1.0.0")


@app.post("/analyze")
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    if not request.requirement.strip():
        raise HTTPException(status_code=400, detail="requirement must not be empty")

    # Step 1: Binary classification — fast LLM call, early exit if not an issue
    classification = await classify(request.requirement)
    if not classification.is_issue:
        return AnalyzeResponse(is_issue=False, message="Not an issue")

    # Step 2: Extract structured fields + generate description — single LLM call
    draft = await extract_and_generate(request.requirement)

    # Step 3: Search both systems in parallel for duplicates
    duplicates = await find_duplicates(draft)

    return AnalyzeResponse(
        is_issue=True,
        generated=draft.to_fields(),
        duplicates=duplicates,
    )
