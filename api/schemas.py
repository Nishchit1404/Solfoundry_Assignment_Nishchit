from pydantic import BaseModel, PrivateAttr
from typing import Optional, Literal


class AnalyzeRequest(BaseModel):
    requirement: str


class ClassificationResult(BaseModel):
    is_issue: bool
    reason: str


class IssueDraft(BaseModel):
    title: str
    description: str
    priority: Literal["LOW", "MEDIUM", "HIGH", "URGENT"]
    status: Literal["YET TO START"] = "YET TO START"
    due_date: str  # ISO8601

    # Internal fields — used for dedup search only, never sent to any API
    _keywords: list[str] = PrivateAttr(default_factory=list)
    _component: str = PrivateAttr(default="")
    _extraction_notes: str = PrivateAttr(default="")

    def __init__(self, **data):
        keywords = data.pop("_keywords", [])
        component = data.pop("_component", "")
        notes = data.pop("_extraction_notes", "")
        super().__init__(**data)
        self._keywords = keywords
        self._component = component
        self._extraction_notes = notes

    def to_fields(self) -> dict:
        """Returns the public issue fields."""
        return {
            "title": self.title,
            "description": self.description,
            "priority": self.priority,
            "status": self.status,
            "due_date": self.due_date,
        }


class DuplicateMatch(BaseModel):
    system: str              # "local" or "linear"
    id: str
    title: str
    status: str
    priority: str
    confidence: float        # 0.0 to 1.0
    reason: str
    note: str = ""           # human-readable status + timing explanation
    priority_mismatch: bool = False  # True when candidate priority != draft priority


class AnalyzeResponse(BaseModel):
    is_issue: bool
    message: Optional[str] = None      # populated when is_issue=False
    generated: Optional[dict] = None   # structured issue fields
    duplicates: list[DuplicateMatch] = []
