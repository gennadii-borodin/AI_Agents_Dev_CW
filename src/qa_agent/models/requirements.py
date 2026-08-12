"""Модели требований."""

from enum import StrEnum

from pydantic import BaseModel, Field


class Priority(StrEnum):
    """Приоритет требований и тест-кейсов."""

    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Requirement(BaseModel):
    """Требование фичи из requirements.csv."""

    requirement_id: str = Field(pattern=r"^REQ-\d{3}$")
    title: str
    requirement_text: str
    category: str
    priority: Priority
    qa_requirements_review: str = "Passed"
    rejection_reason: str = ""

    @property
    def is_reviewed_ok(self) -> bool:
        """Прошло ли требование внутреннее QA-ревью."""
        return self.qa_requirements_review.strip().lower() == "passed"
