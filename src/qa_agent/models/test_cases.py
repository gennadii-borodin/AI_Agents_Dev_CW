"""Модели тест-кейсов."""

from enum import StrEnum

from pydantic import BaseModel, Field


class TestType(StrEnum):
    """Справочник типов тестов (qa_standarts.md)."""

    FUNCTIONAL = "Functional"
    NEGATIVE = "Negative"
    BOUNDARY = "Boundary"
    INTEGRATION = "Integration"
    API = "API"
    UI = "UI"
    E2E = "E2E"
    REGRESSION = "Regression"
    SMOKE = "Smoke"
    SECURITY = "Security"
    PERFORMANCE = "Performance"
    COMPATIBILITY = "Compatibility"
    ACCESSIBILITY = "Accessibility"
    RECOVERY = "Recovery"
    MIGRATION = "Migration"
    CONTRACT = "Contract"


class TestCase(BaseModel):
    """Тест-кейс из online_store_test_cases.csv."""

    __test__ = False

    test_case_id: str = Field(pattern=r"^TC-[A-Z0-9-]+$")
    req: str = Field(pattern=r"^REQ-\d{3}$")
    title: str
    description: str = ""
    preconditions: str = ""
    test_data: str = ""
    steps: str = ""
    expected_result: str = ""
    priority: str = "Medium"
    test_type: str = ""
    design_quality: str = "Good"
    qa_review: str = "Passed"
    review_comment: str = ""

    @property
    def steps_list(self) -> list[str]:
        """Шаги, разделённые по '; N.' и 'N.'."""
        if not self.steps:
            return []
        return [
            step.strip().rstrip(".")
            for step in self.steps.replace(";", "\n").split("\n")
            if step.strip()
        ]

    @property
    def is_review_ok(self) -> bool:
        """Прошёл ли тест-кейс внутреннее QA-ревью."""
        return self.qa_review.strip().lower() == "passed"
