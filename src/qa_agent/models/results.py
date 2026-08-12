"""Результаты инструментов (детерминированный слой) для агентов."""

from pydantic import BaseModel, Field


class RequirementCoverage(BaseModel):
    """Покрытие одного требования тест-кейсами."""

    requirement_id: str
    title: str
    priority: str
    category: str
    weight: int
    test_case_count: int
    test_types: list[str] = Field(default_factory=list)
    covered_directly: bool = False
    has_negative: bool = False
    has_boundary: bool = False


class CoverageGap(BaseModel):
    """Кандидат на пробел покрытия (верифицируется LLM-слоем)."""

    requirement_id: str
    title: str
    priority: str
    category: str
    kind: str  # no_tests | negative_only | indirect_only


class CoverageResult(BaseModel):
    """Сводка покрытия требований (детерминированный слой)."""

    total_requirements: int
    covered_requirements: int
    weighted_coverage_pct: float
    critical_coverage_pct: float
    gaps: list[CoverageGap] = Field(default_factory=list)
    per_requirement: list[RequirementCoverage] = Field(default_factory=list)


class DuplicateCandidate(BaseModel):
    """Пара тест-кейсов — кандидат на дублирование (подтверждается LLM)."""

    case_a: str
    case_b: str
    similarity: float
    reason: str


class QualityGateCheck(BaseModel):
    """Формальная проверка одного тест-кейса (детерминированный слой)."""

    test_case_id: str
    id_valid: bool
    title_within_limit: bool
    required_fields_present: bool
    steps_have_expected_result: bool
    issues: list[str] = Field(default_factory=list)


class QualityGateResult(BaseModel):
    """Сводка quality-gate по набору тест-кейсов."""

    evaluated: int
    passed: int
    failed: int
    checks: list[QualityGateCheck] = Field(default_factory=list)


class RuleMatch(BaseModel):
    """Чанк стандарта, найденный по RAG."""

    chunk_id: int
    section: str
    content: str
    score: float


class RuleRetrievalResult(BaseModel):
    """Результат RAG-поиска правил QA."""

    query: str
    matches: list[RuleMatch] = Field(default_factory=list)


class RequirementMatch(BaseModel):
    """Документ требования, найденный по RAG."""

    doc_id: int
    requirement_id: str
    content: str
    score: float


class RequirementRetrievalResult(BaseModel):
    """Результат RAG-поиска требований."""

    query: str
    matches: list[RequirementMatch] = Field(default_factory=list)
