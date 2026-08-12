"""Pydantic-модели домена QA Review Agent."""

from qa_agent.models.report import (
    CoverageSummary,
    ReleaseDecision,
    ReleaseReport,
    StandardsSummary,
    TestDesignSummary,
)
from qa_agent.models.requirements import Priority, Requirement
from qa_agent.models.results import (
    CoverageGap,
    CoverageResult,
    DuplicateCandidate,
    QualityGateCheck,
    QualityGateResult,
    RuleMatch,
    RuleRetrievalResult,
)
from qa_agent.models.rules import QARule, QARuleViolation, RuleChunk, RuleScope, RuleSeverity
from qa_agent.models.test_cases import TestCase, TestType

__all__ = [
    "CoverageGap",
    "CoverageResult",
    "CoverageSummary",
    "DuplicateCandidate",
    "Priority",
    "QARule",
    "QARuleViolation",
    "QualityGateCheck",
    "QualityGateResult",
    "ReleaseDecision",
    "ReleaseReport",
    "Requirement",
    "RuleChunk",
    "RuleMatch",
    "RuleRetrievalResult",
    "RuleScope",
    "RuleSeverity",
    "StandardsSummary",
    "TestCase",
    "TestDesignSummary",
    "TestType",
]
