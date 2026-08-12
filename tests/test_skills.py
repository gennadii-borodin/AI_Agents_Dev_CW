"""Тесты навыков (skills/*.md) агентов (M5).

Проверяем наличие и корректность YAML frontmatter (name, description)
каждого навыка без вызова LLM.
"""

from pathlib import Path
from typing import Any, cast

import pytest
import yaml  # type: ignore[import-untyped]

SKILLS_DIR = Path(__file__).resolve().parents[1] / "src" / "qa_agent" / "skills"

EXPECTED_SKILLS = {
    "coverage_analysis",
    "test_design",
    "standards_compliance",
    "release_decision",
}


def _load_frontmatter(path: Path) -> dict[str, Any]:
    """Читает YAML frontmatter из SKILL.md."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith("---"), f"Нет frontmatter в {path}"
    _, sep, rest = text.partition("---")
    body, _, _ = rest.partition("---")
    return cast("dict[str, Any]", yaml.safe_load(body))


@pytest.mark.parametrize("skill", sorted(EXPECTED_SKILLS))
def test_skill_file_exists(skill: str) -> None:
    """Для каждого навыка есть SKILL.md."""
    assert (SKILLS_DIR / skill / "SKILL.md").is_file()


@pytest.mark.parametrize("skill", sorted(EXPECTED_SKILLS))
def test_skill_frontmatter(skill: str) -> None:
    """Frontmatter навыка содержит name и description, совпадающие с папкой."""
    meta = _load_frontmatter(SKILLS_DIR / skill / "SKILL.md")
    assert isinstance(meta, dict)
    assert meta.get("name") == skill
    assert meta.get("description", "").strip()


@pytest.mark.parametrize("skill", sorted(EXPECTED_SKILLS))
def test_skill_has_body(skill: str) -> None:
    """После frontmatter идёт содержательное описание процедуры."""
    text = (SKILLS_DIR / skill / "SKILL.md").read_text(encoding="utf-8")
    body = text.split("---", 2)[-1].strip()
    assert len(body) > 50
