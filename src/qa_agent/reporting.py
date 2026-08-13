"""Генерация release quality report в форматах JSON и Markdown (M7).

Отчёт агента (ReleaseReport) сериализуется в JSON (машиночитаемый) и в
человекочитаемый Markdown. Имя файла строится из slug фичи; по умолчанию
каталог — ``reports_dir`` из настроек.
"""

import re
from pathlib import Path

from qa_agent.config import get_settings
from qa_agent.models.report import (
    ReleaseDecision,
    ReleaseReport,
    SubagentReport,
    subagent_report_filename,
)
from qa_agent.tracing.spans import span

_DECISION_EMOJI: dict[ReleaseDecision, str] = {
    ReleaseDecision.GO: "GO",
    ReleaseDecision.GO_WITH_RISKS: "GO WITH RISKS",
    ReleaseDecision.NO_GO: "NO-GO",
    ReleaseDecision.ERROR: "ERROR",
}


def _slug(feature: str) -> str:
    """Преобразует имя фичи в безопасное для файла (slug)."""
    slug = re.sub(r"[^\w\-]+", "_", feature.strip().lower()).strip("_")
    return slug or "feature"


def render_markdown(report: ReleaseReport) -> str:
    """Возвращает человекочитаемое Markdown-представление отчёта."""
    decision = _DECISION_EMOJI.get(report.decision, str(report.decision))
    lines: list[str] = []
    lines.append(f"# QA Release Review: {report.feature}")
    lines.append("")
    lines.append(f"**Решение:** `{decision}`")
    if report.needs_human_approval:
        lines.append("")
        lines.append("> Требуется подтверждение человека (human approval).")
    lines.append("")
    lines.append("## Покрытие требований")
    lines.append("")
    lines.append(f"- Всего требований: {report.coverage.total_requirements}")
    lines.append(f"- Покрыто: {report.coverage.covered_requirements}")
    lines.append(f"- Weighted coverage: {report.coverage.weighted_coverage_pct:.1f}%")
    lines.append(f"- Critical coverage: {report.coverage.critical_coverage_pct:.1f}%")
    if report.coverage.uncovered_or_risky:
        lines.append("- Непокрытые/рискованные: " + ", ".join(
            report.coverage.uncovered_or_risky
        ))
    lines.append("")
    lines.append("## Качество тест-дизайна")
    lines.append("")
    lines.append(f"- TestDesignScore: {report.test_design.score:.1f}/100")
    lines.append(f"- Пропущено negative-кейсов: {report.test_design.missing_negative}")
    lines.append(f"- Пропущено boundary-кейсов: {report.test_design.missing_boundary}")
    if report.test_design.weak_cases:
        lines.append("- Слабые ТК: " + ", ".join(report.test_design.weak_cases))
    lines.append("")
    lines.append("## Соответствие стандартам QA")
    lines.append("")
    lines.append(f"- Compliance: {report.standards.compliance_pct:.1f}%")
    lines.append(f"- Блокирующих нарушений: {report.standards.blocking_violations}")
    if report.standards.violations:
        lines.append("- Нарушения: " + ", ".join(report.standards.violations))
    lines.append("")
    if report.risks:
        lines.append("## Остаточные риски")
        lines.append("")
        for risk in report.risks:
            lines.append(f"- {risk}")
        lines.append("")
    if report.blockers:
        lines.append("## Блокеры")
        lines.append("")
        for blocker in report.blockers:
            lines.append(f"- {blocker}")
        lines.append("")
    lines.append("## Обоснование")
    lines.append("")
    lines.append(report.rationale or "—")
    lines.append("")
    return "\n".join(lines)


def write_report(
    report: ReleaseReport,
    output_dir: str | Path | None = None,
    session_id: str | None = None,
) -> tuple[Path, Path]:
    """Пишет отчёт в JSON и Markdown; возвращает (json_path, md_path).

    Args:
        report: итоговый отчёт агента.
        output_dir: каталог вывода; по умолчанию ``settings.reports_dir``.
        session_id: опциональный id сессии Phoenix; включается в имя файла
            для привязки отчёта к соответствующему прогону в наблюдаемости.
    """
    settings = get_settings()
    base = Path(output_dir) if output_dir else settings.reports_dir
    base.mkdir(parents=True, exist_ok=True)
    slug = _slug(report.feature)
    session_part = f".{_slug(session_id)}" if session_id else ""
    json_path = base / f"{slug}{session_part}.report.json"
    md_path = base / f"{slug}{session_part}.report.md"
    with span(
        "reporting.write_report",
        {
            "report.feature": report.feature,
            "report.decision": report.decision.value,
        },
    ) as sp:
        json_path.write_text(
            report.model_dump_json(indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        md_path.write_text(render_markdown(report), encoding="utf-8")
        sp.set_attribute("report.json_bytes", json_path.stat().st_size)
        sp.set_attribute("report.md_bytes", md_path.stat().st_size)
    return json_path, md_path


def _render_subagent_md(subagent_report: SubagentReport) -> str:
    """Markdown-представление детального отчёта субагента."""
    return f"# {subagent_report.title}\n\n{subagent_report.content.rstrip()}\n"


def write_review_bundle(
    report: ReleaseReport,
    subagent_reports: list[SubagentReport],
    output_dir: str | Path | None = None,
    session_id: str | None = None,
) -> tuple[Path, Path, list[Path]]:
    """Пишет результат review в отдельную папку; возвращает (json, md, subagent_paths).

    Для каждого review создаётся каталог ``<slug-фичи>[-<slug-сессии>]`` внутри
    ``reports_dir``. В него кладутся итоговый отчёт (release_report.json/md) и
    детальные отчёты субагентов с человекочитаемыми именами.

    Args:
        report: итоговый отчёт агента.
        subagent_reports: детальные отчёты субагентов.
        output_dir: базовый каталог; по умолчанию ``settings.reports_dir``.
        session_id: опциональный id сессии Phoenix; включается в имя папки.
    """
    settings = get_settings()
    base = Path(output_dir) if output_dir else settings.reports_dir
    base.mkdir(parents=True, exist_ok=True)
    slug = _slug(report.feature)
    session_part = f"-{_slug(session_id)}" if session_id else ""
    folder = base / f"{slug}{session_part}"
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / "release_report.json"
    md_path = folder / "release_report.md"
    with span(
        "reporting.write_review_bundle",
        {
            "report.feature": report.feature,
            "report.decision": report.decision.value,
        },
    ) as sp:
        json_path.write_text(
            report.model_dump_json(indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        md_path.write_text(render_markdown(report), encoding="utf-8")
        subagent_paths: list[Path] = []
        for sr in subagent_reports:
            sub_path = folder / subagent_report_filename(sr.name)
            sub_path.write_text(_render_subagent_md(sr), encoding="utf-8")
            subagent_paths.append(sub_path)
        sp.set_attribute("report.json_bytes", json_path.stat().st_size)
        sp.set_attribute("report.md_bytes", md_path.stat().st_size)
        sp.set_attribute("report.num_subagent_reports", len(subagent_paths))
    return json_path, md_path, subagent_paths


__all__ = ["render_markdown", "write_report", "write_review_bundle"]
