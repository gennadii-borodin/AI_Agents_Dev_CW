"""Интеграционный тест CLI `qa_agent review` (M7).

Проверяем полный путь CLI: команда review -> run_review -> write_report,
без реальных вызовов LLM и БД (run_review замокан на sample-отчёт).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from typer.testing import CliRunner

from qa_agent.cli import app
from qa_agent.models.report import ReleaseDecision, ReleaseReport

runner = CliRunner()

_FIXED_SESSION_ID = "sess-fixed"


@contextmanager
def _stub_session_scope(_feature: str) -> Iterator[str]:
    """Детерминированный session_scope для тестов CLI."""
    yield _FIXED_SESSION_ID


def _stub_session(monkeypatch: pytest.MonkeyPatch) -> None:
    """Подменяет session_scope фиксированным id (без реальной трассировки)."""
    monkeypatch.setattr("qa_agent.tracing.session.session_scope", _stub_session_scope)


def _stub_tracing(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Подменяет setup_tracing заглушкой, чтобы тесты не ходили в Phoenix."""
    calls = {"n": 0}

    def _fake(project_name: str = "", endpoint: str | None = None) -> None:
        calls["n"] += 1

    monkeypatch.setattr("qa_agent.tracing.setup_tracing", _fake)
    return calls


def _stub_preflight_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    """Говорит префлайту, что БД готова (без реальных подключений)."""
    from qa_agent.db.repository import DataState

    monkeypatch.setattr(
        "qa_agent.db.repository.check_data_availability",
        lambda engine: DataState.READY,
    )
    monkeypatch.setattr("qa_agent.db.schema.get_engine", lambda *a: object())


def _sample_report(feature: str) -> ReleaseReport:
    return ReleaseReport(
        feature=feature,
        decision=ReleaseDecision.GO_WITH_RISKS,
        coverage={
            "total_requirements": 10,
            "covered_requirements": 9,
            "weighted_coverage_pct": 90.0,
            "critical_coverage_pct": 100.0,
        },
        test_design={"score": 84.0, "missing_negative": 1, "missing_boundary": 2},
        standards={"compliance_pct": 94.0, "blocking_violations": 0},
        risks=["Риск регрессии"],
        rationale="Покрытие критичных требований полное.",
        needs_human_approval=True,
    )


def test_review_writes_reports(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Команда review формирует JSON и Markdown и печатает решение/метрики."""
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.run_review",
        lambda feature, cost_tracker=None, **kwargs: _sample_report(feature),
    )
    trace_calls = _stub_tracing(monkeypatch)
    _stub_preflight_ready(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(app, ["review", "payment-refund", "--output", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert trace_calls["n"] == 1
    assert "Go with risks" in result.output
    assert "Метрики" in result.output
    json_file = tmp_path / f"payment-refund.{_FIXED_SESSION_ID}.report.json"
    md_file = tmp_path / f"payment-refund.{_FIXED_SESSION_ID}.report.md"
    assert json_file.exists()
    assert md_file.exists()
    assert "GO WITH RISKS" in md_file.read_text(encoding="utf-8")


def test_review_branch1_error_still_writes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """При отсутствии данных (Error) отчёт всё равно пишется."""
    error_report = ReleaseReport(
        feature="x", decision=ReleaseDecision.ERROR, rationale="База пуста."
    )
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.run_review",
        lambda feature, cost_tracker=None, **kwargs: error_report,
    )
    _stub_tracing(monkeypatch)
    _stub_preflight_ready(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(app, ["review", "x", "--output", str(tmp_path), "--no-cost"])
    assert result.exit_code == 0, result.output
    assert "Error" in result.output
    assert (tmp_path / f"x.{_FIXED_SESSION_ID}.report.json").exists()


def test_review_preflight_inits_when_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """При отсутствии схемы и --yes прогон инициализирует БД и продолжается."""
    from qa_agent.db.repository import DataState

    calls = {"init": 0, "seed": 0}

    def _fake_init(*_a: object, **_k: object) -> None:
        calls["init"] += 1

    def _fake_seed(*_a: object, **_k: object) -> None:
        calls["seed"] += 1

    monkeypatch.setattr("qa_agent.db.schema.init_schema", _fake_init)
    monkeypatch.setattr("qa_agent.data.seed.seed_all", _fake_seed)
    monkeypatch.setattr(
        "qa_agent.db.repository.check_data_availability",
        lambda engine: DataState.SCHEMA_MISSING,
    )
    monkeypatch.setattr("qa_agent.db.schema.get_engine", lambda *a: object())
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.run_review",
        lambda feature, cost_tracker=None, **kwargs: _sample_report(feature),
    )
    _stub_tracing(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(
        app, ["review", "payment-refund", "--output", str(tmp_path), "--yes", "--no-cost"]
    )
    assert result.exit_code == 0, result.output
    assert calls["init"] == 1
    assert calls["seed"] == 1
    assert "Go with risks" in result.output


def test_review_preflight_aborts_when_missing_and_no_input(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Без согласия на инфраструктуру прогон отменяется с кодом 2 (без мутаций БД)."""
    from qa_agent.db.repository import DataState

    calls = {"init": 0, "seed": 0}
    monkeypatch.setattr(
        "qa_agent.db.schema.init_schema", lambda *a: calls.__setitem__("init", 1)
    )
    monkeypatch.setattr(
        "qa_agent.data.seed.seed_all", lambda *a: calls.__setitem__("seed", 1)
    )
    monkeypatch.setattr(
        "qa_agent.db.repository.check_data_availability",
        lambda engine: DataState.SCHEMA_MISSING,
    )
    monkeypatch.setattr("qa_agent.db.schema.get_engine", lambda *a: object())
    _stub_tracing(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(
        app, ["review", "x", "--output", str(tmp_path), "--no-input", "--no-cost"]
    )
    assert result.exit_code == 2
    assert calls["init"] == 0
    assert calls["seed"] == 0


def test_review_prints_thread_id(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Команда review печатает thread_id прогона для последующего resume."""
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.run_review",
        lambda feature, cost_tracker=None, **kwargs: _sample_report(feature),
    )
    _stub_tracing(monkeypatch)
    _stub_preflight_ready(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(
        app, ["review", "payment-refund", "--output", str(tmp_path), "--no-cost"]
    )
    assert result.exit_code == 0, result.output
    assert "thread_id прогона:" in result.output


def test_review_approve_passes_human_decision(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Флаг --approve пробрасывает human_decision='да' в run_review."""
    captured: dict[str, object] = {}

    def _fake(feature: str, cost_tracker: object = None, **kwargs: object) -> ReleaseReport:
        captured.update(kwargs)
        return _sample_report(feature)

    monkeypatch.setattr("qa_agent.graph.review_graph.run_review", _fake)
    _stub_tracing(monkeypatch)
    _stub_preflight_ready(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(
        app,
        ["review", "f", "--output", str(tmp_path), "--no-cost", "--approve"],
    )
    assert result.exit_code == 0, result.output
    assert captured.get("human_decision") == "да"


def test_resume_invokes_run_review_with_resume(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Команда resume вызывает run_review(resume=True) с тем же thread_id."""
    captured: dict[str, object] = {}

    def _fake(feature: str, cost_tracker: object = None, **kwargs: object) -> ReleaseReport:
        captured["feature"] = feature
        captured.update(kwargs)
        return _sample_report(feature)

    monkeypatch.setattr("qa_agent.graph.review_graph.run_review", _fake)
    _stub_tracing(monkeypatch)
    _stub_preflight_ready(monkeypatch)
    _stub_session(monkeypatch)

    result = runner.invoke(
        app,
        ["resume", "payment-refund:abc123", "--output", str(tmp_path), "--no-cost"],
    )
    assert result.exit_code == 0, result.output
    assert captured.get("resume") is True
    assert captured.get("thread_id") == "payment-refund:abc123"
    assert captured.get("feature") == "payment-refund"
    assert "Продолжение прогона" in result.output


def test_resolve_human_decision() -> None:
    """_resolve_human_decision сводит флаги к ответу или интерактивному режиму."""
    from qa_agent.cli import _resolve_human_decision

    assert _resolve_human_decision(approve=True, reject=False, no_input=False) == "да"
    assert _resolve_human_decision(approve=False, reject=True, no_input=False) == "нет"
    assert _resolve_human_decision(approve=False, reject=False, no_input=True) == "нет"
    assert _resolve_human_decision(approve=False, reject=False, no_input=False) is None


class _FakeCheckpointTuple:
    """Минимальная подделка CheckpointTuple для тестов инспекции чекпоинтов."""

    def __init__(
        self,
        thread_id: str,
        ts: str,
        checkpoint_id: str = "cp1",
        messages: list[object] | None = None,
    ) -> None:
        self.config = {
            "configurable": {"thread_id": thread_id, "checkpoint_id": checkpoint_id}
        }
        self.checkpoint = {"ts": ts, "channel_values": {"messages": messages or []}}


class _FakeSaver:
    """Подделка checkpointer с фильтрующим list()."""

    def __init__(self, tuples: list[_FakeCheckpointTuple]) -> None:
        self._tuples = tuples

    def list(self, config: dict | None = None) -> object:
        if config is None:
            return iter(self._tuples)
        tid = config["configurable"]["thread_id"]
        return iter(
            t for t in self._tuples if t.config["configurable"]["thread_id"] == tid
        )


def _fake_open_checkpointer_cm(saver: object) -> object:
    from contextlib import contextmanager

    @contextmanager
    def _cm() -> object:
        yield saver

    return _cm()


def test_threads_list_prints_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """threads list группирует чекпоинты по thread_id и печатает шаги/время."""
    tuples = [
        _FakeCheckpointTuple("feature-a:abc", "2024-01-01T00:00:00"),
        _FakeCheckpointTuple("feature-a:abc", "2024-01-01T00:01:00"),
        _FakeCheckpointTuple("feature-b:def", "2024-01-02T00:00:00"),
    ]
    saver = _FakeSaver(tuples)
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.open_checkpointer",
        lambda: _fake_open_checkpointer_cm(saver),
    )

    result = runner.invoke(app, ["threads", "list"])
    assert result.exit_code == 0, result.output
    assert "feature-a:abc" in result.output
    assert "feature-b:def" in result.output
    assert "шагов=2" in result.output


def test_threads_show_prints_details(monkeypatch: pytest.MonkeyPatch) -> None:
    """threads show печатает детали прогона и последнее сообщение."""
    tuples = [
        _FakeCheckpointTuple(
            "feature-a:abc",
            "2024-01-01T00:01:00",
            checkpoint_id="cp9",
            messages=["промежуточное", "итоговый отчёт готов"],
        )
    ]
    saver = _FakeSaver(tuples)
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.open_checkpointer",
        lambda: _fake_open_checkpointer_cm(saver),
    )

    result = runner.invoke(app, ["threads", "show", "feature-a:abc"])
    assert result.exit_code == 0, result.output
    assert "feature-a:abc" in result.output
    assert "cp9" in result.output
    assert "итоговый отчёт готов" in result.output


def test_threads_unavailable_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    """При недоступном checkpointer команды threads завершаются с кодом 1."""
    monkeypatch.setattr(
        "qa_agent.graph.review_graph.open_checkpointer",
        lambda: _fake_open_checkpointer_cm(None),
    )

    result = runner.invoke(app, ["threads", "list"])
    assert result.exit_code == 1
    assert "недоступен" in result.output.lower()

