"""Тесты markdown-загрузчика стандартов."""

from pathlib import Path

import pytest

from qa_agent.data.markdown_loader import load_qa_standards


def test_load_qa_standards_splits_sections(standards_md: Path) -> None:
    """Разбивает документ на чанки по секциям '###'."""
    chunks = load_qa_standards(standards_md)
    assert len(chunks) >= 2
    sections = {chunk.section for chunk in chunks}
    assert "1. Идентификация" in sections
    assert "2. Название" in sections


def test_load_qa_standards_content_present(standards_md: Path) -> None:
    """Содержимое чанков включает текст секций."""
    chunks = load_qa_standards(standards_md)
    all_text = " ".join(chunk.content for chunk in chunks)
    assert "идентификатор" in all_text.lower()
    assert "название" in all_text.lower()


def test_load_qa_standards_source_ref(standards_md: Path) -> None:
    """source_ref содержит имя файла."""
    chunks = load_qa_standards(standards_md)
    assert all(chunk.source_ref == "qa_standarts.md" for chunk in chunks)


def test_load_qa_standards_missing_file(tmp_path: Path) -> None:
    """Отсутствующий файл выбрасывает FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_qa_standards(tmp_path / "missing.md")


def test_load_qa_standards_empty_file(tmp_path: Path) -> None:
    """Пустой файл выбрасывает ValueError."""
    empty = tmp_path / "empty.md"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="пуст"):
        load_qa_standards(empty)


def test_load_qa_standards_no_sections(tmp_path: Path) -> None:
    """Документ без секций '###' выбрасывает ValueError."""
    no_sections = tmp_path / "flat.md"
    no_sections.write_text("# Заголовок\n\nПросто текст без секций.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="не найдено секций"):
        load_qa_standards(no_sections)
