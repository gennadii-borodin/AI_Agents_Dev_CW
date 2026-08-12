"""Загрузка qa_standarts.md в чанки для векторной памяти (RAG)."""

import re
from pathlib import Path

from qa_agent.models.rules import RuleChunk

MAX_CHUNK_CHARS = 2500
SECTION_SPLIT_RE = re.compile(r"(?m)^(?=### )")
SUBHEADING_SPLIT_RE = re.compile(r"(?m)^(?=#### )")
PARAGRAPH_SPLIT_RE = re.compile(r"\n{2,}")


def load_qa_standards(path: str | Path) -> list[RuleChunk]:
    """Читает Markdown-файл стандартов и разбивает его на чанки.

    Чанк строится по секции `###` (обязательная) и подсекции `####`
    (если есть). Слишком крупные фрагменты дополнительно режутся по абзацам.

    Args:
        path: путь к qa_standarts.md.

    Raises:
        FileNotFoundError: если файла не существует.
        ValueError: если файл пуст или не содержит секций ``### ``.

    Returns:
        Список чанков стандарта для загрузки в pgvector.
    """
    std_path = Path(path)
    if not std_path.exists():
        raise FileNotFoundError(f"Файл стандартов не найден: {std_path}")
    text = std_path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Файл стандартов пуст: {std_path}")

    chunks: list[RuleChunk] = []
    for section, body in _split_sections(text):
        for content in _iter_subsections(body):
            for part in _split_oversized(content):
                chunks.append(
                    RuleChunk(
                        section=section,
                        source_ref=std_path.name,
                        content=part,
                    )
                )
    if not chunks:
        raise ValueError(
            f"В {std_path} не найдено секций '### '. Проверьте формат документа."
        )
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Делит текст на секции по заголовкам '### ' -> (название, тело)."""
    sections: list[tuple[str, str]] = []
    for segment in SECTION_SPLIT_RE.split(text):
        segment = segment.strip()
        if not segment:
            continue
        first_line, _, rest = segment.partition("\n")
        if first_line.startswith("### "):
            sections.append((first_line[4:].strip(), rest.strip("\n")))
    return sections


def _iter_subsections(body: str) -> list[str]:
    """Делит тело секции на подсекции по '#### ' (или возвращает тело целиком)."""
    parts = SUBHEADING_SPLIT_RE.split(body)
    parts = [part.strip().strip("\n") for part in parts if part.strip()]
    if not parts:
        return [body.strip("\n")]
    sub_heads: list[str] = []
    for part in parts:
        first_line, _, rest = part.partition("\n")
        if first_line.startswith("#### "):
            sub_heads.append(f"{first_line[5:].strip()}\n{rest.strip('\n')}")
        else:
            sub_heads.append(part)
    return sub_heads


def _split_oversized(content: str) -> list[str]:
    """Режет фрагмент на части не длиннее MAX_CHUNK_CHARS по границам абзацев."""
    if len(content) <= MAX_CHUNK_CHARS:
        return [content]
    parts = PARAGRAPH_SPLIT_RE.split(content)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for part in parts:
        part_len = len(part)
        if current and current_len + part_len > MAX_CHUNK_CHARS:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0
        current.append(part)
        current_len += part_len
    if current:
        chunks.append("\n\n".join(current))
    return chunks
