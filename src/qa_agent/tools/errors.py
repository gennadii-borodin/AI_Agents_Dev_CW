"""Ошибки выполнения инструментов."""


class ToolError(Exception):
    """Ошибка выполнения инструмента с машиночитаемым кодом."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


__all__ = ["ToolError"]
