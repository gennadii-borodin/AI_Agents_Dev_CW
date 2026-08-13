"""Настройки приложения из переменных окружения (.env)."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Конфигурация QA Review Agent."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # RouterAI
    routerai_api_key: str = ""
    routerai_base_url: str = "https://routerai.ru/api/v1"

    # Модели по тирам
    model_senior: str = "openai/gpt-4o"
    model_junior: str = "openai/gpt-4o-mini"
    model_embedding: str = "openai/text-embedding-3-small"

    # PostgreSQL
    database_url: str = "postgresql+psycopg://qa:qa@localhost:5432/qa_agent"

    # Phoenix
    phoenix_host: str = "localhost"
    phoenix_port: int = 6006
    phoenix_collector_endpoint: str = "http://localhost:6006"

    # Пути
    data_dir: Path = PROJECT_ROOT / "plan"
    reports_dir: Path = PROJECT_ROOT / "reports"
    skills_dir: Path = PROJECT_ROOT / "src" / "qa_agent" / "skills"
    memory_file: Path = PROJECT_ROOT / "src" / "qa_agent" / "AGENTS.md"

    # Веса приоритетов
    priority_weight_critical: int = 5
    priority_weight_high: int = 3
    priority_weight_medium: int = 1
    priority_weight_low: int = 1

    # Веса TestDesignScore
    td_weight_coverage: float = 0.25
    td_weight_boundary: float = 0.20
    td_weight_negative: float = 0.20
    td_weight_oracle: float = 0.15
    td_weight_reproducibility: float = 0.10
    td_weight_traceability: float = 0.10

    # Лимиты
    max_retries: int = 3
    token_budget: int = 500_000
    recursion_limit: int = 50

    # Retry LLM-вызовов (экспоненциальный backoff + Retry-After + jitter + fallback).
    # max_retries (выше) оставлен для обратной совместимости; здесь — явная стратегия.
    retry_max_attempts: int = 4
    retry_base_delay: float = 1.0
    retry_max_delay: float = 30.0
    retry_budget_seconds: float = 120.0
    retry_jitter_fraction: float = 0.5
    # Модель fallback (идентификатор RouterAI). Пусто — fallback не используется.
    model_fallback: str = ""

    # Саммаризация истории (SummarizationMiddleware, P3):
    # trigger — порог токенов контекста для запуска саммаризации;
    # keep — сколько последних сообщений оставлять после саммаризации.
    summarization_trigger_tokens: int = 100_000
    summarization_keep_messages: int = 20

    @property
    def weights_by_priority(self) -> dict[str, int]:
        """Словарь приоритет → вес для weighted coverage."""
        return {
            "Critical": self.priority_weight_critical,
            "High": self.priority_weight_high,
            "Medium": self.priority_weight_medium,
            "Low": self.priority_weight_low,
        }

    @property
    def test_design_weights(self) -> dict[str, float]:
        """Веса компонент TestDesignScore."""
        return {
            "coverage": self.td_weight_coverage,
            "boundary": self.td_weight_boundary,
            "negative": self.td_weight_negative,
            "oracle": self.td_weight_oracle,
            "reproducibility": self.td_weight_reproducibility,
            "traceability": self.td_weight_traceability,
        }


@lru_cache
def get_settings() -> Settings:
    """Возвращает кэшированный экземпляр настроек."""
    return Settings()
