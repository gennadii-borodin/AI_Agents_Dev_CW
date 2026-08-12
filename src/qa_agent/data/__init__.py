"""Загрузчики и нормализация входных данных."""

from qa_agent.data.csv_loaders import load_requirements, load_test_cases
from qa_agent.data.markdown_loader import load_qa_standards

__all__ = ["load_qa_standards", "load_requirements", "load_test_cases"]
