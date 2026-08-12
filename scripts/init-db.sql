-- Инициализация PostgreSQL (выполняется при первом старте контейнера).
-- Полная схема и сидирование выполняются командой `qa_agent init-db` / `qa_agent seed`.
CREATE EXTENSION IF NOT EXISTS vector;