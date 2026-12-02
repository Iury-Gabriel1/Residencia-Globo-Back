from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    inspect,
    text,
)
from sqlalchemy import event
from sqlalchemy.pool import NullPool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


load_dotenv()


def normalize_database_url(url: str) -> str:
    if url.startswith("postgres://"):
        return url.replace("postgres://", "postgresql+asyncpg://", 1)
    if url.startswith("postgresql://") and "+" not in url.split("://", 1)[0]:
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    if url.startswith("sqlite:///") and not url.startswith("sqlite+aiosqlite:///"):
        return url.replace("sqlite:///", "sqlite+aiosqlite:///", 1)
    return url


DATABASE_URL = normalize_database_url(
    os.getenv("DATABASE_URL", "sqlite+aiosqlite:///./teleprompter.db")
)
# SQLite/aiosqlite cria uma thread por conexão; reaproveitar conexões de um
# event loop encerrado (comum em TestClient) prende consultas. Cada sessão curta
# abre e fecha a sua própria conexão. Postgres mantém o pool padrão.
ENGINE_OPTIONS: dict[str, object] = {"pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite"):
    ENGINE_OPTIONS["poolclass"] = NullPool
    ENGINE_OPTIONS["connect_args"] = {"timeout": 5}
if os.getenv("SQLALCHEMY_ECHO", "").lower() in {"1", "true", "yes"}:
    ENGINE_OPTIONS["echo"] = True

engine = create_async_engine(DATABASE_URL, **ENGINE_OPTIONS)
if DATABASE_URL.startswith("sqlite"):

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
        # SQLite não valida FKs por padrão; habilitar garante paridade com o
        # Postgres e evita que erros de ordem de INSERT passem nos testes.
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


session_factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)


class Base(DeclarativeBase):
    pass


class SessionRecord(Base):
    __tablename__ = "teleprompter_sessions"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    selected_story: Mapped[int] = mapped_column(Integer, default=0)
    page_index: Mapped[int] = mapped_column(Integer, default=0)
    scroll_position: Mapped[float] = mapped_column(default=0.0)
    paused: Mapped[bool] = mapped_column(Boolean, default=False)
    speed: Mapped[float] = mapped_column(default=1.0)
    font_size: Mapped[int] = mapped_column(Integer, default=36)
    operator_override: Mapped[bool] = mapped_column(Boolean, default=False)
    reading_preferences: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    revision: Mapped[int] = mapped_column(Integer, default=0)


class SpeechEventRecord(Base):
    """Eventos reais de acompanhamento da fala (sem dados demonstrativos)."""

    __tablename__ = "teleprompter_speech_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), index=True)
    intent: Mapped[str] = mapped_column(String(32))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    transcript: Mapped[str] = mapped_column(Text, default="")
    message: Mapped[str] = mapped_column(Text, default="")
    story_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    page_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class SpeechEventTombstone(Base):
    """Marcação persistente de eventos excluídos para impedir recriação tardia."""

    __tablename__ = "teleprompter_speech_event_tombstones"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), index=True)
    event_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fingerprint: Mapped[str] = mapped_column(String(512), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class StoryRecord(Base):
    __tablename__ = "teleprompter_stories"
    __table_args__ = (UniqueConstraint("session_id", "position"),)

    session_id: Mapped[str] = mapped_column(
        ForeignKey("teleprompter_sessions.session_id"), primary_key=True
    )
    story_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    position: Mapped[int] = mapped_column(Integer)
    code: Mapped[str] = mapped_column(String(128))
    headline: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(String(128))
    tone: Mapped[str] = mapped_column(String(256))
    guidance: Mapped[str] = mapped_column(Text, default="")
    alert_level: Mapped[str | None] = mapped_column(String(32), nullable=True)
    extra_data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class PageRecord(Base):
    __tablename__ = "teleprompter_pages"
    __table_args__ = (
        ForeignKeyConstraint(
            ["session_id", "story_id"],
            ["teleprompter_stories.session_id", "teleprompter_stories.story_id"],
            ondelete="CASCADE",
        ),
        UniqueConstraint("session_id", "story_id", "position"),
    )

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    story_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    page_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    story_position: Mapped[int] = mapped_column(Integer)
    position: Mapped[int] = mapped_column(Integer)
    title: Mapped[str] = mapped_column(Text)
    label: Mapped[str] = mapped_column(String(256))
    text: Mapped[str] = mapped_column(Text)
    secondary: Mapped[str | None] = mapped_column(Text, nullable=True)
    keywords: Mapped[list[str]] = mapped_column(JSON, default=list)
    extra_data: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


async def init_database() -> None:
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        columns = await connection.run_sync(
            lambda sync_connection: {
                column["name"]
                for column in inspect(sync_connection).get_columns(
                    SessionRecord.__tablename__
                )
            }
        )
        if "scroll_position" not in columns:
            await connection.execute(
                text(
                    "ALTER TABLE teleprompter_sessions "
                    "ADD COLUMN scroll_position FLOAT NOT NULL DEFAULT 0"
                )
            )
        if "revision" not in columns:
            # Postgres aceita IF NOT EXISTS; SQLite não. A checagem acima já garante idempotência.
            await connection.execute(
                text(
                    "ALTER TABLE teleprompter_sessions "
                    "ADD COLUMN revision INTEGER NOT NULL DEFAULT 0"
                )
            )
        speech_columns = await connection.run_sync(
            lambda sync_connection: {
                column["name"]
                for column in inspect(sync_connection).get_columns(
                    SpeechEventRecord.__tablename__
                )
            }
        )
        if "metrics" not in speech_columns:
            # Migração aditiva: eventos antigos passam a ter métricas vazias.
            await connection.execute(
                text(
                    "ALTER TABLE teleprompter_speech_events "
                    "ADD COLUMN metrics JSON DEFAULT '{}'"
                )
            )


async def close_database() -> None:
    await engine.dispose()
