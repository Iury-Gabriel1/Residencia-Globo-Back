from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import re
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool
from starlette.websockets import WebSocketState

from alignment import (
    AlignmentTracker,
    SessionAlignmentEngine,
    align_transcript,
    normalize_words,
    page_words,
)
from speech_metrics import compute_segment_metrics, validate_live_metrics
from vad import VoiceActivityDetector
from database import (
    PageRecord,
    SessionRecord,
    SpeechEventRecord,
    SpeechEventTombstone,
    StoryRecord,
    close_database,
    init_database,
    session_factory,
)
from transcription import (
    MAX_PCM_DURATION_SECONDS,
    SAMPLE_RATE as REALTIME_AUDIO_SAMPLE_RATE,
    service as asr_service,
    transcribe_audio_bytes,
    transcribe_pcm16_bytes,
    transcription_model_label,
)

_DEFAULT_TRANSCRIBE_PCM16 = transcribe_pcm16_bytes

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"
MAX_AUDIO_BYTES = 25 * 1024 * 1024
SUPPORTED_AUDIO_EXTENSIONS = {".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"}
MAX_REALTIME_AUDIO_CHUNK_BYTES = 48 * 1024
MAX_REALTIME_AUDIO_BYTES = REALTIME_AUDIO_SAMPLE_RATE * 2 * MAX_PCM_DURATION_SECONDS
MAX_WS_MESSAGE_BYTES = 2 * 1024 * 1024
MAX_CONNECTIONS_PER_SESSION = 12
SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
# A rolagem só começa sozinha após uma correspondência contextual estável e
# forte com o roteiro; ruído ou fala ambígua nunca liberam a leitura.
AUTO_START_MIN_CONFIDENCE = min(
    1.0, max(0.55, float(os.getenv("ALIGNMENT_AUTO_START_CONFIDENCE", "0.82")))
)
AUTO_START_MIN_MATCHED_WORDS = max(3, int(os.getenv("ALIGNMENT_AUTO_START_WORDS", "6")))
AUTO_START_LOOKAHEAD_WORDS = max(5, int(os.getenv("ALIGNMENT_AUTO_START_LOOKAHEAD_WORDS", "25")))


def should_auto_start_reading(
    words: AlignmentResult,
    *,
    paused: bool,
    manual_hold: bool,
    should_apply: bool,
    current_story: int | None = None,
    current_cursor: int | None = None,
) -> bool:
    """Libera a rolagem automática apenas com correspondência forte e estável.

    Ruído, fala curta, improviso ou baixa confiança nunca iniciam a leitura.
    A correspondência precisa estar na matéria atual e próxima do ponto
    confirmado, para que um trecho isolado de outra parte do roteiro não
    dispare a rolagem. O controle manual do operador continua soberano.
    """
    if not (
        should_apply
        and paused
        and not manual_hold
        and words.intent
        in {"continuation", "omission", "repetition", "page_change", "story_change"}
        and words.confidence_level == "high"
        and words.confidence >= AUTO_START_MIN_CONFIDENCE
        and words.matched_words >= AUTO_START_MIN_MATCHED_WORDS
    ):
        return False
    if current_story is not None and words.story_index != current_story:
        return False
    if (
        current_cursor is not None
        and words.cursor_word > current_cursor + AUTO_START_LOOKAHEAD_WORDS
    ):
        return False
    return True
logger = logging.getLogger("teleprompter")


def model_label(model: str) -> str:
    """Rótulo visível ao cliente; o único provedor suportado é o Gemini."""
    return transcription_model_label(model)


def transcription_vocabulary(
    state: dict[str, Any] | None,
    cursor_word: int | None = None,
) -> list[str]:
    """Prioriza o contexto próximo ao cursor e as referências editoriais."""
    if not state:
        return []
    stories = state.get("editorialStories")
    if not isinstance(stories, list) or not stories:
        return []

    active_story = min(
        max(int(state.get("selectedStory", 0)), 0),
        len(stories) - 1,
    )
    active_pages = stories[active_story].get("pages") or []
    active_page = min(max(int(state.get("pageIndex", 0)), 0), max(0, len(active_pages) - 1))
    active_page_obj = active_pages[active_page] if active_pages else None
    active_cursor = 0
    active_header_words = 0
    active_body_words: list[str] = []
    if active_page_obj is not None:
        active_story_obj = stories[active_story]
        total_words = len(page_words(active_story_obj, active_page_obj))
        active_cursor = (
            min(total_words, max(0, cursor_word))
            if cursor_word is not None
            else int(
                total_words
                * min(1.0, max(0.0, float(state.get("scrollPosition", 0) or 0)))
            )
        )
        active_header_words = len(
            normalize_words(
                " ".join(
                    filter(
                        None,
                        [
                            active_story_obj.get("headline", ""),
                            active_page_obj.get("title", ""),
                        ],
                    )
                )
            )
        )
        active_body_words = re.findall(
            r"[\wÀ-ÿ]+",
            " ".join(
                filter(None, [active_page_obj.get("text", ""), active_page_obj.get("secondary") or ""])
            ),
            re.UNICODE,
        )
        active_body_cursor = max(0, active_cursor - active_header_words)
        context_start = max(0, active_body_cursor - 12)
        active_body_words = active_body_words[context_start : active_body_cursor + 68]
    story_order = [
        active_story,
        *(index for index in range(len(stories)) if index != active_story),
    ]
    vocabulary: list[str] = []
    seen: set[str] = set()

    def add_term(value: Any) -> None:
        if not isinstance(value, str):
            return
        term = " ".join(value.split())
        key = term.casefold()
        if term and key not in seen and len(term) <= 100:
            seen.add(key)
            vocabulary.append(term)

    for story_index in story_order:
        story = stories[story_index]
        add_term(story.get("headline"))
        pages = story.get("pages") or []
        page_order = list(range(len(pages)))
        if story_index == active_story and active_page < len(pages):
            page_order.remove(active_page)
            page_order.insert(0, active_page)
        for page_index in page_order:
            page = pages[page_index]
            add_term(page.get("title"))
            if story_index == active_story and page_index == active_page:
                for term in active_body_words:
                    if len(term) >= 5:
                        add_term(term)
            keywords = page.get("keywords") or []
            if isinstance(keywords, list):
                for keyword in keywords:
                    add_term(keyword)
            if len(vocabulary) >= 100:
                return vocabulary[:100]
    return vocabulary[:100]


def session_transcription_vocabulary(
    session_id: str,
    state: dict[str, Any] | None,
) -> list[str]:
    if not state:
        return []
    alignment = last_alignment_by_session.get(session_id)
    if (
        alignment
        and alignment.get("storyIndex") == state.get("selectedStory")
        and alignment.get("pageIndex") == state.get("pageIndex")
        and alignment.get("confidenceLevel") in {"high", "medium"}
        and isinstance(alignment.get("cursorWord"), int)
    ):
        return transcription_vocabulary(state, alignment["cursorWord"])
    return transcription_vocabulary(state)


allowed_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("CORS_ORIGINS", DEFAULT_ORIGINS).split(",")
    if origin.strip()
]
connections: dict[str, set[WebSocket]] = defaultdict(set)
session_locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
message_cache: dict[str, dict[str, float]] = defaultdict(dict)
client_sequences: dict[str, dict[str, int]] = defaultdict(dict)
alignment_trackers: dict[str, AlignmentTracker] = defaultdict(AlignmentTracker)
session_engines: dict[str, SessionAlignmentEngine] = defaultdict(SessionAlignmentEngine)
latest_speech_metrics: dict[str, dict[str, Any]] = {}
last_alignment_by_session: dict[str, dict[str, Any]] = {}
voice_detectors: dict[str, VoiceActivityDetector] = defaultdict(VoiceActivityDetector)
segment_results: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
segment_sequences: dict[str, deque[str]] = defaultdict(lambda: deque(maxlen=250))
pending_event_recovery: dict[str, list[dict[str, Any]]] = defaultdict(list)
background_tasks: set[asyncio.Task[Any]] = set()


class ScriptPage(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    title: str
    label: str
    text: str
    secondary: str | None = None
    keywords: list[str] = Field(default_factory=list)


class ScriptStory(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    code: str
    headline: str
    category: str
    tone: str
    guidance: str = ""
    alertLevel: str | None = None
    pages: list[ScriptPage] = Field(min_length=1)


class SessionState(BaseModel):
    selectedStory: int = Field(default=0, ge=0)
    pageIndex: int = Field(default=0, ge=0)
    scrollPosition: float = Field(default=0, ge=0, le=1)
    paused: bool = False
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    fontSize: int = Field(default=36, ge=18, le=72)
    editorialStories: list[ScriptStory] = Field(default_factory=list)
    operatorOverride: bool = False
    readingPreferences: dict[str, Any] = Field(default_factory=dict)
    revision: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def stable_identifiers(self) -> SessionState:
        """Garante IDs estáveis após reordenação e índices coerentes com o espelho."""
        story_ids = [story.id for story in self.editorialStories]
        if len(set(story_ids)) != len(story_ids):
            raise ValueError("O espelho contém IDs de matérias duplicados.")
        for story in self.editorialStories:
            page_ids = [page.id for page in story.pages]
            if len(set(page_ids)) != len(page_ids):
                raise ValueError(f"A matéria {story.code} contém IDs de páginas duplicados.")
        if self.editorialStories:
            if self.selectedStory >= len(self.editorialStories):
                raise ValueError("Matéria selecionada fora do espelho.")
            pages = self.editorialStories[self.selectedStory].pages
            if pages and self.pageIndex >= len(pages):
                raise ValueError("Página selecionada fora da matéria.")
        return self


class StateUpdate(BaseModel):
    state: SessionState
    baseRevision: int | None = Field(default=None, ge=0)
    force: bool = False


class RundownImport(BaseModel):
    stories: list[ScriptStory] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> RundownImport:
        story_ids = [story.id for story in self.stories]
        if len(set(story_ids)) != len(story_ids):
            raise ValueError("O espelho contém IDs de matérias duplicados.")
        for story in self.stories:
            page_ids = [page.id for page in story.pages]
            if len(set(page_ids)) != len(page_ids):
                raise ValueError(f"A matéria {story.code} contém IDs de páginas duplicados.")
        return self


class ClientMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    type: Literal["ping", "sync", "command", "speech_metrics"]
    clientId: str | None = Field(default=None, max_length=128)
    messageId: str | None = Field(default=None, max_length=128)
    seq: int | None = Field(default=None, ge=0)
    baseRevision: int | None = Field(default=None, ge=0)
    force: bool = False
    state: SessionState | None = None
    command: str | None = Field(default=None, max_length=64)
    selectedStory: int | None = None
    pageIndex: int | None = None
    metrics: dict[str, Any] | None = None


class ResumeRequest(BaseModel):
    baseRevision: int | None = Field(default=None, ge=0)
    force: bool = False


@asynccontextmanager
async def lifespan(_: FastAPI):
    await init_database()
    yield
    for session_id in list(connections):
        for socket in list(connections[session_id]):
            try:
                await asr_service.cancel_stream(session_id)
            except Exception:  # pragma: no cover - cleanup defensivo
                pass
            break
    await close_database()


app = FastAPI(
    title="Teleprompter Realtime API",
    version="3.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


def validate_session_id(session_id: str) -> str:
    if not SESSION_ID_RE.fullmatch(session_id):
        raise HTTPException(status_code=400, detail="Identificador de sessão inválido.")
    return session_id


def origin_allowed(websocket: WebSocket) -> bool:
    origin = websocket.headers.get("origin")
    if not origin:
        return True  # clientes não-browser (testes, scripts) não enviam Origin
    return origin.rstrip("/") in allowed_origins


def websocket_delta_forwarder(websocket: WebSocket, loop: asyncio.AbstractEventLoop):
    """Encaminha tokens da thread do ASR para o event loop do WebSocket."""

    def forward(delta: str) -> None:
        async def send() -> None:
            try:
                await websocket.send_json({"type": "transcription.partial", "delta": delta})
            except (RuntimeError, WebSocketDisconnect, OSError):
                pass

        try:
            loop.call_soon_threadsafe(lambda: asyncio.create_task(send()))
        except RuntimeError:
            pass

    return forward


def is_duplicate(session_id: str, message: ClientMessage) -> bool:
    """Descarta mensagens repetidas e fora de ordem por cliente."""
    identity = message.messageId
    client = message.clientId or "anonymous"
    if message.seq is not None:
        last = client_sequences[session_id].get(client)
        if last is not None and message.seq <= last:
            return True
        client_sequences[session_id][client] = message.seq
    if not identity:
        return False
    cache = message_cache[session_id]
    if identity in cache:
        return True
    cache[identity] = datetime.now(timezone.utc).timestamp()
    if len(cache) > 1000:
        for key in list(cache)[: len(cache) - 1000]:
            cache.pop(key, None)
    return False


async def read_session(db: AsyncSession, session_id: str) -> dict[str, Any] | None:
    record = await db.get(SessionRecord, session_id)
    if record is None:
        return None

    stories = (
        await db.execute(
            select(StoryRecord)
            .where(StoryRecord.session_id == session_id)
            .order_by(StoryRecord.position)
        )
    ).scalars().all()
    pages = (
        await db.execute(
            select(PageRecord)
            .where(PageRecord.session_id == session_id)
            .order_by(PageRecord.story_position, PageRecord.position)
        )
    ).scalars().all()
    pages_by_story: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for page in pages:
        page_data = {
            "id": page.page_id,
            "title": page.title,
            "label": page.label,
            "text": page.text,
            "keywords": page.keywords,
            **page.extra_data,
        }
        if page.secondary is not None:
            page_data["secondary"] = page.secondary
        pages_by_story[page.story_id].append(page_data)

    editorial_stories = []
    for story in stories:
        story_data = {
            "id": story.story_id,
            "code": story.code,
            "headline": story.headline,
            "category": story.category,
            "tone": story.tone,
            "guidance": story.guidance,
            "pages": pages_by_story[story.story_id],
            **story.extra_data,
        }
        if story.alert_level is not None:
            story_data["alertLevel"] = story.alert_level
        editorial_stories.append(story_data)

    return {
        "selectedStory": record.selected_story,
        "pageIndex": record.page_index,
        "scrollPosition": record.scroll_position,
        "paused": record.paused,
        "speed": record.speed,
        "fontSize": record.font_size,
        "editorialStories": editorial_stories,
        "operatorOverride": record.operator_override,
        "readingPreferences": record.reading_preferences,
        "revision": record.revision or 0,
    }


async def save_session(
    db: AsyncSession, session_id: str, state: SessionState
) -> dict[str, Any]:
    state_data = state.model_dump(exclude_none=True)
    record = await db.get(SessionRecord, session_id)
    if record is None:
        record = SessionRecord(session_id=session_id, revision=0)
        db.add(record)

    record.selected_story = state.selectedStory
    record.page_index = state.pageIndex
    record.scroll_position = state.scrollPosition
    record.paused = state.paused
    record.speed = state.speed
    record.font_size = state.fontSize
    record.operator_override = state.operatorOverride
    record.reading_preferences = state.readingPreferences
    record.revision = (record.revision or 0) + 1

    await db.execute(delete(PageRecord).where(PageRecord.session_id == session_id))
    await db.execute(delete(StoryRecord).where(StoryRecord.session_id == session_id))
    # PostgreSQL valida a FK composta (session_id, story_id) imediatamente. Sem
    # relationship() explícita o SQLAlchemy não descobre a ordem sozinho, então
    # gravamos as matérias e fazemos flush antes de inserir as páginas.
    stories_payload: list[tuple[int, dict[str, Any]]] = []
    for story_position, story in enumerate(state.editorialStories):
        story_data = story.model_dump()
        pages_data = story_data.pop("pages")
        extra_data = {
            key: value
            for key, value in story_data.items()
            if key not in {"id", "code", "headline", "category", "tone", "guidance", "alertLevel"}
        }
        db.add(
            StoryRecord(
                session_id=session_id,
                story_id=story.id,
                position=story_position,
                code=story.code,
                headline=story.headline,
                category=story.category,
                tone=story.tone,
                guidance=story.guidance,
                alert_level=story.alertLevel,
                extra_data=extra_data,
            )
        )
        stories_payload.append((story_position, {**story_data, "pages": pages_data}))

    if stories_payload:
        await db.flush()

    for story_position, story_data in stories_payload:
        story_id = story_data["id"]
        for page_position, page in enumerate(story_data["pages"]):
            page_extra_data = {
                key: value
                for key, value in page.items()
                if key not in {"id", "title", "label", "text", "secondary", "keywords"}
            }
            db.add(
                PageRecord(
                    session_id=session_id,
                    story_id=story_id,
                    story_position=story_position,
                    page_id=page["id"],
                    position=page_position,
                    title=page["title"],
                    label=page["label"],
                    text=page["text"],
                    secondary=page.get("secondary"),
                    keywords=page.get("keywords", []),
                    extra_data=page_extra_data,
                )
            )

    await db.commit()
    state_data["revision"] = record.revision
    return state_data


async def broadcast(
    session_id: str, message: dict[str, Any], exclude: WebSocket | None = None
) -> None:
    stale: list[WebSocket] = []
    for socket in list(connections[session_id]):
        if socket is exclude:
            continue
        try:
            await socket.send_json(message)
        except (WebSocketDisconnect, RuntimeError, OSError):
            stale.append(socket)
    for socket in stale:
        connections[session_id].discard(socket)


async def publish_speech_metrics(session_id: str, metrics: dict[str, Any]) -> None:
    latest_speech_metrics[session_id] = metrics
    await broadcast(
        session_id,
        {
            "type": "speech_metrics",
            "sessionId": session_id,
            "source": metrics.get("source", "asr"),
            "metrics": metrics,
        },
    )


def execute_command(state: SessionState, message: dict[str, Any]) -> SessionState:
    command = message.get("command")
    if command == "pause":
        state.paused = True
    elif command == "resume":
        state.paused = False
    elif command == "resume_ai":
        # Confirmação explícita do operador: a IA volta a poder acompanhar a fala.
        state.operatorOverride = False
        state.paused = False
    elif command == "take_control":
        state.operatorOverride = True
        state.paused = True
    elif command in {"next", "previous"}:
        if state.editorialStories:
            story_index = min(state.selectedStory, len(state.editorialStories) - 1)
            pages = state.editorialStories[story_index].pages
            page_index = min(state.pageIndex, len(pages) - 1) if pages else 0
            if command == "next" and pages and page_index < len(pages) - 1:
                state.pageIndex = page_index + 1
            elif command == "next" and story_index < len(state.editorialStories) - 1:
                state.selectedStory = story_index + 1
                state.pageIndex = 0
            elif command == "previous" and page_index > 0:
                state.pageIndex = page_index - 1
            elif command == "previous" and story_index > 0:
                state.selectedStory = story_index - 1
                state.pageIndex = len(state.editorialStories[story_index - 1].pages) - 1
            state.scrollPosition = 0
        state.operatorOverride = True
        state.paused = True
    elif command == "select_story":
        story_index = message.get("selectedStory", message.get("value"))
        if not isinstance(story_index, int) or not 0 <= story_index < len(state.editorialStories):
            raise ValueError("Índice de matéria inválido.")
        state.selectedStory = story_index
        state.pageIndex = 0
        state.scrollPosition = 0
        state.operatorOverride = True
        state.paused = True
    elif command == "select_page":
        page_index = message.get("pageIndex", message.get("value"))
        if (
            not isinstance(page_index, int)
            or not 0 <= state.selectedStory < len(state.editorialStories)
            or not 0 <= page_index < len(state.editorialStories[state.selectedStory].pages)
        ):
            raise ValueError("Índice de página inválido.")
        state.pageIndex = page_index
        state.scrollPosition = 0
        state.operatorOverride = True
        state.paused = True
    else:
        raise ValueError("Comando não reconhecido.")
    return state


def _background_done(task: asyncio.Task[Any]) -> None:
    background_tasks.discard(task)
    if task.cancelled():
        return
    error = task.exception()
    if error is not None:
        logger.error("Tarefa de fundo falhou: %s", error, exc_info=error)


def schedule_background(coro: Any) -> asyncio.Task[Any]:
    """Mantém trabalho de sessão vivo vivo após o cliente desconectar."""
    task = asyncio.create_task(coro)
    background_tasks.add(task)
    task.add_done_callback(_background_done)
    return task


def _speech_fingerprint(intent: str, transcript: str) -> str:
    words = normalize_words(transcript)
    if intent not in {"improvisation", "omission", "repetition"}:
        return ""
    return " ".join(words[-12:])


async def _is_tombstoned(
    db: AsyncSession, session_id: str, intent: str, transcript: str, event_id: int | None = None
) -> bool:
    fingerprint = _speech_fingerprint(intent, transcript)
    tombstones = (
        await db.execute(
            select(SpeechEventTombstone)
            .where(SpeechEventTombstone.session_id == session_id)
        )
    ).scalars().all()
    if event_id is not None and any(record.event_id == event_id for record in tombstones):
        return True
    return bool(fingerprint and any(record.fingerprint == fingerprint for record in tombstones))


async def _persist_speech_event(
    db: AsyncSession,
    session_id: str,
    story_id: str,
    page_id: str,
    intent: str,
    confidence: float,
    transcript: str,
    message: str,
    metrics: dict[str, Any],
    existing_event_id: int | None = None,
) -> SpeechEventRecord | None:
    if await _is_tombstoned(db, session_id, intent, transcript, existing_event_id):
        return None
    if existing_event_id is not None:
        existing_record = (
            await db.execute(
                select(SpeechEventRecord).where(
                    SpeechEventRecord.session_id == session_id,
                    SpeechEventRecord.id == existing_event_id,
                )
            )
        ).scalar_one_or_none()
        if existing_record is not None:
            existing_record.transcript = transcript[:4000]
            existing_record.confidence = max(existing_record.confidence, confidence)
            existing_record.message = message
            existing_record.story_id = story_id
            existing_record.page_id = page_id
            existing_record.metrics = metrics
            return existing_record

    fingerprint = _speech_fingerprint(intent, transcript)
    if fingerprint:
        recent = (
            await db.execute(
                select(SpeechEventRecord)
                .where(
                    SpeechEventRecord.session_id == session_id,
                    SpeechEventRecord.intent == intent,
                    SpeechEventRecord.story_id == story_id,
                    SpeechEventRecord.page_id == page_id,
                )
                .order_by(SpeechEventRecord.created_at.desc())
                .limit(20)
            )
        ).scalars().all()
        for record in recent:
            existing = _speech_fingerprint(intent, record.transcript)
            if not existing or not fingerprint:
                continue
            existing_words = existing.split()
            fingerprint_words = fingerprint.split()
            overlap = len(set(existing_words) & set(fingerprint_words))
            denominator = max(1, min(len(existing_words), len(fingerprint_words)))
            if existing == fingerprint or overlap / denominator >= 0.8:
                record.transcript = transcript[:4000]
                record.confidence = max(record.confidence, confidence)
                record.message = message
                record.metrics = metrics
                return record

    record = SpeechEventRecord(
        session_id=session_id,
        intent=intent,
        confidence=confidence,
        transcript=transcript[:4000],
        message=message,
        story_id=story_id,
        page_id=page_id,
        metrics=metrics,
    )
    db.add(record)
    return record


def _serialize_speech_event(record: SpeechEventRecord, chronological_index: int | None = None) -> dict[str, Any]:
    metrics = record.metrics or {}
    payload: dict[str, Any] = {
        "id": record.id,
        "intent": record.intent,
        "confidence": record.confidence,
        "transcript": record.transcript,
        "message": record.message,
        "storyId": record.story_id,
        "pageId": record.page_id,
        "originalText": metrics.get("originalText", ""),
        "spokenText": metrics.get("spokenText", record.transcript),
        "improvisedText": metrics.get("improvisedText", metrics.get("spokenText", record.transcript)),
        "previousText": metrics.get("previousText", ""),
        "nextText": metrics.get("nextText", ""),
        "storyIndex": metrics.get("storyIndex"),
        "pageIndex": metrics.get("pageIndex"),
        "pageTitle": metrics.get("pageTitle", ""),
        "pageLabel": metrics.get("pageLabel", ""),
        "cursorWord": metrics.get("cursorWord"),
        "totalWords": metrics.get("totalWords"),
        "positionPercent": metrics.get("positionPercent"),
        "status": metrics.get("status", "saved"),
        "metrics": metrics,
        "createdAt": record.created_at.isoformat() if record.created_at else None,
    }
    if chronological_index is not None:
        payload["chronologicalIndex"] = chronological_index
    return payload


async def _flush_pending_recovery(db: AsyncSession, session_id: str) -> None:
    queued = pending_event_recovery.get(session_id)
    if not queued:
        return
    remaining: list[dict[str, Any]] = []
    for item in queued:
        try:
            await _persist_speech_event(
                db,
                session_id=session_id,
                story_id=item["story_id"],
                page_id=item["page_id"],
                intent=item["intent"],
                confidence=item["confidence"],
                transcript=item["transcript"],
                message=item["message"],
                metrics=item["metrics"],
                existing_event_id=item.get("existing_event_id"),
            )
        except Exception:
            remaining.append(item)
    if remaining:
        pending_event_recovery[session_id] = remaining[-50:]
    else:
        pending_event_recovery.pop(session_id, None)


async def apply_speech_alignment(
    session_id: str,
    transcript: str,
    duration_ms: float = 0,
    pause_ms: float = 0,
    speech_detected: bool | None = None,
    started_at: str | None = None,
    ended_at: str | None = None,
) -> dict[str, Any] | None:
    """Compara a fala ao roteiro, persiste o evento e aplica mudanças estáveis.

    O controle manual é soberano: enquanto `operatorOverride` estiver ativo a
    fala nunca desloca o texto. A IA apenas registra evidências e sugere a
    retomada, que precisa ser confirmada pelo operador.
    """
    if not transcript.strip():
        return None
    duration_ms = min(30_000.0, max(0.0, float(duration_ms or 0)))
    metrics = compute_segment_metrics(
        transcript,
        duration_ms,
        pause_ms,
        speech_detected=speech_detected,
        started_at=started_at,
        ended_at=ended_at,
    )
    improv_broadcast_event: dict[str, Any] | None = None
    event_to_recover: dict[str, Any] | None = None
    try:
      async with session_locks[session_id]:
        async with session_factory() as db:
            await _flush_pending_recovery(db, session_id)
            current = await read_session(db, session_id)
            if current is None or not current["editorialStories"]:
                return None
            story_index = min(current["selectedStory"], len(current["editorialStories"]) - 1)
            pages = current["editorialStories"][story_index]["pages"]
            page_index = min(current["pageIndex"], len(pages) - 1) if pages else 0
            current_cursor = (
                int(len(page_words(current["editorialStories"][story_index], pages[page_index])) * current["scrollPosition"])
                if pages
                else 0
            )
            previous_alignment = last_alignment_by_session.get(session_id)
            if (
                not current.get("operatorOverride")
                and previous_alignment
                and previous_alignment.get("storyIndex") == story_index
                and previous_alignment.get("pageIndex") == page_index
                and previous_alignment.get("confidenceLevel") in {"high", "medium"}
                and isinstance(previous_alignment.get("cursorWord"), int)
            ):
                current_cursor = min(
                    len(page_words(current["editorialStories"][story_index], pages[page_index])),
                    max(0, previous_alignment["cursorWord"]),
                )
            engine = session_engines[session_id]
            words, should_apply_engine, improv_payload = engine.process(
                current["editorialStories"],
                story_index,
                page_index,
                current_cursor,
                transcript,
                pause_ms=pause_ms,
                speech_detected=speech_detected,
            )
            alignment_trackers[session_id] = engine.tracker
            manual_hold = bool(current.get("operatorOverride"))
            should_apply = should_apply_engine and not manual_hold

            # Auto-start da leitura: apenas após uma correspondência contextual
            # estável, de alta confiança e com várias palavras do roteiro. O
            # override manual do operador continua soberano.
            auto_started = should_auto_start_reading(
                words,
                paused=bool(current.get("paused")),
                manual_hold=manual_hold,
                should_apply=should_apply,
                current_story=story_index,
                current_cursor=current_cursor,
            )
            if auto_started:
                current["paused"] = False

            target_story = current["editorialStories"][words.story_index]
            target_pages = target_story["pages"]
            target_page = target_pages[min(words.page_index, len(target_pages) - 1)] if target_pages else None
            original_text = " ".join(filter(None, [
                target_story.get("headline", ""),
                target_page.get("title", "") if target_page else "",
                target_page.get("text", "") if target_page else "",
                target_page.get("secondary", "") if target_page else "",
            ]))
            position_percent = round(words.cursor_word / max(1, words.total_words) * 100, 1) if words.total_words else 0.0
            persisted_metrics = {
                **metrics.as_dict(),
                "originalText": original_text,
                "spokenText": words.improvised_text or transcript,
                "improvisedText": words.improvised_text or "",
                "previousText": words.previous_text,
                "nextText": words.next_text,
                "storyIndex": words.story_index,
                "pageIndex": words.page_index,
                "pageTitle": target_page.get("title", "") if target_page else "",
                "pageLabel": target_page.get("label", "") if target_page else "",
                "cursorWord": words.cursor_word,
                "totalWords": words.total_words,
                "positionPercent": position_percent,
                "confidenceLevel": words.confidence_level,
                "status": "saved",
            }
            persisted_event: SpeechEventRecord | None = None
            if should_apply and words.intent in {"page_change", "story_change", "resumption"}:
                current["selectedStory"] = words.story_index
                current["pageIndex"] = words.page_index
                current["scrollPosition"] = min(1.0, words.cursor_word / max(1, words.total_words))
                # Movimento feito pela própria IA não caracteriza tomada manual.
                current["operatorOverride"] = False
            elif should_apply and words.intent in {"continuation", "omission", "repetition", "improvisation"}:
                if words.total_words > 0:
                    current["scrollPosition"] = min(1.0, words.cursor_word / max(1, words.total_words))

            if improv_payload is not None:
                improv_story = current["editorialStories"][improv_payload["storyIndex"]]
                improv_page = improv_story["pages"][improv_payload["pageIndex"]]
                improv_total = max(1, improv_payload["totalWords"])
                improv_pct = round(improv_payload["cursorWord"] / improv_total * 100, 1)
                improv_metrics = {
                    **persisted_metrics,
                    "spokenText": improv_payload["improvisedText"],
                    "improvisedText": improv_payload["improvisedText"],
                    "previousText": improv_payload["previousText"],
                    "nextText": improv_payload["nextText"],
                    "storyIndex": improv_payload["storyIndex"],
                    "pageIndex": improv_payload["pageIndex"],
                    "pageTitle": improv_page.get("title", ""),
                    "pageLabel": improv_page.get("label", ""),
                    "cursorWord": improv_payload["cursorWord"],
                    "totalWords": improv_payload["totalWords"],
                    "positionPercent": improv_pct,
                    "startedAt": improv_payload.get("startedAt"),
                }
                improv_record = await _persist_speech_event(
                    db,
                    session_id=session_id,
                    story_id=improv_payload["storyId"],
                    page_id=improv_payload["pageId"],
                    intent="improvisation",
                    confidence=max(words.confidence, 0.72),
                    transcript=improv_payload["improvisedText"],
                    message="Trecho improvisado consolidado fora do roteiro.",
                    metrics=improv_metrics,
                    existing_event_id=improv_payload.get("existingEventId"),
                )
                event_to_recover = {
                    "story_id": improv_payload["storyId"],
                    "page_id": improv_payload["pageId"],
                    "intent": "improvisation",
                    "confidence": max(words.confidence, 0.72),
                    "transcript": improv_payload["improvisedText"],
                    "message": "Trecho improvisado consolidado fora do roteiro.",
                    "metrics": improv_metrics,
                    "existing_event_id": improv_payload.get("existingEventId"),
                }
                if improv_record is not None:
                    await db.flush()
                    if engine.pending_improv is not None:
                        engine.pending_improv.persisted_event_id = improv_record.id
                    if words.intent == "improvisation":
                        persisted_event = improv_record
                    else:
                        improv_broadcast_event = {
                            "intent": "improvisation",
                            "confidence": improv_record.confidence,
                            "confidenceLevel": "high",
                            "storyIndex": improv_payload["storyIndex"],
                            "pageIndex": improv_payload["pageIndex"],
                            "cursorWord": improv_payload["cursorWord"],
                            "totalWords": improv_payload["totalWords"],
                            "positionPercent": improv_pct,
                            "message": improv_record.message,
                            "transcript": improv_payload["improvisedText"],
                            "spokenText": improv_payload["improvisedText"],
                            "improvisedText": improv_payload["improvisedText"],
                            "previousText": improv_payload["previousText"],
                            "nextText": improv_payload["nextText"],
                            "pageTitle": improv_page.get("title", ""),
                            "pageLabel": improv_page.get("label", ""),
                            "eventId": improv_record.id,
                            "applied": True,
                            "manualHold": manual_hold,
                        }
            elif words.intent in {"omission", "repetition", "page_change", "story_change", "resumption"}:
                persisted_event = await _persist_speech_event(
                    db,
                    session_id=session_id,
                    story_id=current["editorialStories"][words.story_index]["id"],
                    page_id=current["editorialStories"][words.story_index]["pages"][words.page_index]["id"],
                    intent=words.intent,
                    confidence=words.confidence,
                    transcript=transcript,
                    message=words.message,
                    metrics=persisted_metrics,
                )
                if persisted_event is not None:
                    await db.flush()

            saved_state: dict[str, Any] | None = None
            if manual_hold:
                # Somente o evento é persistido; o estado operacional permanece intacto.
                await db.commit()
            else:
                saved_state = await save_session(db, session_id, SessionState.model_validate(current))
    except Exception:
      logger.exception("Falha temporária ao persistir alinhamento da sessão %s; mantendo buffer de recuperação", session_id)
      if event_to_recover is not None:
          pending_event_recovery[session_id].append(event_to_recover)
          pending_event_recovery[session_id] = pending_event_recovery[session_id][-50:]
      return None
    event = words.as_dict()
    event["transcript"] = transcript[:1800]
    event["applied"] = should_apply
    event["manualHold"] = manual_hold
    event["autoStarted"] = auto_started
    event["originalText"] = original_text
    event["storyId"] = target_story.get("id")
    event["pageId"] = target_page.get("id") if target_page else None
    event["spokenText"] = (words.improvised_text or transcript)[:1800]
    event["positionPercent"] = position_percent
    event["pageTitle"] = persisted_metrics["pageTitle"]
    event["pageLabel"] = persisted_metrics["pageLabel"]
    event["metrics"] = persisted_metrics
    if persisted_event is not None:
        event["eventId"] = persisted_event.id
    last_alignment_by_session[session_id] = event
    if improv_broadcast_event is not None:
        await broadcast(session_id, {"type": "alignment", "sessionId": session_id, "alignment": improv_broadcast_event})
    await broadcast(session_id, {"type": "alignment", "sessionId": session_id, "alignment": event})
    await publish_speech_metrics(session_id, metrics.as_dict())
    if saved_state is not None:
        await broadcast(session_id, {"type": "state", "sessionId": session_id, "state": saved_state, "source": "speech"})
    return event


@app.get("/")
async def root() -> dict[str, str]:
    return {"service": "Teleprompter Realtime API", "docs": "/docs", "health": "/api/health"}


@app.get("/api/health")
async def health() -> dict[str, Any]:
    database_status = "ok"
    try:
        async with session_factory() as db:
            await db.execute(select(1))
    except Exception as error:
        database_status = f"error: {type(error).__name__}"
        logger.exception("Falha no health check do banco")
    status = asr_service.status()
    return {
        "status": "ok" if database_status == "ok" else "degraded",
        "service": "teleprompter-realtime",
        "database": database_status,
        "asr": {"engine": status.name, "state": status.state, "available": status.available},
    }


@app.get("/api/asr/status")
async def asr_status() -> dict[str, Any]:
    """Estado detalhado das engines, sem carregar modelos e sem expor segredos."""
    return asr_service.describe()


@app.post("/api/transcriptions")
async def transcribe_audio(
    audio: UploadFile = File(...), model: str = Form("gemini")
) -> dict[str, str]:
    try:
        model = asr_service.resolve_model(model)
    except ValueError:
        raise HTTPException(status_code=400, detail="Modelo de transcrição inválido.")
    filename = audio.filename or ""
    extension = os.path.splitext(filename)[1].lower()
    if extension not in SUPPORTED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Formato de áudio não suportado. Envie MP3, MP4, MPEG, MPGA, M4A, WAV ou WEBM.",
        )

    contents = await audio.read(MAX_AUDIO_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="O arquivo de áudio está vazio.")
    if len(contents) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="O arquivo de áudio excede o limite de 25 MB.")

    try:
        text = await run_in_threadpool(transcribe_audio_bytes, contents, extension, model)
    except Exception as error:
        logger.exception("Falha na transcrição do arquivo %s", filename)
        raise HTTPException(
            status_code=503,
            detail="O serviço Gemini não conseguiu processar o áudio.",
        ) from error

    return {"text": text, "model": model_label(model)}


@app.websocket("/ws/{session_id}/transcription")
async def realtime_transcription_endpoint(
    websocket: WebSocket, session_id: str, model: str = "gemini"
) -> None:
    if not SESSION_ID_RE.fullmatch(session_id) or not origin_allowed(websocket):
        await websocket.close(code=1008, reason="Origem ou sessão não permitida.")
        return
    await websocket.accept()
    try:
        model = asr_service.resolve_model(model)
    except ValueError:
        await websocket.send_json({
            "type": "error",
            "code": "invalid_model",
            "fatal": True,
            "message": "Modelo de transcrição inválido.",
        })
        await websocket.close(code=1008, reason="Modelo de transcrição inválido.")
        return
    event_loop = asyncio.get_running_loop()
    delta_handler = websocket_delta_forwarder(websocket, event_loop)
    try:
        await asr_service.start_stream(session_id, delta_handler, model=model)
    except ValueError:
        await websocket.send_json({
            "type": "error",
            "code": "invalid_model",
            "fatal": True,
            "message": "Modelo de transcrição inválido.",
        })
        await websocket.close(code=1008, reason="Modelo de transcrição inválido.")
        return
    except Exception as error:
        logger.exception("Falha ao iniciar streaming de ASR na sessão %s", session_id)
        await websocket.send_json({
            "type": "error",
            "code": "asr_unavailable",
            "fatal": True,
            "message": f"Não foi possível iniciar o reconhecimento de voz: {error}"[:500],
        })
        await websocket.close(code=1011, reason="ASR indisponível.")
        return

    audio_buffer = bytearray()
    status = asr_service.status_for(model)
    vocabulary_refresh_at = 0.0
    script_vocabulary: list[str] = []
    try:
        try:
            async with session_factory() as db:
                script_vocabulary = session_transcription_vocabulary(
                    session_id,
                    await read_session(db, session_id),
                )
            vocabulary_refresh_at = event_loop.time() + 5.0
        except Exception:
            logger.exception(
                "Falha ao carregar vocabulário editorial para a transcrição da sessão %s",
                session_id,
            )
            vocabulary_refresh_at = event_loop.time() + 5.0
        await websocket.send_json(
            {
                "type": "session.updated",
                "model": model_label(model),
                "sample_rate": REALTIME_AUDIO_SAMPLE_RATE,
                "engine": status.name,
                "supportsTokenStreaming": status.supports_token_streaming,
                "chunkMs": status.chunk_ms,
            }
        )
        while True:
            raw_message = await websocket.receive_text()
            if len(raw_message) > MAX_WS_MESSAGE_BYTES:
                await websocket.send_json({"type": "error", "message": "Mensagem de áudio muito grande."})
                continue
            try:
                message = json.loads(raw_message)
            except json.JSONDecodeError:
                await websocket.send_json({"type": "error", "message": "Mensagem de áudio inválida."})
                continue

            message_type = message.get("type") if isinstance(message, dict) else None
            if message_type == "ping":
                await websocket.send_json({
                    "type": "pong",
                    "timestamp": message.get("timestamp"),
                    "serverTimestamp": datetime.now(timezone.utc).isoformat(),
                })
                continue
            if message_type == "speech_metrics":
                try:
                    metrics = validate_live_metrics(message.get("metrics"))
                except ValueError as error:
                    await websocket.send_json({"type": "error", "message": str(error)})
                    continue
                await publish_speech_metrics(
                    session_id,
                    {
                        **metrics,
                        "source": "operator",
                        "updatedAt": datetime.now(timezone.utc).isoformat(),
                    },
                )
                continue
            if message_type == "vad_state":
                active = bool(message.get("active", False))
                pause_ms = min(30_000.0, max(0.0, float(message.get("pauseMs") or 0.0)))
                prev = latest_speech_metrics.get(session_id) or {}
                prev_ppm = float(prev.get("ppm") or 0.0) if active and prev.get("source") != "operator" else 0.0
                prev_art = float(prev.get("articulationPpm") or prev_ppm) if active else 0.0
                await publish_speech_metrics(
                    session_id,
                    {
                        "words": int(prev.get("words") or 0) if active else 0,
                        "durationMs": int(prev.get("durationMs") or 0) if active else 0,
                        "pauseMs": 0 if active else round(pause_ms),
                        "ppm": round(prev_ppm, 1),
                        "articulationPpm": round(prev_art, 1),
                        "active": active and prev_ppm > 0,
                        "source": "vad",
                        "updatedAt": datetime.now(timezone.utc).isoformat(),
                    },
                )
                continue

            if message_type == "input_audio_buffer.append":
                encoded_audio = message.get("audio")
                segment_id = message.get("segment_id")
                sequence = message.get("sequence")
                if not isinstance(encoded_audio, str):
                    await websocket.send_json({"type": "error", "message": "Bloco de áudio inválido."})
                    continue
                try:
                    audio_bytes = base64.b64decode(encoded_audio, validate=True)
                except (binascii.Error, ValueError):
                    await websocket.send_json({"type": "error", "message": "Bloco de áudio inválido."})
                    continue
                if (
                    not audio_bytes
                    or len(audio_bytes) > MAX_REALTIME_AUDIO_CHUNK_BYTES
                    or len(audio_buffer) + len(audio_bytes) > MAX_REALTIME_AUDIO_BYTES
                    or len(audio_bytes) % 2
                ):
                    await websocket.send_json({"type": "error", "message": "Tamanho do bloco de áudio inválido."})
                    continue
                audio_buffer.extend(audio_bytes)
                voice_detectors[session_id].feed(audio_bytes)
                continue

            if message_type != "input_audio_buffer.commit":
                await websocket.send_json({"type": "error", "message": "Evento de transcrição não permitido."})
                continue

            item_id = message.get("segment_id")
            if not isinstance(item_id, str) or not re.fullmatch(r"[A-Za-z0-9._-]{8,128}", item_id):
                item_id = uuid.uuid4().hex
            if item_id in segment_sequences[session_id]:
                cached = segment_results[session_id].get(item_id)
                if cached:
                    await websocket.send_json({"type": "input_audio_buffer.committed", "item_id": item_id, "duplicate": True})
                    await websocket.send_json({
                        "type": "conversation.item.input_audio_transcription.completed",
                        "item_id": item_id,
                        "transcript": cached["transcript"],
                        "duplicate": True,
                    })
                else:
                    await websocket.send_json({"type": "input_audio_buffer.committed", "item_id": item_id, "duplicate": True})
                continue
            segment_sequences[session_id].append(item_id)

            audio_bytes = bytes(audio_buffer)
            audio_buffer.clear()
            if not audio_bytes:
                try:
                    segment_sequences[session_id].remove(item_id)
                except ValueError:
                    pass
                continue

            duration_ms = len(audio_bytes) / 2 / REALTIME_AUDIO_SAMPLE_RATE * 1000.0
            speech_detected, pause_ms = voice_detectors[session_id].commit()
            ended_at = datetime.now(timezone.utc)
            started_at = ended_at - timedelta(milliseconds=duration_ms)
            await websocket.send_json({"type": "input_audio_buffer.committed", "item_id": item_id})
            await websocket.send_json(
                {
                    "type": "transcription.started",
                    "item_id": item_id,
                    "message": "Transcrevendo com Gemini. O microfone permanece ativo.",
                }
            )
            try:
                if transcribe_pcm16_bytes is _DEFAULT_TRANSCRIBE_PCM16:
                    if event_loop.time() >= vocabulary_refresh_at:
                        try:
                            async with session_factory() as db:
                                script_vocabulary = session_transcription_vocabulary(
                                    session_id,
                                    await read_session(db, session_id),
                                )
                            vocabulary_refresh_at = event_loop.time() + 5.0
                        except Exception:
                            logger.exception(
                                "Falha ao atualizar vocabulário editorial da sessão %s",
                                session_id,
                            )
                            vocabulary_refresh_at = event_loop.time() + 5.0
                    transcript = await asr_service.transcribe_pcm16(
                        audio_bytes,
                        REALTIME_AUDIO_SAMPLE_RATE,
                        model,
                        custom_vocabulary=script_vocabulary,
                    )
                else:
                    transcript = await run_in_threadpool(
                        transcribe_pcm16_bytes, audio_bytes, REALTIME_AUDIO_SAMPLE_RATE, model
                    )
            except Exception:
                # Falha isolada de um trecho: a captura e o WebSocket continuam.
                logger.exception("Falha na transcrição ao vivo da sessão %s", session_id)
                transcript = ""
                await websocket.send_json({
                    "type": "error",
                    "code": "transcription_failed",
                    "fatal": False,
                    "item_id": item_id,
                    "message": "Não foi possível transcrever este trecho. O microfone continua ativo.",
                })
            if transcript:
                await websocket.send_json(
                    {
                        "type": "conversation.item.input_audio_transcription.delta",
                        "item_id": item_id,
                        "delta": transcript,
                    }
                )
            latest_speech_metrics[session_id] = compute_segment_metrics(
                transcript,
                duration_ms,
                pause_ms,
                speech_detected=speech_detected,
                started_at=started_at.isoformat(),
                ended_at=ended_at.isoformat(),
            ).as_dict()
            session_cache = segment_results[session_id]
            session_cache[item_id] = {
                "transcript": transcript,
                "startedAt": started_at.isoformat(),
                "endedAt": ended_at.isoformat(),
            }
            while len(session_cache) > 250:
                oldest_key = next(iter(session_cache))
                session_cache.pop(oldest_key, None)
            await websocket.send_json(
                {
                    "type": "conversation.item.input_audio_transcription.completed",
                    "item_id": item_id,
                    "transcript": transcript,
                }
            )
            # Não aguardar: se o apresentador fechar o microfone, o evento de fala
            # já capturado ainda precisa ser persistido e transmitido ao operador.
            schedule_background(
                apply_speech_alignment(
                    session_id,
                    transcript,
                    duration_ms=duration_ms,
                    pause_ms=pause_ms,
                    speech_detected=speech_detected,
                    started_at=started_at.isoformat(),
                    ended_at=ended_at.isoformat(),
                )
            )
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Falha no WebSocket de transcrição da sessão %s", session_id)
        if websocket.client_state == WebSocketState.CONNECTED:
            await websocket.send_json({
                "type": "error",
                "code": "transcription_service_failed",
                "fatal": True,
                "message": "Falha no serviço de transcrição.",
            })
    finally:
        await asr_service.cancel_stream(session_id)
        if websocket.client_state == WebSocketState.CONNECTED:
            try:
                await websocket.close()
            except (WebSocketDisconnect, RuntimeError):
                logger.debug("Cliente encerrou a conexão de transcrição da sessão %s", session_id)


@app.get("/api/sessions/{session_id}/state")
async def get_session_state(session_id: str) -> dict[str, Any]:
    validate_session_id(session_id)
    async with session_factory() as db:
        state = await read_session(db, session_id)
    return {"sessionId": session_id, "state": state}


@app.get("/api/sessions/{session_id}/speech")
async def get_speech_status(session_id: str) -> dict[str, Any]:
    validate_session_id(session_id)
    return {
        "sessionId": session_id,
        "metrics": latest_speech_metrics.get(session_id),
        "suggestion": last_alignment_by_session.get(session_id),
    }


@app.post("/api/sessions/{session_id}/resume-ai")
async def confirm_ai_resume(session_id: str, request: ResumeRequest) -> dict[str, Any]:
    """Confirma explicitamente a volta do acompanhamento automático pela IA."""
    validate_session_id(session_id)
    async with session_locks[session_id]:
        async with session_factory() as db:
            current = await read_session(db, session_id)
            if current is None:
                raise HTTPException(status_code=404, detail="Sessão não encontrada.")
            current_revision = current["revision"] if current else 0
            if (
                request.baseRevision is not None
                and request.baseRevision < current_revision
                and not request.force
            ):
                return {"ok": False, "conflict": True, "state": current}
            current["operatorOverride"] = False
            current["paused"] = False
            saved = await save_session(db, session_id, SessionState.model_validate(current))
        alignment_trackers[session_id].reset()
        session_engines[session_id].reset()
        latest_speech_metrics.pop(session_id, None)
        await broadcast(
            session_id,
            {
                "type": "command",
                "sessionId": session_id,
                "command": "resume_ai",
                "state": saved,
                "source": "operator-confirmation",
                "revision": saved["revision"],
            },
        )
        last_alignment_by_session.pop(session_id, None)
    return {"ok": True, "sessionId": session_id, "state": saved}


@app.get("/api/sessions/{session_id}/history")
async def get_session_history(
    session_id: str,
    limit: int = 1000,
    offset: int = 0,
    order: Literal["asc", "desc"] = "desc",
) -> dict[str, Any]:
    """Histórico paginado de eventos de fala para auditoria e DR."""
    validate_session_id(session_id)
    limit = max(1, min(5000, limit))
    offset = max(0, offset)
    async with session_factory() as db:
        if pending_event_recovery.get(session_id):
            await _flush_pending_recovery(db, session_id)
            await db.commit()
        total = int(
            (
                await db.execute(
                    select(func.count())
                    .select_from(SpeechEventRecord)
                    .where(SpeechEventRecord.session_id == session_id)
                )
            ).scalar_one()
        )
        sort_col = (
            (SpeechEventRecord.created_at.asc(), SpeechEventRecord.id.asc())
            if order == "asc"
            else (SpeechEventRecord.created_at.desc(), SpeechEventRecord.id.desc())
        )
        records = (
            await db.execute(
                select(SpeechEventRecord)
                .where(SpeechEventRecord.session_id == session_id)
                .order_by(*sort_col)
                .limit(limit)
                .offset(offset)
            )
        ).scalars().all()
    return {
        "sessionId": session_id,
        "total": total,
        "limit": limit,
        "offset": offset,
        "events": [
            _serialize_speech_event(
                record,
                chronological_index=(offset + idx + 1) if order == "asc" else max(1, total - (offset + idx)),
            )
            for idx, record in enumerate(records)
        ],
    }


@app.get("/api/sessions/{session_id}/events")
async def get_speech_events(
    session_id: str,
    limit: int = 50,
    order: Literal["asc", "desc"] = "desc",
) -> dict[str, Any]:
    validate_session_id(session_id)
    limit = max(1, min(200, limit))
    async with session_factory() as db:
        if pending_event_recovery.get(session_id):
            await _flush_pending_recovery(db, session_id)
            await db.commit()
        total = int(
            (
                await db.execute(
                    select(func.count())
                    .select_from(SpeechEventRecord)
                    .where(SpeechEventRecord.session_id == session_id)
                )
            ).scalar_one()
        )
        sort_col = (
            (SpeechEventRecord.created_at.asc(), SpeechEventRecord.id.asc())
            if order == "asc"
            else (SpeechEventRecord.created_at.desc(), SpeechEventRecord.id.desc())
        )
        records = (
            await db.execute(
                select(SpeechEventRecord)
                .where(SpeechEventRecord.session_id == session_id)
                .order_by(*sort_col)
                .limit(limit)
            )
        ).scalars().all()
    return {
        "sessionId": session_id,
        "events": [
            _serialize_speech_event(
                record,
                chronological_index=(idx + 1) if order == "asc" else max(1, total - idx),
            )
            for idx, record in enumerate(records)
        ],
    }


@app.delete("/api/sessions/{session_id}/events/{event_id}")
async def delete_speech_event(session_id: str, event_id: int) -> dict[str, Any]:
    validate_session_id(session_id)
    async with session_locks[session_id]:
        async with session_factory() as db:
            record = (
                await db.execute(
                    select(SpeechEventRecord).where(
                        SpeechEventRecord.session_id == session_id,
                        SpeechEventRecord.id == event_id,
                    )
                )
            ).scalar_one_or_none()
            if record is None:
                return {"ok": True, "sessionId": session_id, "eventId": event_id, "deleted": True, "duplicate": True}
            fingerprint = _speech_fingerprint(record.intent, record.transcript)
            db.add(SpeechEventTombstone(
                session_id=session_id,
                event_id=event_id,
                fingerprint=fingerprint,
            ))
            await db.delete(record)
            await db.commit()
    await broadcast(
        session_id,
        {
            "type": "speech_event_deleted",
            "sessionId": session_id,
            "eventId": event_id,
        },
    )
    return {"ok": True, "sessionId": session_id, "eventId": event_id, "deleted": True}


@app.post("/api/sessions/{session_id}/state")
async def update_session_state(session_id: str, update: StateUpdate) -> dict[str, Any]:
    validate_session_id(session_id)
    async with session_locks[session_id]:
        async with session_factory() as db:
            current = await read_session(db, session_id)
            current_revision = current["revision"] if current else 0
            if (
                update.baseRevision is not None
                and update.baseRevision < current_revision
                and not update.force
            ):
                return {"ok": False, "conflict": True, "state": current}
            state = await save_session(db, session_id, update.state)
        await broadcast(
            session_id,
            {"type": "state", "sessionId": session_id, "state": state, "source": "http"},
        )
    return {"ok": True, "sessionId": session_id, "state": state}


@app.post("/api/sessions/{session_id}/rundown")
async def import_rundown(session_id: str, rundown: RundownImport) -> dict[str, Any]:
    validate_session_id(session_id)
    async with session_locks[session_id]:
        async with session_factory() as db:
            current_data = await read_session(db, session_id)
            if current_data is None:
                current_data = SessionState().model_dump()
            current_data["editorialStories"] = [story.model_dump() for story in rundown.stories]
            current_data["selectedStory"] = 0
            current_data["pageIndex"] = 0
            current_data["scrollPosition"] = 0.0
            # Um novo espelho arma o acompanhamento automático: a leitura começa
            # pausada e só sai da pausa com uma correspondência contextual forte.
            current_data["paused"] = True
            current_data["operatorOverride"] = False
            state = SessionState.model_validate(current_data)
            saved_state = await save_session(db, session_id, state)
        await broadcast(
            session_id,
            {"type": "state", "sessionId": session_id, "state": saved_state, "source": "rundown-import"},
        )
    alignment_trackers.pop(session_id, None)
    session_engines.pop(session_id, None)
    last_alignment_by_session.pop(session_id, None)
    return {
        "ok": True,
        "sessionId": session_id,
        "storiesImported": len(state.editorialStories),
        "pagesImported": sum(len(story.pages) for story in state.editorialStories),
        "state": saved_state,
    }


@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
    if not SESSION_ID_RE.fullmatch(session_id) or not origin_allowed(websocket):
        await websocket.close(code=1008, reason="Origem ou sessão não permitida.")
        return
    if len(connections[session_id]) >= MAX_CONNECTIONS_PER_SESSION:
        await websocket.close(code=1008, reason="Sessão com número máximo de clientes.")
        return
    await websocket.accept()
    try:
        async with session_factory() as db:
            current_state = await read_session(db, session_id)
        connections[session_id].add(websocket)
        await websocket.send_json(
            {
                "type": "welcome",
                "sessionId": session_id,
                "state": current_state,
                "clients": len(connections[session_id]),
            }
        )
        while True:
            raw_message = await websocket.receive_text()
            if len(raw_message) > MAX_WS_MESSAGE_BYTES:
                await websocket.send_json({"type": "error", "message": "Mensagem muito grande."})
                continue
            try:
                payload = json.loads(raw_message)
                message = ClientMessage.model_validate(payload)
            except (json.JSONDecodeError, ValidationError) as error:
                await websocket.send_json({"type": "error", "message": f"Mensagem inválida: {error}"})
                continue
            if message.type == "ping":
                await websocket.send_json({"type": "pong"})
                continue
            if is_duplicate(session_id, message):
                current = {"revision": 0}
                async with session_factory() as db:
                    current = await read_session(db, session_id)
                await websocket.send_json({"type": "state", "sessionId": session_id, "state": current, "duplicate": True})
                continue
            try:
                async with session_locks[session_id]:
                    async with session_factory() as db:
                        current = await read_session(db, session_id)
                        current_revision = current["revision"] if current else 0
                        if (
                            message.baseRevision is not None
                            and message.baseRevision < current_revision
                            and not message.force
                        ):
                            await websocket.send_json(
                                {
                                    "type": "conflict",
                                    "sessionId": session_id,
                                    "state": current,
                                    "message": "Estado local desatualizado; sincronize antes de editar.",
                                }
                            )
                            continue
                        if message.type == "sync":
                            if message.state is None:
                                raise ValueError("Mensagem sync sem estado.")
                            state = message.state
                            if state.operatorOverride:
                                last_alignment_by_session.pop(session_id, None)
                        else:
                            raw_state = message.state
                            if raw_state is None:
                                raw_state = current or {}
                            state = SessionState.model_validate(raw_state)
                            state = execute_command(state, message.model_dump(exclude_none=True))
                            if message.command == "resume_ai":
                                alignment_trackers[session_id].reset()
                                session_engines[session_id].reset()
                                latest_speech_metrics.pop(session_id, None)
                                last_alignment_by_session.pop(session_id, None)
                            elif message.command in {
                                "take_control", "next", "previous", "select_story", "select_page"
                            }:
                                last_alignment_by_session.pop(session_id, None)
                        saved_state = await save_session(db, session_id, state)
                    outgoing = {
                        "type": "state" if message.type == "sync" else "command",
                        "sessionId": session_id,
                        "state": saved_state,
                        "source": message.clientId,
                        "revision": saved_state["revision"],
                    }
                    if message.type == "command":
                        outgoing["command"] = message.command
                    await broadcast(
                        session_id,
                        outgoing,
                        exclude=websocket if message.type == "sync" else None,
                    )
                    if message.type == "sync":
                        await websocket.send_json(
                            {"type": "ack", "sessionId": session_id, "revision": saved_state["revision"], "messageId": message.messageId}
                        )
            except (ValidationError, ValueError) as exc:
                await websocket.send_json({"type": "error", "message": f"Estado ou comando inválido: {exc}"})
            except Exception:
                logger.exception("Falha ao processar mensagem WebSocket da sessão %s", session_id)
                await websocket.send_json({"type": "error", "message": "Falha ao processar ou persistir a mensagem."})
    except WebSocketDisconnect:
        pass
    except Exception:
        logger.exception("Falha na conexão WebSocket da sessão %s", session_id)
        try:
            await websocket.close(code=1011, reason="Falha interna do servidor.")
        except RuntimeError:
            pass
    finally:
        connections[session_id].discard(websocket)
        if not connections[session_id]:
            connections.pop(session_id, None)
