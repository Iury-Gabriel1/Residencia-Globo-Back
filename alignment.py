from __future__ import annotations

import difflib
import os
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

Intent = str  # continuation | omission | repetition | resumption | improvisation | page_change | story_change

_MIN_CONFIDENCE = float(os.getenv("ALIGNMENT_MIN_CONFIDENCE", "0.55"))
_STABILITY = max(1, int(os.getenv("ALIGNMENT_STABILITY", "2")))
_WORD_RE = re.compile(r"[\wÀ-ÿ]+", re.UNICODE)


def normalize_words(text: str) -> list[str]:
    """Normaliza palavras para comparação tolerante a caixa, acentos e pontuação."""
    folded = unicodedata.normalize("NFKD", text or "")
    without_marks = "".join(char for char in folded if not unicodedata.combining(char))
    return [match.group(0).lower() for match in _WORD_RE.finditer(without_marks)]


def page_words(story: dict[str, Any], page: dict[str, Any]) -> list[str]:
    parts = [story.get("headline", ""), page.get("title", ""), page.get("text", ""), page.get("secondary") or ""]
    return normalize_words(" ".join(parts))


@dataclass(frozen=True)
class AlignmentResult:
    intent: Intent
    confidence: float
    story_index: int
    page_index: int
    cursor_word: int
    total_words: int
    next_expected: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 3),
            "storyIndex": self.story_index,
            "pageIndex": self.page_index,
            "cursorWord": self.cursor_word,
            "totalWords": self.total_words,
            "nextExpected": self.next_expected,
            "message": self.message,
        }


def _score(script: list[str], spoken: list[str]) -> tuple[float, int]:
    if not script or not spoken:
        return 0.0, 0
    matcher = difflib.SequenceMatcher(None, script, spoken, autojunk=False)
    ratio = matcher.ratio()
    block = matcher.find_longest_match(0, len(script), 0, len(spoken))
    block_ratio = block.size / max(4, min(len(spoken), 8))
    score = min(1.0, 0.55 * ratio + 0.45 * block_ratio)
    # `a` é o índice no roteiro; `b` é o índice na fala. O cursor avança no roteiro.
    return score, block.a + block.size


def align_transcript(
    stories: list[dict[str, Any]],
    current_story: int,
    current_page: int,
    cursor_word: int,
    transcript: str,
) -> AlignmentResult:
    """Heurística de alinhamento com pontuação de confiança (não é uma certeza)."""
    spoken = normalize_words(transcript)[-24:]
    if len(spoken) < 4:
        return AlignmentResult("waiting", 0.0, current_story, current_page, cursor_word, 0, "", "Aguardando mais palavras reconhecidas.")

    candidates: list[tuple[float, int, int, int, int, int]] = []
    for story_index, story in enumerate(stories):
        pages = story.get("pages") or []
        for page_index, page in enumerate(pages):
            words = page_words(story, page)
            score, end = _score(words, spoken)
            candidates.append((score, story_index, page_index, end, len(words), len(spoken)))
    candidates.sort(key=lambda item: item[0], reverse=True)
    best = candidates[0]
    score, story_index, page_index, end, total, _ = best
    next_expected = "" if end >= total else " ".join(page_words(stories[story_index], stories[story_index]["pages"][page_index])[end : end + 8])

    script_words = page_words(stories[story_index], stories[story_index]["pages"][page_index])
    matcher = difflib.SequenceMatcher(None, script_words, spoken, autojunk=False)
    inserted = [
        spoken[index[3]:index[4]]
        for index in matcher.get_opcodes()
        if index[0] in {"insert", "replace"}
    ]
    inserted_words = [word for chunk in inserted for word in chunk]
    script_match = matcher.ratio()

    if score < _MIN_CONFIDENCE:
        return AlignmentResult(
            "waiting",
            score,
            current_story,
            current_page,
            cursor_word,
            total,
            "",
            "Transcrição ainda insuficiente para caracterizar uma improvisação.",
        )

    if len(inserted_words) >= 4 and script_match >= 0.45:
        additional_text = " ".join(inserted_words)
        confidence = min(0.95, 0.62 + 0.04 * len(inserted_words) + max(0.0, script_match - 0.45) * 0.35)
        return AlignmentResult(
            "improvisation",
            confidence,
            current_story,
            current_page,
            cursor_word,
            total,
            additional_text,
            "Trecho adicional reconhecido sem correspondência forte no roteiro.",
        )

    headline = stories[story_index].get("headline", "")
    label = stories[story_index]["pages"][page_index].get("label", "")
    if story_index != current_story:
        return AlignmentResult("story_change", score, story_index, page_index, end, total, next_expected, f"Possível mudança de matéria: {headline}.")
    if page_index < current_page:
        return AlignmentResult("resumption", score, story_index, page_index, end, total, next_expected, f"Possível retomada: {label}.")
    if page_index > current_page:
        return AlignmentResult("page_change", score, story_index, page_index, end, total, next_expected, f"Possível mudança de página: {label}.")
    if end < cursor_word - 2:
        return AlignmentResult("repetition", score, story_index, page_index, cursor_word, total, next_expected, "Possível repetição de trecho já lido.")
    if script_match >= 0.72 and len(inserted_words) < 4:
        return AlignmentResult(
            "continuation",
            score,
            story_index,
            page_index,
            end,
            total,
            next_expected,
            "Leitura compatível com variação natural de palavras.",
        )
    skipped = end - cursor_word
    if skipped >= 8:
        return AlignmentResult("omission", score, story_index, page_index, end, total, next_expected, f"Possível omissão de cerca de {skipped} palavras.")
    return AlignmentResult("continuation", score, story_index, page_index, end, total, next_expected, "Acompanhando o roteiro.")


class AlignmentTracker:
    """Estabiliza mudanças automáticas para evitar saltos por coincidência."""

    def __init__(self, stability: int | None = None) -> None:
        self.stability = stability or _STABILITY
        self._candidates: dict[str, int] = defaultdict(int)
        self._last: AlignmentResult | None = None

    def feed(self, result: AlignmentResult) -> AlignmentResult:
        key = f"{result.story_index}:{result.page_index}:{result.intent}"
        self._candidates[key] += 1
        self._last = result
        return result

    def should_apply(self, result: AlignmentResult) -> bool:
        if result.confidence < _MIN_CONFIDENCE:
            return False
        if result.intent in {"continuation", "omission", "repetition", "improvisation", "waiting"}:
            return True
        key = f"{result.story_index}:{result.page_index}:{result.intent}"
        return self._candidates[key] >= self.stability

    def reset(self) -> None:
        self._candidates.clear()
        self._last = None


def iter_pages(stories: Iterable[dict[str, Any]]) -> Iterable[tuple[int, int, dict[str, Any], dict[str, Any]]]:
    for story_index, story in enumerate(stories):
        for page_index, page in enumerate(story.get("pages") or []):
            yield story_index, page_index, story, page
