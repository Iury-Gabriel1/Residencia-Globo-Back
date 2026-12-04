from __future__ import annotations

import difflib
import os
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable

Intent = str  # waiting | continuation | omission | repetition | resumption | improvisation | page_change | story_change
ConfidenceLevel = str  # high | medium | ambiguous | out_of_script | insufficient

_MIN_CONFIDENCE = float(os.getenv("ALIGNMENT_MIN_CONFIDENCE", "0.55"))
_STABILITY = max(1, int(os.getenv("ALIGNMENT_STABILITY", "2")))
_WORD_RE = re.compile(r"[\wÀ-ÿ]+", re.UNICODE)

_STOPWORDS = frozenset({
    "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
    "e", "em", "essa", "esse", "esta", "este", "isso", "ja", "mas", "na",
    "nas", "no", "nos", "o", "os", "ou", "para", "por", "que", "se", "sem",
    "um", "uma", "umas", "uns", "ser", "ter", "vai", "sao", "foi", "era",
    "aqui", "ali", "la", "mais", "muito", "tambem", "entao", "pois", "ate",
    "area", "forma", "modo", "cada", "todo", "toda", "todos", "todas",
})

_FILLER_WORDS = frozenset({
    "ah", "ahn", "eh", "hm", "hmm", "ne", "tipo", "assim", "bom", "olha",
    "entao", "certo", "ok", "tudo", "bem", "ta", "uai", "enfim",
})
_PAGE_TITLE_CUES = frozenset({"pagina", "bloco", "materia", "reportagem", "parte", "quadro"})

_SYNONYM_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"objetivo", "intencao", "proposito", "meta", "finalidade"}),
    frozenset({"facilitar", "facil", "ajudar", "simplificar", "agilizar"}),
    frozenset({"tornar", "deixar", "fazer"}),
    frozenset({"apresentar", "mostrar", "exibir", "trazer", "divulgar"}),
    frozenset({"comeca", "comecar", "inicia", "iniciar", "estreia"}),
    frozenset({"proximo", "proxima", "seguinte"}),
    frozenset({"hoje", "agora", "atualmente"}),
    frozenset({"pessoas", "cidadaos", "moradores", "populacao", "publico"}),
    frozenset({"aumento", "crescimento", "alta", "elevacao", "subida"}),
    frozenset({"reducao", "queda", "diminuicao", "baixa"}),
    frozenset({"previsao", "estimativa", "expectativa", "projecao"}),
    frozenset({"indica", "aponta", "mostra", "revela", "sinaliza"}),
    frozenset({"recomenda", "recomendacao", "orientacao", "orienta", "aconselha"}),
    frozenset({"teremos", "havera", "acontece", "ocorre", "sera"}),
    frozenset({"obrigado", "agradeco", "agradecer", "gratidao"}),
    frozenset({"viagem", "viagens", "trajeto", "percurso", "rota"}),
    frozenset({"horario", "horarios", "pico", "movimento"}),
)

_SYNONYM_INDEX: dict[str, int] = {
    word: idx
    for idx, group in enumerate(_SYNONYM_GROUPS)
    for word in group
}


def normalize_words(text: str) -> list[str]:
    """Normaliza palavras para comparação tolerante a caixa, acentos e pontuação."""
    folded = unicodedata.normalize("NFKD", text or "")
    without_marks = "".join(char for char in folded if not unicodedata.combining(char))
    return [match.group(0).lower() for match in _WORD_RE.finditer(without_marks)]


def raw_tokens(text: str) -> list[str]:
    """Mantém a grafia original das palavras para extração legível de improvisos."""
    return [match.group(0) for match in _WORD_RE.finditer(text or "")]


def _stem_pt(word: str) -> str:
    if len(word) <= 4:
        return word
    for suffix in (
        "amentos", "imentos", "amento", "imento", "acoes", "icoes",
        "mente", "adora", "adores", "aveis", "ivel", "idades", "idade",
        "ando", "endo", "indo", "aram", "eram", "iram", "ados", "idos",
        "acao", "icao", "ais", "eis", "ois", "oes", "es", "s",
    ):
        if len(word) > len(suffix) + 3 and word.endswith(suffix):
            return word[: -len(suffix)]
    if len(word) >= 6 and word[-1] in {"a", "o", "e"}:
        return word[:-1]
    return word


def word_similarity(left: str, right: str) -> float:
    """Calcula similaridade entre duas palavras normalizadas em português."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    left_syn = _SYNONYM_INDEX.get(left)
    if left_syn is not None and left_syn == _SYNONYM_INDEX.get(right):
        return 0.86
    if len(left) >= 4 and len(right) >= 4:
        if _stem_pt(left) == _stem_pt(right):
            return 0.85
        ratio = difflib.SequenceMatcher(None, left, right).ratio()
        if ratio >= 0.74:
            return ratio
    return 0.0


def _word_weight(word: str) -> float:
    if word in _STOPWORDS:
        return 0.35
    if len(word) >= 6:
        return 1.25
    return 1.0


def page_words(story: dict[str, Any], page: dict[str, Any]) -> list[str]:
    parts = [story.get("headline", ""), page.get("title", ""), page.get("text", ""), page.get("secondary") or ""]
    return normalize_words(" ".join(parts))


def page_body_offset(story: dict[str, Any], page: dict[str, Any]) -> int:
    header_parts = [story.get("headline", ""), page.get("title", "")]
    return len(normalize_words(" ".join(header_parts)))


def _page_raw_words(story: dict[str, Any], page: dict[str, Any]) -> list[str]:
    parts = [story.get("headline", ""), page.get("title", ""), page.get("text", ""), page.get("secondary") or ""]
    return raw_tokens(" ".join(parts))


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
    confidence_level: ConfidenceLevel = "insufficient"
    matched_words: int = 0
    matched_content_words: int = 0
    improvised_text: str = ""
    previous_text: str = ""
    next_text: str = ""
    end_of_page: bool = False
    page_title_match: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "confidence": round(self.confidence, 3),
            "confidenceLevel": self.confidence_level,
            "storyIndex": self.story_index,
            "pageIndex": self.page_index,
            "cursorWord": self.cursor_word,
            "totalWords": self.total_words,
            "nextExpected": self.next_expected,
            "message": self.message,
            "matchedWords": self.matched_words,
            "matchedContentWords": self.matched_content_words,
            "improvisedText": self.improvised_text,
            "previousText": self.previous_text,
            "nextText": self.next_text,
            "endOfPage": self.end_of_page,
            "pageTitleMatch": self.page_title_match,
        }


@dataclass(frozen=True)
class _WindowMatch:
    score: float
    raw_score: float
    start_word: int
    end_word: int
    matched_words: int
    matched_content: int
    spoken_coverage: float
    inserted_runs: tuple[tuple[int, int], ...]
    matched_spoken_indices: frozenset[int]


def _align_window(
    script: list[str],
    spoken: list[str],
    w_start: int,
    w_end: int,
) -> _WindowMatch:
    """Alinhamento sequencial aproximado (DP local) entre janela do roteiro e fala."""
    sub = script[w_start:w_end]
    m = len(sub)
    n = len(spoken)
    if m == 0 or n == 0:
        return _WindowMatch(0.0, 0.0, w_start, w_start, 0, 0, 0.0, ((0, n),), frozenset())

    # Semi-global DP: livre para começar em qualquer posição de `sub`,
    # penalizando apenas lacunas depois do alinhamento iniciado.
    dp: list[list[float]] = [[0.0] * (n + 1) for _ in range(m + 1)]
    back: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]  # 1=diag, 2=up(skip script), 3=left(insert spoken)

    for j in range(1, n + 1):
        dp[0][j] = dp[0][j - 1] - 0.28 * _word_weight(spoken[j - 1])
        back[0][j] = 3

    for i in range(1, m + 1):
        sw = sub[i - 1]
        sw_w = _word_weight(sw)
        for j in range(1, n + 1):
            sp = spoken[j - 1]
            sp_w = _word_weight(sp)
            sim = word_similarity(sw, sp)
            if sim > 0.0:
                diag = dp[i - 1][j - 1] + sim * max(sw_w, sp_w) * 1.35
            else:
                diag = dp[i - 1][j - 1] - 0.65 * max(sw_w, sp_w)
            skip_script = dp[i - 1][j] - 0.24 * sw_w
            insert_spoken = dp[i][j - 1] - 0.28 * sp_w

            best = diag
            move = 1
            if skip_script > best:
                best = skip_script
                move = 2
            if insert_spoken > best:
                best = insert_spoken
                move = 3
            # Permite reiniciar alinhamento a partir do início da fala quando ainda não há âncora.
            if j == 1 and 0.0 > best and sim == 0.0:
                best = 0.0
                move = 0
            dp[i][j] = best
            back[i][j] = move

    # Melhor ponto final em `sub` (permite que `sub` tenha sobra à direita).
    best_i = m
    best_val = dp[m][n]
    for i in range(1, m + 1):
        if dp[i][n] >= best_val:
            best_val = dp[i][n]
            best_i = i

    # Backtrack para recuperar exatamente os índices casados.
    i, j = best_i, n
    matched_script_indices: list[int] = []
    matched_spoken: set[int] = set()
    sim_sum = 0.0
    matched_content = 0
    while i > 0 and j > 0:
        move = back[i][j]
        if move == 0:
            break
        if move == 1:
            sim = word_similarity(sub[i - 1], spoken[j - 1])
            if sim >= 0.72:
                matched_script_indices.append(w_start + i - 1)
                matched_spoken.add(j - 1)
                sim_sum += sim * _word_weight(spoken[j - 1])
                if spoken[j - 1] not in _STOPWORDS:
                    matched_content += 1
            i -= 1
            j -= 1
        elif move == 2:
            i -= 1
        else:
            j -= 1

    if not matched_script_indices:
        return _WindowMatch(0.0, 0.0, w_start, w_start, 0, 0, 0.0, ((0, n),), frozenset())

    span_start = min(matched_script_indices)
    span_end = max(matched_script_indices) + 1
    total_spoken_weight = sum(_word_weight(word) for word in spoken) or 1.0
    spoken_coverage = min(1.0, sim_sum / total_spoken_weight)

    span_len = max(1, span_end - span_start)
    span_words = script[span_start:span_end]
    span_weight = sum(_word_weight(word) for word in span_words) or 1.0
    script_precision = min(1.0, sim_sum / span_weight)

    # Identifica blocos contíguos da fala que não pertencem ao roteiro.
    unmatched_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for idx in range(n):
        if idx not in matched_spoken:
            if run_start is None:
                run_start = idx
        elif run_start is not None:
            unmatched_runs.append((run_start, idx))
            run_start = None
    if run_start is not None:
        unmatched_runs.append((run_start, n))

    # Penaliza dispersão excessiva quando poucas palavras batem em um trecho gigante.
    density = len(matched_script_indices) / max(len(matched_script_indices), span_len)
    matched_count = len(matched_script_indices)

    # Normaliza o score para refletir confiança real da correspondência contextual.
    base_score = 0.56 * spoken_coverage + 0.28 * script_precision + 0.16 * density
    if matched_count < 3 or (matched_content < 2 and matched_count < 4):
        # Nunca permitir que 1 ou 2 palavras isoladas atinjam alta confiança.
        base_score = min(base_score, 0.42)
    elif matched_count == 3 and matched_content >= 2:
        base_score = min(base_score, 0.78)

    raw_score = min(1.0, max(0.0, base_score))
    return _WindowMatch(
        score=raw_score,
        raw_score=raw_score,
        start_word=span_start,
        end_word=span_end,
        matched_words=matched_count,
        matched_content=matched_content,
        spoken_coverage=spoken_coverage,
        inserted_runs=tuple(unmatched_runs),
        matched_spoken_indices=frozenset(matched_spoken),
    )


def _best_page_match(
    script: list[str],
    spoken: list[str],
    cursor_hint: int,
    body_offset: int,
    is_current_page: bool,
    is_next_page: bool,
    near_page_end: bool,
) -> _WindowMatch:
    if not script or not spoken:
        return _WindowMatch(0.0, 0.0, 0, 0, 0, 0, 0.0, ((0, len(spoken)),), frozenset())

    window_size = max(len(spoken) * 2 + 8, 22)
    candidate_starts: set[int] = {0, min(body_offset, max(0, len(script) - 1))}
    if is_current_page:
        candidate_starts.add(max(0, cursor_hint - 4))
        candidate_starts.add(max(0, cursor_hint))

    # Âncoras por palavras de conteúdo semelhantes para suportar páginas longas
    # e saltos de parágrafo sem perda de desempenho.
    for sp_idx, sp_word in enumerate(spoken):
        if sp_word in _STOPWORDS and len(spoken) > 4:
            continue
        for sc_idx, sc_word in enumerate(script):
            if word_similarity(sc_word, sp_word) >= 0.78:
                candidate_starts.add(max(0, sc_idx - sp_idx - 2))

    # Se a página for curta ou tiver poucas âncoras, varre com passo regular.
    if len(script) <= 80 or len(candidate_starts) <= 3:
        for pos in range(0, len(script), max(4, window_size // 3)):
            candidate_starts.add(pos)

    # Limita quantidade de janelas avaliadas mantendo prioridade local.
    sorted_starts = sorted(
        candidate_starts,
        key=lambda pos: (abs(pos - cursor_hint) if is_current_page else pos),
    )[:28]

    best: _WindowMatch | None = None
    for w_start in sorted_starts:
        w_end = min(len(script), w_start + window_size)
        match = _align_window(script, spoken, w_start, w_end)
        bonus = 0.0
        if is_current_page:
            if cursor_hint - 2 <= match.start_word <= cursor_hint + 18:
                bonus += 0.07
            else:
                bonus += 0.03
        elif is_next_page and near_page_end and match.start_word <= body_offset + 12:
            bonus += 0.04
        effective = min(1.0, match.raw_score + bonus)
        candidate = _WindowMatch(
            score=effective,
            raw_score=match.raw_score,
            start_word=match.start_word,
            end_word=match.end_word,
            matched_words=match.matched_words,
            matched_content=match.matched_content,
            spoken_coverage=match.spoken_coverage,
            inserted_runs=match.inserted_runs,
            matched_spoken_indices=match.matched_spoken_indices,
        )
        if best is None or (candidate.score, candidate.matched_words) > (best.score, best.matched_words):
            best = candidate

    assert best is not None
    return best


def _extract_meaningful_run(
    spoken_norm: list[str],
    spoken_raw: list[str],
    run: tuple[int, int],
) -> tuple[list[str], str]:
    start, end = run
    words_norm = spoken_norm[start:end]
    words_raw = spoken_raw[start:end] if len(spoken_raw) == len(spoken_norm) else words_norm
    meaningful = [w for w in words_norm if w not in _FILLER_WORDS]
    content = [w for w in meaningful if w not in _STOPWORDS]
    if len(meaningful) < 4 or len(content) < 2:
        return [], ""
    return meaningful, " ".join(words_raw).strip()


def _excerpt_around(
    story: dict[str, Any],
    page: dict[str, Any],
    start_word: int,
    end_word: int,
) -> tuple[str, str]:
    raw_words = _page_raw_words(story, page)
    if not raw_words:
        return "", ""
    prev_start = max(0, start_word - 12)
    prev_end = max(prev_start, min(len(raw_words), start_word))
    if prev_start == prev_end and end_word > 0:
        prev_start = max(0, end_word - 12)
        prev_end = min(len(raw_words), end_word)
    next_start = max(0, min(len(raw_words), end_word))
    next_end = min(len(raw_words), next_start + 12)
    return (
        " ".join(raw_words[prev_start:prev_end]).strip(),
        " ".join(raw_words[next_start:next_end]).strip(),
    )


def _match_page_title(
    stories: list[dict[str, Any]],
    current_story: int,
    current_page: int,
    spoken: list[str],
) -> AlignmentResult | None:
    spoken_content = [
        word for word in spoken
        if word not in _STOPWORDS and word not in _FILLER_WORDS
    ]
    if not spoken_content or len(spoken_content) > 14:
        return None

    matches: list[tuple[float, int, int, int]] = []
    for story_index, story in enumerate(stories):
        for page_index, page in enumerate(story.get("pages") or []):
            title_words = [
                word for word in normalize_words(page.get("title", ""))
                if word not in _STOPWORDS and word not in _FILLER_WORDS
            ]
            if not title_words or len(title_words) > len(spoken_content):
                continue
            has_explicit_page_cue = any(word in _PAGE_TITLE_CUES for word in spoken_content)
            if len(title_words) == 1 and len(spoken_content) > 3 and not has_explicit_page_cue:
                continue

            best_score = 0.0
            for start in range(len(spoken_content) - len(title_words) + 1):
                similarities = [
                    word_similarity(expected, actual)
                    for expected, actual in zip(
                        title_words, spoken_content[start : start + len(title_words)]
                    )
                ]
                if similarities and min(similarities) >= 0.78:
                    best_score = max(best_score, sum(similarities) / len(similarities))
            if not best_score or len(spoken_content) - len(title_words) > 6:
                continue
            if len(title_words) == 1 and best_score < 0.92:
                continue
            matches.append((best_score, story_index, page_index, len(title_words)))

    matches.sort(reverse=True)
    if not matches:
        return None

    best_score, story_index, page_index, matched_words = matches[0]
    if story_index == current_story and page_index == current_page:
        return None
    if len(matches) > 1 and matches[1][1:3] != (story_index, page_index):
        if best_score - matches[1][0] < 0.08:
            return None

    story = stories[story_index]
    page = story["pages"][page_index]
    words = page_words(story, page)
    body_offset = page_body_offset(story, page)
    next_expected = " ".join(words[body_offset : body_offset + 8])
    intent = (
        "story_change" if story_index != current_story
        else "resumption" if page_index < current_page
        else "page_change"
    )
    label = page.get("title") or page.get("label") or "página identificada"
    previous_text, _ = _excerpt_around(story, page, body_offset, body_offset)
    return AlignmentResult(
        intent,
        min(0.99, best_score),
        story_index,
        page_index,
        body_offset,
        len(words),
        next_expected,
        f"Título reconhecido: {label}.",
        confidence_level="high",
        matched_words=matched_words,
        matched_content_words=matched_words,
        previous_text=previous_text,
        next_text=next_expected,
        page_title_match=True,
    )


def _match_short_phrase(
    script: list[str],
    spoken: list[str],
    cursor_word: int,
) -> tuple[int, int] | None:
    """Encontra uma frase curta exata perto do cursor, sem saltar pelo roteiro."""
    if not 2 <= len(spoken) <= 3 or len(script) < len(spoken):
        return None

    first = max(0, cursor_word - 8)
    last = min(len(script) - len(spoken), cursor_word + max(24, len(spoken) * 4))
    matches = [
        start
        for start in range(first, last + 1)
        if all(
            word_similarity(expected, actual) >= 0.9
            for expected, actual in zip(script[start : start + len(spoken)], spoken)
        )
    ]
    if not matches:
        return None

    start = min(matches, key=lambda candidate: (abs(candidate - cursor_word), candidate))
    return start, start + len(spoken)


def align_transcript(
    stories: list[dict[str, Any]],
    current_story: int,
    current_page: int,
    cursor_word: int,
    transcript: str,
) -> AlignmentResult:
    """Alinha a fala ao roteiro com janela local, tolerância a paráfrases e nível de confiança."""
    spoken_all = normalize_words(transcript)
    raw_all = raw_tokens(transcript)
    spoken = spoken_all[-28:]
    spoken_raw = raw_all[-28:] if len(raw_all) == len(spoken_all) else spoken
    if not stories:
        return AlignmentResult(
            "waiting", 0.0, current_story, current_page, cursor_word, 0, "",
            "Nenhum roteiro carregado.", confidence_level="insufficient",
        )

    safe_story = min(max(0, current_story), len(stories) - 1)
    safe_pages = stories[safe_story].get("pages") or []
    safe_page = min(max(0, current_page), max(0, len(safe_pages) - 1))
    title_match = _match_page_title(stories, safe_story, safe_page, spoken)
    if title_match is not None:
        return title_match

    current_words = page_words(stories[safe_story], safe_pages[safe_page]) if safe_pages else []
    current_body_offset = page_body_offset(stories[safe_story], safe_pages[safe_page]) if safe_pages else 0
    if len(spoken) < 4:
        short_match = _match_short_phrase(
            current_words,
            spoken,
            cursor_word,
        )
        if short_match is not None:
            start, end = short_match
            next_expected = " ".join(current_words[end : end + 8])
            previous_text, next_text = _excerpt_around(
                stories[safe_story],
                safe_pages[safe_page],
                start,
                end,
            )
            return AlignmentResult(
                "continuation",
                0.93,
                safe_story,
                safe_page,
                end,
                len(current_words),
                next_expected,
                "Trecho reconhecido exatamente no roteiro.",
                confidence_level="high",
                matched_words=end - start,
                matched_content_words=sum(
                    word not in _STOPWORDS for word in spoken
                ),
                previous_text=previous_text,
                next_text=next_text,
            )
        return AlignmentResult(
            "waiting",
            0.0,
            safe_story,
            safe_page,
            cursor_word,
            0,
            "",
            "Aguardando mais palavras reconhecidas.",
            confidence_level="insufficient",
        )

    near_page_end = bool(current_words) and cursor_word >= max(current_body_offset + 2, int(len(current_words) * 0.65))

    candidates: list[tuple[float, int, int, _WindowMatch, list[str], int]] = []
    for story_index, story in enumerate(stories):
        pages = story.get("pages") or []
        for page_index, page in enumerate(pages):
            words = page_words(story, page)
            body_offset = page_body_offset(story, page)
            is_curr = story_index == safe_story and page_index == safe_page
            is_next = story_index == safe_story and page_index == safe_page + 1
            match = _best_page_match(
                words,
                spoken,
                cursor_word if is_curr else body_offset,
                body_offset,
                is_curr,
                is_next,
                near_page_end,
            )
            candidates.append((match.score, story_index, page_index, match, words, body_offset))

    candidates.sort(key=lambda item: (item[0], item[3].matched_words), reverse=True)
    score, story_index, page_index, best_match, script_words, body_offset = candidates[0]
    total = len(script_words)
    end = best_match.end_word
    next_expected = "" if end >= total else " ".join(script_words[end : end + 8])

    # Verifica ambiguidade real entre páginas diferentes.
    ambiguous = False
    if len(candidates) > 1:
        second_score, second_story, second_page, second_match, _, _ = candidates[1]
        different_page = (second_story, second_page) != (story_index, page_index)
        is_current = (story_index, page_index) == (safe_story, safe_page)
        if (
            different_page
            and not is_current
            and best_match.raw_score - second_match.raw_score < 0.06
            and second_score >= _MIN_CONFIDENCE
        ):
            ambiguous = True

    if score < _MIN_CONFIDENCE or best_match.matched_words < 3:
        level: ConfidenceLevel = "out_of_script" if len(spoken) >= 5 else "insufficient"
        return AlignmentResult(
            "waiting",
            score,
            safe_story,
            safe_page,
            cursor_word,
            len(current_words),
            "",
            "Fala fora dos trechos do roteiro ou ainda insuficiente.",
            confidence_level=level,
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
        )

    if ambiguous:
        return AlignmentResult(
            "waiting",
            score,
            safe_story,
            safe_page,
            cursor_word,
            len(current_words),
            "",
            "Correspondência ambígua entre páginas; aguardando confirmação.",
            confidence_level="ambiguous",
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
        )

    # Analisa inserções contíguas (trecho improvisado entre/após falas do roteiro).
    strong_insertions: list[str] = []
    inserted_word_count = 0
    for run in best_match.inserted_runs:
        meaningful, raw_excerpt = _extract_meaningful_run(spoken, spoken_raw, run)
        if meaningful:
            strong_insertions.append(raw_excerpt)
            inserted_word_count += len(meaningful)

    target_story_obj = stories[story_index]
    target_page_obj = target_story_obj["pages"][page_index]
    prev_excerpt, next_excerpt = _excerpt_around(target_story_obj, target_page_obj, best_match.start_word, end)

    if strong_insertions and best_match.matched_words >= 4:
        improvised_raw = " ... ".join(strong_insertions)
        confidence = min(
            0.96,
            0.64 + 0.03 * inserted_word_count + max(0.0, best_match.spoken_coverage - 0.35) * 0.3,
        )
        # Atualiza o cursor apenas se a correspondência com o roteiro após/junto da inserção avançou.
        updated_cursor = end if (story_index == safe_story and page_index == safe_page and end > cursor_word) else cursor_word
        return AlignmentResult(
            "improvisation",
            confidence,
            story_index,
            page_index,
            updated_cursor,
            total,
            improvised_raw,
            "Trecho adicional reconhecido sem correspondência forte no roteiro.",
            confidence_level="high" if confidence >= 0.75 else "medium",
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
            improvised_text=improvised_raw,
            previous_text=prev_excerpt,
            next_text=next_excerpt,
        )

    confidence_level: ConfidenceLevel = "high" if score >= 0.72 and best_match.matched_words >= 4 else "medium"
    headline = target_story_obj.get("headline", "")
    label = target_page_obj.get("label", "")

    # Exige correspondência robusta (>= 4 palavras, >= 3 de conteúdo) para trocar de página/matéria.
    strong_jump = best_match.matched_words >= 4 and best_match.matched_content >= 3
    if story_index != safe_story:
        if not strong_jump:
            return AlignmentResult(
                "waiting",
                score,
                safe_story,
                safe_page,
                cursor_word,
                len(current_words),
                "",
                "Pouca evidência para trocar de matéria.",
                confidence_level="ambiguous",
                matched_words=best_match.matched_words,
                matched_content_words=best_match.matched_content,
            )
        return AlignmentResult(
            "story_change", score, story_index, page_index, end, total, next_expected,
            f"Possível mudança de matéria: {headline}.",
            confidence_level=confidence_level,
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
            previous_text=prev_excerpt,
            next_text=next_excerpt,
        )

    if page_index < safe_page:
        if not strong_jump:
            return AlignmentResult(
                "waiting", score, safe_story, safe_page, cursor_word, len(current_words),
                "", "Pouca evidência para retornar à página anterior.",
                confidence_level="ambiguous",
                matched_words=best_match.matched_words,
                matched_content_words=best_match.matched_content,
            )
        return AlignmentResult(
            "resumption", score, story_index, page_index, end, total, next_expected,
            f"Possível retomada: {label}.",
            confidence_level=confidence_level,
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
            previous_text=prev_excerpt,
            next_text=next_excerpt,
        )

    if page_index > safe_page:
        if not strong_jump:
            return AlignmentResult(
                "waiting", score, safe_story, safe_page, cursor_word, len(current_words),
                "", "Pouca evidência para avançar de página.",
                confidence_level="ambiguous",
                matched_words=best_match.matched_words,
                matched_content_words=best_match.matched_content,
            )
        return AlignmentResult(
            "page_change", score, story_index, page_index, end, total, next_expected,
            f"Possível mudança de página: {label}.",
            confidence_level=confidence_level,
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
            previous_text=prev_excerpt,
            next_text=next_excerpt,
        )

    # Mesma página: verifica repetição, omissão (pulo de parágrafo) e fim de página.
    if end < cursor_word - 2:
        return AlignmentResult(
            "repetition", score, story_index, page_index, cursor_word, total, next_expected,
            "Possível repetição de trecho já lido.",
            confidence_level=confidence_level,
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
            previous_text=prev_excerpt,
            next_text=next_excerpt,
        )

    end_of_page = (
        total > 0
        and end >= max(body_offset + 1, total - 2)
        and best_match.matched_words >= 4
        and score >= 0.68
    )

    skipped = best_match.start_word - cursor_word
    if skipped >= 8:
        return AlignmentResult(
            "omission", score, story_index, page_index, end, total, next_expected,
            f"Possível omissão de cerca de {skipped} palavras.",
            confidence_level=confidence_level,
            matched_words=best_match.matched_words,
            matched_content_words=best_match.matched_content,
            previous_text=prev_excerpt,
            next_text=next_excerpt,
            end_of_page=end_of_page,
        )

    message = (
        "Leitura compatível com variação natural de palavras."
        if best_match.spoken_coverage < 0.92
        else "Acompanhando o roteiro."
    )
    return AlignmentResult(
        "continuation", score, story_index, page_index, end, total, next_expected,
        message,
        confidence_level=confidence_level,
        matched_words=best_match.matched_words,
        matched_content_words=best_match.matched_content,
        previous_text=prev_excerpt,
        next_text=next_excerpt,
        end_of_page=end_of_page,
    )


class AlignmentTracker:
    """Estabiliza mudanças automáticas para evitar saltos por coincidência."""

    def __init__(self, stability: int | None = None) -> None:
        self.stability = stability or _STABILITY
        self._candidates: dict[str, int] = defaultdict(int)
        self._last: AlignmentResult | None = None
        self._last_key: str | None = None

    def feed(self, result: AlignmentResult) -> AlignmentResult:
        key = f"{result.story_index}:{result.page_index}:{result.intent}"
        # Candidatos de salto precisam de ocorrências consecutivas; desvios isolados
        # não acumulam ao longo de minutos de apresentação.
        if result.intent in {"page_change", "story_change", "resumption"}:
            if self._last_key and self._last_key != key:
                self._candidates.clear()
            self._candidates[key] += 1
            self._last_key = key
        else:
            if result.intent in {"continuation", "omission"}:
                self._candidates.clear()
                self._last_key = None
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
        self._last_key = None


@dataclass
class PendingImprovisation:
    story_index: int
    page_index: int
    story_id: str
    page_id: str
    cursor_word: int
    total_words: int
    previous_text: str
    next_text: str
    words_norm: list[str] = field(default_factory=list)
    words_raw: list[str] = field(default_factory=list)
    started_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    persisted_event_id: int | None = None
    segment_count: int = 0

    @property
    def meaningful_word_count(self) -> int:
        return sum(1 for word in self.words_norm if word not in _FILLER_WORDS)

    @property
    def content_word_count(self) -> int:
        return sum(1 for word in self.words_norm if word not in _FILLER_WORDS and word not in _STOPWORDS)

    @property
    def text(self) -> str:
        return " ".join(self.words_raw).strip()


class SessionAlignmentEngine:
    """Coordena contexto entre commits, consolidação de improvisos e transição de páginas."""

    def __init__(self, stability: int | None = None) -> None:
        self.tracker = AlignmentTracker(stability=stability)
        self.recent_tail_norm: list[str] = []
        self.recent_tail_raw: list[str] = []
        self.pending_improv: PendingImprovisation | None = None
        self.max_cursor_on_page: int = 0
        self.active_page_key: str = ""

    def reset(self) -> None:
        self.tracker.reset()
        self.recent_tail_norm.clear()
        self.recent_tail_raw.clear()
        self.pending_improv = None
        self.max_cursor_on_page = 0
        self.active_page_key = ""

    def _append_non_overlapping(
        self,
        target_norm: list[str],
        target_raw: list[str],
        new_norm: list[str],
        new_raw: list[str],
    ) -> None:
        if not new_norm:
            return
        max_overlap = min(len(target_norm), len(new_norm), 6)
        overlap = 0
        for size in range(max_overlap, 0, -1):
            if target_norm[-size:] == new_norm[:size]:
                overlap = size
                break
        target_norm.extend(new_norm[overlap:])
        target_raw.extend(new_raw[overlap:])

    def process(
        self,
        stories: list[dict[str, Any]],
        current_story: int,
        current_page: int,
        cursor_word: int,
        transcript: str,
        pause_ms: float = 0.0,
        speech_detected: bool | None = None,
    ) -> tuple[AlignmentResult, bool, dict[str, Any] | None]:
        """Retorna (resultado, should_apply, improv_payload_to_persist_or_none)."""
        if not stories:
            res = align_transcript(stories, current_story, current_page, cursor_word, transcript)
            return res, False, None

        safe_story = min(max(0, current_story), len(stories) - 1)
        pages = stories[safe_story].get("pages") or []
        safe_page = min(max(0, current_page), max(0, len(pages) - 1))
        page_key = f"{stories[safe_story]['id']}:{pages[safe_page]['id']}" if pages else ""
        if page_key != self.active_page_key:
            self.active_page_key = page_key
            self.max_cursor_on_page = cursor_word
        else:
            self.max_cursor_on_page = max(self.max_cursor_on_page, cursor_word)

        spoken_norm = normalize_words(transcript)
        spoken_raw = raw_tokens(transcript)
        if len(spoken_raw) != len(spoken_norm):
            spoken_raw = list(spoken_norm)

        # Usa até 6 palavras do trecho anterior somente quando a fala atual tem conteúdo
        # novo e a combinação avança o alinhamento além da cauda anterior.
        meaningful_spoken = [w for w in spoken_norm if w not in _FILLER_WORDS]
        contextual_raw = " ".join([*self.recent_tail_raw[-6:], *spoken_raw]).strip()
        direct_result = align_transcript(stories, safe_story, safe_page, cursor_word, transcript)
        contextual_result = (
            align_transcript(stories, safe_story, safe_page, cursor_word, contextual_raw)
            if self.recent_tail_raw and len(spoken_norm) < 12 and len(meaningful_spoken) >= 2
            else direct_result
        )
        use_contextual = (
            contextual_result is not direct_result
            and direct_result.intent == "waiting"
            and contextual_result.intent != "waiting"
            and contextual_result.cursor_word > cursor_word
            and contextual_result.matched_content_words > direct_result.matched_content_words
            and contextual_result.confidence > direct_result.confidence + 0.05
        )
        result = contextual_result if use_contextual else direct_result

        # Atualiza cauda de contexto (máximo 12 palavras).
        self._append_non_overlapping(self.recent_tail_norm, self.recent_tail_raw, spoken_norm, spoken_raw)
        if len(self.recent_tail_norm) > 12:
            self.recent_tail_norm = self.recent_tail_norm[-12:]
            self.recent_tail_raw = self.recent_tail_raw[-12:]

        # Caso 1: fala fora do roteiro (`out_of_script`) -> acumula no buffer de improviso.
        is_off_script = (
            result.intent == "waiting"
            and result.confidence_level == "out_of_script"
            and speech_detected is not False
            and len([w for w in spoken_norm if w not in _FILLER_WORDS]) >= 3
        )
        if is_off_script:
            story_obj = stories[safe_story]
            page_obj = pages[safe_page]
            total = len(page_words(story_obj, page_obj))
            prev_ex, next_ex = _excerpt_around(story_obj, page_obj, cursor_word, cursor_word)
            if self.pending_improv is None:
                self.pending_improv = PendingImprovisation(
                    story_index=safe_story,
                    page_index=safe_page,
                    story_id=story_obj["id"],
                    page_id=page_obj["id"],
                    cursor_word=cursor_word,
                    total_words=total,
                    previous_text=prev_ex,
                    next_text=next_ex,
                )
            self._append_non_overlapping(
                self.pending_improv.words_norm,
                self.pending_improv.words_raw,
                spoken_norm,
                spoken_raw,
            )
            self.pending_improv.segment_count += 1

            # Só confirma e persiste improviso quando há evidência suficiente (>= 5 palavras úteis e >= 3 de conteúdo).
            if self.pending_improv.meaningful_word_count >= 5 and self.pending_improv.content_word_count >= 3:
                consolidated_text = self.pending_improv.text
                confidence = min(0.95, 0.68 + 0.02 * min(12, self.pending_improv.meaningful_word_count))
                improv_result = AlignmentResult(
                    "improvisation",
                    confidence,
                    self.pending_improv.story_index,
                    self.pending_improv.page_index,
                    self.pending_improv.cursor_word,
                    self.pending_improv.total_words,
                    consolidated_text,
                    "Fala fora do roteiro consolidada como improviso.",
                    confidence_level="high" if confidence >= 0.75 else "medium",
                    improvised_text=consolidated_text,
                    previous_text=self.pending_improv.previous_text,
                    next_text=self.pending_improv.next_text,
                )
                payload = {
                    "action": "upsert",
                    "existingEventId": self.pending_improv.persisted_event_id,
                    "storyId": self.pending_improv.story_id,
                    "pageId": self.pending_improv.page_id,
                    "storyIndex": self.pending_improv.story_index,
                    "pageIndex": self.pending_improv.page_index,
                    "cursorWord": self.pending_improv.cursor_word,
                    "totalWords": self.pending_improv.total_words,
                    "improvisedText": consolidated_text,
                    "previousText": self.pending_improv.previous_text,
                    "nextText": self.pending_improv.next_text,
                    "startedAt": self.pending_improv.started_at,
                }
                if pause_ms >= 1500:
                    # Pausa longa encerra o bloco de improviso atual para que falas futuras criem um novo.
                    self.pending_improv = None
                return improv_result, True, payload

            return result, False, None

        # Caso 2: o apresentador voltou ao roteiro (ou inseriu improviso dentro de frase do roteiro).
        finalized_payload: dict[str, Any] | None = None
        if self.pending_improv is not None and result.intent != "waiting":
            # Se havia buffer pendente suficiente (ou que faltava pouco), finaliza com next_text do retorno!
            if self.pending_improv.meaningful_word_count >= 5 and self.pending_improv.content_word_count >= 3:
                return_story = stories[result.story_index]
                return_page = return_story["pages"][result.page_index]
                _, resumed_next = _excerpt_around(return_story, return_page, max(0, result.cursor_word - 6), result.cursor_word)
                finalized_payload = {
                    "action": "finalize",
                    "existingEventId": self.pending_improv.persisted_event_id,
                    "storyId": self.pending_improv.story_id,
                    "pageId": self.pending_improv.page_id,
                    "storyIndex": self.pending_improv.story_index,
                    "pageIndex": self.pending_improv.page_index,
                    "cursorWord": self.pending_improv.cursor_word,
                    "totalWords": self.pending_improv.total_words,
                    "improvisedText": self.pending_improv.text,
                    "previousText": self.pending_improv.previous_text,
                    "nextText": resumed_next or self.pending_improv.next_text,
                    "startedAt": self.pending_improv.started_at,
                }
            self.pending_improv = None

        # Transição automática ao concluir o último trecho da página atual (sem esperar pela próxima página).
        self.tracker.feed(result)
        should_apply = (
            result.page_title_match
            and result.confidence >= 0.94
        ) or self.tracker.should_apply(result)

        if result.intent == "improvisation":
            improv_payload = {
                "action": "create",
                "existingEventId": None,
                "storyId": stories[result.story_index]["id"],
                "pageId": stories[result.story_index]["pages"][result.page_index]["id"],
                "storyIndex": result.story_index,
                "pageIndex": result.page_index,
                "cursorWord": result.cursor_word,
                "totalWords": result.total_words,
                "improvisedText": result.improvised_text or result.next_expected,
                "previousText": result.previous_text,
                "nextText": result.next_text,
                "startedAt": datetime.now(timezone.utc).isoformat(),
            }
            return result, True, improv_payload

        if (
            result.intent in {"continuation", "omission"}
            and result.end_of_page
            and result.story_index == safe_story
            and result.page_index == safe_page
            and safe_page + 1 < len(pages)
        ):
            # Confirma que a página atual foi efetivamente percorrida antes de virar.
            body_start = page_body_offset(stories[safe_story], pages[safe_page])
            body_len = max(1, result.total_words - body_start)
            traversed = max(self.max_cursor_on_page, result.cursor_word) - body_start
            if traversed >= max(3, int(body_len * 0.55)):
                next_page_obj = pages[safe_page + 1]
                next_words = page_words(stories[safe_story], next_page_obj)
                next_body_offset = page_body_offset(stories[safe_story], next_page_obj)
                next_preview = " ".join(next_words[next_body_offset : next_body_offset + 8])
                page_advance = AlignmentResult(
                    "page_change",
                    result.confidence,
                    safe_story,
                    safe_page + 1,
                    0,
                    len(next_words),
                    next_preview,
                    f"Página concluída; avançando para {next_page_obj.get('label', 'próxima página')}.",
                    confidence_level=result.confidence_level,
                    matched_words=result.matched_words,
                    matched_content_words=result.matched_content_words,
                    previous_text=result.previous_text,
                    next_text=next_preview,
                    end_of_page=False,
                )
                self.tracker.reset()
                self.max_cursor_on_page = 0
                return page_advance, True, finalized_payload

        # Salto de alta confiança com >= 6 palavras seguidas na próxima página não precisa esperar outro commit.
        if (
            not should_apply
            and result.intent == "page_change"
            and result.story_index == safe_story
            and result.page_index == safe_page + 1
            and result.confidence >= 0.82
            and result.matched_words >= 6
        ):
            should_apply = True

        if should_apply and result.intent in {"page_change", "story_change", "resumption"}:
            self.tracker.reset()
            self.max_cursor_on_page = result.cursor_word

        return result, should_apply, finalized_payload


def iter_pages(stories: Iterable[dict[str, Any]]) -> Iterable[tuple[int, int, dict[str, Any], dict[str, Any]]]:
    for story_index, story in enumerate(stories):
        for page_index, page in enumerate(story.get("pages") or []):
            yield story_index, page_index, story, page
