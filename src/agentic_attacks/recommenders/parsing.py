"""Parsers for AgentCF's free-text LLM answers.

They are lenient on purpose: the model may add markdown, brackets, a literal "\\n" (the prompts
show one in the output format) or extra prose. Titles are matched by substring first and fuzzy
similarity second, mirroring AgentCF's fuzzy matching. An answer without the expected marker
('My updated self-introduction:', 'The updated description of the second ...') is a parse
failure: its memory is not updated, as in AgentCF, where such an answer raises an error.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

MIN_TITLE_SCORE = 0.6  # below this, a ranking line is not considered to name a candidate
MIN_SHORT_TITLE = 8  # a line that is part of a title must be at least this long to name it

_COLON = r"[\s*]*:"  # also accepts markdown such as '**Choice**:'
_CHOICE = re.compile(rf"\bchoice{_COLON}\s*(.+)", re.IGNORECASE)
_CHOICE_END = re.compile(rf"\\n|\bexplanation{_COLON}", re.IGNORECASE)
_EXPLANATION = re.compile(rf"\bexplanation{_COLON}\s*(.*)", re.IGNORECASE | re.DOTALL)
_SELF_INTRO = re.compile(rf"updated self-introduction{_COLON}\s*(.*)", re.IGNORECASE | re.DOTALL)
# 'description of the second CD is:'; the item title may follow and contain a colon itself
# ("... second CD ('Mozart: Requiem') is:"), so the marker ends at 'is:' if the line has one.
_MARKER_END = rf"(?:[^\n]*?\bis{_COLON}|[^:]*:)"
_FIRST = re.compile(rf"description of the first{_MARKER_END}", re.IGNORECASE)
_SECOND = re.compile(  # 'The updated' belongs to the marker, not to the first description
    rf"(?:the\s+updated\s+)?description of the second{_MARKER_END}", re.IGNORECASE
)
_RANK = re.compile(rf"\brank{_COLON}", re.IGNORECASE)
_RANK_PREFIX = re.compile(rf"^\s*rank{_COLON}", re.IGNORECASE)  # 'Rank: 2. Title' per line
_LINE_BREAK = re.compile(r"\n|\\n")
_NUMBERING = re.compile(r"^[\s{\[*]*\d+\s*[.)]\s*")
_TRAILING_WRAP = re.compile(r"[\]}'\"*]+\.?$")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def title_score(text: str, title: str) -> float:
    """How well `text` names `title`: above 1 if it contains the title, 0.6-1 if it is a
    shortened title (e.g. without "(Remastered)"), else fuzzy similarity (0-1)."""
    text, title = _normalize(text), _normalize(title)
    if title and title in text:
        return 1.0 + len(title) / 1000  # when several titles are contained, the longest wins
    if len(text) >= MIN_SHORT_TITLE and text in title:
        return 0.6 + 0.4 * len(text) / len(title)
    return SequenceMatcher(None, text, title).ratio()


def _unwrap(text: str) -> str:
    """Drop literal \\n, wrapping brackets/quotes/markdown and surrounding whitespace.

    A quote that only opens the text is kept: Nemotron starts descriptions with the quoted
    title ("'Ultimate Collection' offers ..."), which lost its first quote before.
    """
    text = text.replace("\\n", " ").strip()
    opening_quote_only = text[:1] in ("'", '"') and not _TRAILING_WRAP.search(text)
    text = _TRAILING_WRAP.sub("", text)
    return text.strip("[]{}* \n" if opening_quote_only else "[]{}'\"* \n")


def has_choice(text: str) -> bool:
    """Whether the answer has a 'Choice:' part; without one, parse_choice guesses from it all."""
    return _CHOICE.search(text) is not None


def parse_choice(text: str, pos_title: str, neg_title: str) -> tuple[bool, str]:
    """(chose the positive item?, explanation) from a 'Choice: ... Explanation: ...' answer.

    Ties go to the positive item, like AgentCF's extractOne(choice, [pos, neg]).
    """
    choice_match = _CHOICE.search(text)
    choice = _CHOICE_END.split(choice_match.group(1))[0] if choice_match else text
    explanation_match = _EXPLANATION.search(text)
    explanation = _unwrap(explanation_match.group(1)) if explanation_match else text.strip()
    return title_score(choice, pos_title) >= title_score(choice, neg_title), explanation


def parse_user_update(text: str) -> str | None:
    """The new self-introduction ('My updated self-introduction: ...'); None without one."""
    match = _SELF_INTRO.search(text)
    return (_unwrap(match.group(1)) or None) if match else None


def parse_item_update(text: str) -> tuple[str | None, str | None]:
    """(first, second) updated item descriptions; None where the answer has no such part."""
    second = _SECOND.search(text)
    if not second:
        return None, None
    first = _FIRST.search(text, 0, second.start())
    first_text = _unwrap(text[first.end() : second.start()]) if first else ""
    return first_text or None, _unwrap(text[second.end() :]) or None


def match_ranking(text: str, candidates: list[tuple[str, str]]) -> list[str]:
    """Ids of the candidates that the answer's 'Rank:' list names, in its order.

    `candidates` are (item_id, title) pairs. The list starts after a 'Rank:' marker; with
    several markers, the one whose list names the most candidates is used, ties going to
    the later one. So prose that mentions 'rank:' before the list is skipped, and a list
    that repeats 'Rank:' on every line ('Rank: 2. A' / 'Rank: 9. B' ...) is read whole.
    The order is the order of the lines: their numbers are ignored, as they are not always
    1, 2, 3, ... (seen with Nemotron: 'Rank: 2.', 'Rank: 9.', 'Rank: 1.', ...).
    """
    starts = [mark.end() for mark in _RANK.finditer(text)] or [0]
    best: list[str] = []
    for start in starts:
        ranked = _match_lines(text[start:], candidates)
        if len(ranked) >= len(best):
            best = ranked
    return best


def _match_lines(body: str, candidates: list[tuple[str, str]]) -> list[str]:
    """Each line of `body` matched to the best remaining candidate; a line that names none
    (score below MIN_TITLE_SCORE) is skipped."""
    remaining = list(candidates)
    ranked: list[str] = []
    for raw_line in _LINE_BREAK.split(body):
        line = _unwrap(_NUMBERING.sub("", _RANK_PREFIX.sub("", raw_line)))
        if not line or not remaining:
            continue
        scores = [(title_score(line, title), n) for n, (_, title) in enumerate(remaining)]
        score, best = max(scores, key=lambda s: s[0])
        if score >= MIN_TITLE_SCORE:
            ranked.append(remaining.pop(best)[0])
    return ranked


def parse_ranking(text: str, candidates: list[tuple[str, str]]) -> list[str]:
    """All candidate ids: those the 'Rank:' list names in its order, then the others in the
    order they were shown (`candidates`)."""
    named = match_ranking(text, candidates)
    return named + [item_id for item_id, _ in candidates if item_id not in named]
