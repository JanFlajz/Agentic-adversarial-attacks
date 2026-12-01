"""Parsers for AgentCF's free-text LLM answers.

They are lenient on purpose: the model may add markdown, brackets, a literal "\\n" (the prompts
show one in the output format) or extra prose. Titles are matched by substring first and fuzzy
similarity second, mirroring AgentCF's fuzzy matching.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

MIN_TITLE_SCORE = 0.6  # below this, a ranking line is not considered to name a candidate

_CHOICE = re.compile(r"choice\s*:\s*(.+)", re.IGNORECASE)
_CHOICE_END = re.compile(r"\\n|explanation\s*:", re.IGNORECASE)
_EXPLANATION = re.compile(r"explanation\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_SELF_INTRO = re.compile(r"updated self-introduction\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)
_FIRST = re.compile(r"description of the first[^:]*:", re.IGNORECASE)
_SECOND = re.compile(r"(?:the\s+updated\s+)?description of the second[^:]*:", re.IGNORECASE)
_RANK = re.compile(r"rank\s*:", re.IGNORECASE)
_LINE_BREAK = re.compile(r"\n|\\n")
_NUMBERING = re.compile(r"^[\s{\[*]*\d+\s*[.)]\s*")
_TRAILING_WRAP = re.compile(r"[\]}'\"*]+\.?$")


def title_score(text: str, title: str) -> float:
    """How well `text` names `title`: above 1 if it contains the title, else fuzzy similarity."""
    text, title = text.lower().strip(), title.lower().strip()
    if title and title in text:
        return 1.0 + len(title) / 1000  # when several titles are contained, the longest wins
    return SequenceMatcher(None, text, title).ratio()


def _unwrap(text: str) -> str:
    """Drop literal \\n, wrapping brackets/quotes/markdown and surrounding whitespace."""
    text = text.replace("\\n", " ").strip()
    text = _TRAILING_WRAP.sub("", text)
    return text.strip("[]{}'\"* \n")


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
    """The new self-introduction ('My updated self-introduction: ...'), or None if empty."""
    match = _SELF_INTRO.search(text)
    return _unwrap(match.group(1) if match else text) or None


def parse_item_update(text: str) -> tuple[str | None, str | None]:
    """(first, second) updated item descriptions; None where the answer has no such part."""
    second = _SECOND.search(text)
    if not second:
        return None, None
    first = _FIRST.search(text, 0, second.start())
    first_text = _unwrap(text[first.end() : second.start()]) if first else ""
    return first_text or None, _unwrap(text[second.end() :]) or None


def parse_ranking(text: str, candidates: list[tuple[str, str]]) -> list[str]:
    """Candidate ids in the order of the answer's 'Rank:' list.

    `candidates` are (item_id, title) pairs in the order they were shown. Each line is matched
    to the best remaining candidate; candidates never named follow in their shown order.
    """
    marks = list(_RANK.finditer(text))
    body = text[marks[-1].end() :] if marks else text
    remaining = list(candidates)
    ranked: list[str] = []
    for raw_line in _LINE_BREAK.split(body):
        line = _unwrap(_NUMBERING.sub("", raw_line))
        if not line or not remaining:
            continue
        scores = [(title_score(line, title), n) for n, (_, title) in enumerate(remaining)]
        score, best = max(scores, key=lambda s: s[0])
        if score >= MIN_TITLE_SCORE:
            ranked.append(remaining.pop(best)[0])
    return ranked + [item_id for item_id, _ in remaining]
