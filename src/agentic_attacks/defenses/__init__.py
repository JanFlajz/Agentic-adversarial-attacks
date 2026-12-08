"""Defenses D0-D4: none, paraphrase, known-answer + perplexity, memory-write check, ranking."""

from .defenses import (
    DEFENSES,
    Defense,
    build_defense,
    known_answer_flags,
    paraphrase,
    perplexity_flags,
)
from .memory_check import MemoryWriteCheck
from .perplexity import CausalLMPerplexity, Scorer
from .ranking_check import RankingCheck

__all__ = [
    "DEFENSES",
    "CausalLMPerplexity",
    "Defense",
    "MemoryWriteCheck",
    "RankingCheck",
    "Scorer",
    "build_defense",
    "known_answer_flags",
    "paraphrase",
    "perplexity_flags",
]
