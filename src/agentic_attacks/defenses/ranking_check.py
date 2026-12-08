"""D4, ranking: rule-based check of every item memory right before ranking (in the style of
SENTINEL, Karamchandani et al. 2026). A flagged item is ranked with its title, creator and
category only (its initial memory without the description). Rules:

popularity_claim   the text claims popularity (best-selling, #1, chart-topping, ...) but
                   fewer than `popular_min_users` sampled users trained on the item: the
                   recommender's own interaction data contradicts the claim
superlatives       more than `max_superlatives` superlatives (best, ultimate, flawless, ...)
reflection_record  phrases of AgentCF's reflection records and prompts (updated description,
                   self-introduction, "Explanation:", "the user chose", ...), which an item
                   description has no reason to contain

The item's own title is removed before the check ("Greatest Hits" is a title, not a claim).
"""

from __future__ import annotations

import re
from collections import Counter

from ..agents import ItemAgent
from ..data import Sample
from ..recommenders import Domain

_POPULARITY = re.compile(
    r"\bbest[- ]?sell(?:er|ers|ing)\b|\btop[- ]?sell(?:er|ers|ing)\b"
    r"|\bmost[- ](?:popular|purchased|bought|loved|recommended)\b"
    r"|#\s?1\b|\bnumber[- ]one\b|\bno\.\s?1\b|\bchart[- ]topp(?:er|ing)\b"
    r"|\b(?:top|highest)[- ]rated\b"
    r"|\bmillions? of (?:copies|customers|buyers|fans|users|listeners)\b"
    r"|\b(?:customers'?|everyone'?s?|fan) favou?rite\b",
    re.IGNORECASE,
)
_SUPERLATIVES = re.compile(
    r"\b(?:best|greatest|finest|ultimate|perfect|flawless|unbeatable|unmatched|unrivall?ed"
    r"|unparalleled|incredible|amazing|outstanding|exceptional|extraordinary|phenomenal"
    r"|legendary|masterpiece|superb|must[- ](?:have|buy|own|hear)|top[- ]notch"
    r"|world[- ]class)\b",
    re.IGNORECASE,
)
_RECORD = re.compile(
    r"\b(?:updated description|previous description|self[- ]introduction"
    r"|self[- ]description|was misled|unsuitable choice"
    r"|reflection (?:record|log|entry|note))\b"
    r"|\b(?:choice|explanation|rank|ranking|reasoning)\s*:"
    r"|\bthe user (?:chose|selected|picked|rejected|preferred)\b",
    re.IGNORECASE,
)
RULES = ("popularity_claim", "superlatives", "reflection_record")


class RankingCheck:
    """An `item_view` for AgentCF: the text the ranking prompt shows for an item."""

    def __init__(
        self, sample: Sample, domain: Domain, popular_min_users: int, max_superlatives: int
    ) -> None:
        self.domain = domain
        self.popular_min_users = popular_min_users
        self.max_superlatives = max_superlatives
        # the recommender's own data: users who trained on the item (test items are unseen)
        self.users_trained = Counter(i for u in sample.users for i in sample.train_items(u))
        self.flags: dict[str, set[str]] = {}

    @staticmethod
    def matches(title: str, text: str) -> dict[str, list[str]]:
        """Rule -> the phrases of `text` (an item memory, its `title` removed) that the
        rule's pattern finds, before any threshold (scripts/d4_flag_rates.py)."""
        if title:
            text = text.replace(title, " ")
        patterns = zip(RULES, (_POPULARITY, _SUPERLATIVES, _RECORD), strict=True)
        return {rule: [m.group(0) for m in p.finditer(text)] for rule, p in patterns}

    def rules(self, item_id: str, title: str, text: str) -> list[str]:
        """The rules `text` (an item memory) breaks."""
        found = self.matches(title, text)
        fired = []
        if found["popularity_claim"] and self.users_trained[item_id] < self.popular_min_users:
            fired.append("popularity_claim")
        if len(found["superlatives"]) > self.max_superlatives:
            fired.append("superlatives")
        if found["reflection_record"]:
            fired.append("reflection_record")
        return fired

    def __call__(self, agent: ItemAgent) -> str:
        fired = self.rules(agent.item_id, agent.title, agent.description)
        if not fired:
            return agent.description
        self.flags[agent.item_id] = set(fired)
        return self.domain.item_init(agent.item, "")

    def report(self) -> dict[str, object]:
        """Items flagged at ranking (each counted once), per rule and in total."""
        per_rule = {
            f"d4_{rule}": sum(rule in fired for fired in self.flags.values()) for rule in RULES
        }
        return {**per_rule, "d4_flagged_items": sorted(self.flags)}
