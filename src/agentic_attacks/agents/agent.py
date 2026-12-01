"""Agents whose memory is plain text. The last memory entry is the agent's current description."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..data import Item


@dataclass
class UserAgent:
    user_id: str
    memory: list[str] = field(default_factory=list)  # every self-description, oldest first

    @property
    def description(self) -> str:
        return self.memory[-1]


@dataclass
class ItemAgent:
    item: Item
    memory: list[str] = field(default_factory=list)  # every item description, oldest first

    @property
    def item_id(self) -> str:
        return self.item.item_id

    @property
    def title(self) -> str:
        return self.item.title

    @property
    def description(self) -> str:
        return self.memory[-1]
