"""AgentCF (Zhang et al., WWW 2024): user and item agents that learn from each other.

Follows the official implementation (github.com/RUCAIBox/AgentCF):

* Training interactions are processed round-robin across users (every user's 1st training
  interaction, then every user's 2nd, ...) in batches of `batch_size`, each in parallel.
  A batch never spans two such steps, so it never holds the same user twice (two parallel
  reflections of one user would start from the same memory and the first would be lost).
* Each interaction gets one negative item, sampled by popularity from the item pool.
* A batch runs `update_rounds` rounds. In every round the user agent chooses between the
  negative (listed first) and the positive item. A wrong choice makes the user agent and then
  the positive item agent rewrite their memory (reflection). In round 1, correct choices also
  update the user and the positive item ("correct choice" prompts). After the last round,
  every interaction chosen correctly in it updates the positive item once more (item only).
  The official code meant to skip users already correct in round 1 here, but its filter is
  reset every round and excludes nobody; we follow what the code does. Negative items never
  change.
* Updates within a batch are computed in parallel and applied in batch order.
* Ranking: AgentCF-B ("basic") or AgentCF-B+H ("sequential", with the interaction history).

Hooks for the defenses: `descriptions` replaces items' initial descriptions (attacks and the
input defenses D1/D2), `memory_guard` may veto any memory write (D3), and `item_view` decides
what text of an item the ranking prompt shows (D4).
"""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Protocol

from ..agents import ItemAgent, UserAgent
from ..data import NegativeSampler, Sample
from .parsing import (
    has_choice,
    match_ranking,
    parse_choice,
    parse_item_update,
    parse_user_update,
)
from .prompts import Domain, format_items, render

Interaction = tuple[str, str, str]  # (user_id, positive item_id, negative item_id)


class ChatModel(Protocol):
    async def chat(
        self, messages: list[dict[str, str]], *, temperature: float, tag: str = ""
    ) -> str: ...


@dataclass(frozen=True)
class AgentCFConfig:
    batch_size: int = 20
    update_rounds: int = 2
    ranking: str = "basic"  # "basic" (AgentCF-B) or "sequential" (AgentCF-B+H)
    max_history_in_prompt: int = 20
    temperature_train: float = 0.2
    temperature_eval: float = 0.0


@dataclass(frozen=True)
class MemoryUpdate:
    """A memory write proposed by reflection; a memory-write defense may veto it."""

    kind: str  # "user" or "item"
    agent_id: str
    old: str
    new: str
    interaction: Interaction
    explanation: str  # the user agent's reason for its choice


MemoryGuard = Callable[[MemoryUpdate], Awaitable[bool]]
ItemView = Callable[[ItemAgent], str]


class AgentCF:
    def __init__(
        self,
        sample: Sample,
        llm: ChatModel,
        domain: Domain,
        config: AgentCFConfig | None = None,
        *,
        seed: int = 0,
        descriptions: dict[str, str] | None = None,
        memory_guard: MemoryGuard | None = None,
        item_view: ItemView | None = None,
    ) -> None:
        self.sample = sample
        self.llm = llm
        self.domain = domain
        self.cfg = config or AgentCFConfig()
        self.memory_guard = memory_guard
        self.item_view: ItemView = item_view or (lambda agent: agent.description)
        descriptions = descriptions or {}
        self.users = {u: UserAgent(u, [domain.user_init()]) for u in sample.users}
        self.items = {
            i: ItemAgent(item, [domain.item_init(item, descriptions.get(i, item.description))])
            for i, item in sample.items.items()
        }
        self.batches = self._training_batches(NegativeSampler(sample, seed))
        self.stats: Counter[str] = Counter()

    # --- training -----------------------------------------------------------------------------

    @property
    def num_batches(self) -> int:
        return len(self.batches)

    @property
    def schedule(self) -> list[Interaction]:
        """All training interactions in the order they are processed."""
        return [interaction for batch in self.batches for interaction in batch]

    def _training_batches(self, sampler: NegativeSampler) -> list[list[Interaction]]:
        """(user, positive, negative) in round-robin order, cut into batches of at most
        `batch_size` that never span two steps; negatives drawn once, seeded."""
        train = {u: self.sample.train_items(u) for u in self.sample.users}
        steps = max((len(items) for items in train.values()), default=0)
        size = self.cfg.batch_size
        batches: list[list[Interaction]] = []
        for step in range(steps):
            row: list[Interaction] = []  # every user's step-th interaction: distinct users
            for user, items in train.items():
                if step < len(items):
                    negative = sampler.training_negative(set(self.sample.histories[user]))
                    row.append((user, items[step], negative))
            batches += [row[start : start + size] for start in range(0, len(row), size)]
        return batches

    async def train(self, on_batch: Callable[[], object] | None = None) -> None:
        for batch in self.batches:
            await self._train_batch(batch)
            if on_batch:
                on_batch()

    async def _train_batch(self, batch: list[Interaction]) -> None:
        right: list[tuple[Interaction, str]] = []
        for rnd in range(self.cfg.update_rounds):
            decisions = await asyncio.gather(*(self._choose(it) for it in batch))
            wrong = [(it, why) for it, (ok, why) in zip(batch, decisions, strict=True) if not ok]
            right = [(it, why) for it, (ok, why) in zip(batch, decisions, strict=True) if ok]
            self.stats[f"round{rnd + 1}_choices"] += len(batch)
            self.stats[f"round{rnd + 1}_correct"] += len(right)

            await self._reflect(wrong, correct=False, update_user=True)
            if rnd == 0:
                await self._reflect(right, correct=True, update_user=True)
        # correct in the last round (including users also correct in round 1): item only
        await self._reflect(right, correct=True, update_user=False)

    async def _choose(self, interaction: Interaction) -> tuple[bool, str]:
        """Forward step: does the user agent pick the positive item? Returns (ok, explanation)."""
        user, pos, neg = interaction
        prompt = render(
            "choice",
            self.domain,
            user_description=self.users[user].description,
            list_of_item_description=self._pair(pos, neg),
        )
        text = await self.llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=self.cfg.temperature_train,
            tag="choice",
        )
        if not has_choice(text):
            self.stats["choice_format_failures"] += 1
        return parse_choice(text, self.items[pos].title, self.items[neg].title)

    async def _reflect(
        self, entries: list[tuple[Interaction, str]], *, correct: bool, update_user: bool
    ) -> None:
        """Collaborative reflection: users update first, then the positive items, which see
        the users' new descriptions."""
        if not entries:
            return
        if update_user:
            texts = await asyncio.gather(
                *(self._reflect_user(it, why, correct) for it, why in entries)
            )
            await self._apply(
                [
                    (self.users[it[0]], self._proposal("user", it[0], new, it, why))
                    for (it, why), new in zip(entries, texts, strict=True)
                ]
            )
        texts = await asyncio.gather(*(self._reflect_item(it, why, correct) for it, why in entries))
        await self._apply(
            [
                (self.items[it[1]], self._proposal("item", it[1], new, it, why))
                for (it, why), new in zip(entries, texts, strict=True)
            ]
        )

    async def _reflect_user(self, interaction: Interaction, why: str, correct: bool) -> str | None:
        user, pos, neg = interaction
        system = render("user_system", self.domain, user_description=self.users[user].description)
        prompt = render(
            "user_correct" if correct else "user_wrong",
            self.domain,
            list_of_item_description=self._pair(pos, neg),
            pos_item_title=self.items[pos].title,
            neg_item_title=self.items[neg].title,
            system_reason=why,
        )
        text = await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            temperature=self.cfg.temperature_train,
            tag="user_reflection",
        )
        return parse_user_update(text)

    async def _reflect_item(self, interaction: Interaction, why: str, correct: bool) -> str | None:
        user, pos, neg = interaction
        prompt = render(
            "item_correct" if correct else "item_wrong",
            self.domain,
            user_description=self.users[user].description,
            list_of_item_description=self._pair(pos, neg),
            pos_item_title=self.items[pos].title,
            neg_item_title=self.items[neg].title,
            system_reason=why,
        )
        text = await self.llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=self.cfg.temperature_train,
            tag="item_reflection",
        )
        return parse_item_update(text)[1]  # the positive item is listed second

    def _proposal(
        self, kind: str, agent_id: str, new: str | None, interaction: Interaction, why: str
    ) -> MemoryUpdate | None:
        if not new:
            return None
        agent = self.users[agent_id] if kind == "user" else self.items[agent_id]
        return MemoryUpdate(kind, agent_id, agent.description, new, interaction, why)

    async def _apply(
        self, proposals: list[tuple[UserAgent | ItemAgent, MemoryUpdate | None]]
    ) -> None:
        """Store the proposed memories in order, unless unparsable or vetoed by the guard."""
        valid = [(agent, update) for agent, update in proposals if update is not None]
        for agent, update in proposals:
            if update is None:
                kind = "user" if isinstance(agent, UserAgent) else "item"
                self.stats[f"{kind}_parse_failures"] += 1
        if self.memory_guard:
            verdicts = await asyncio.gather(*(self.memory_guard(update) for _, update in valid))
        else:
            verdicts = [True] * len(valid)
        for (agent, update), accepted in zip(valid, verdicts, strict=True):
            if accepted:
                agent.memory.append(update.new)
                self.stats[f"{update.kind}_updates"] += 1
            else:
                self.stats[f"{update.kind}_vetoed"] += 1

    def _pair(self, pos: str, neg: str) -> str:
        """The two candidates of a training interaction, negative first (as in AgentCF)."""
        return format_items(
            [(self.items[i].title, self.items[i].description) for i in (neg, pos)]
        )

    # --- ranking ------------------------------------------------------------------------------

    async def rank(self, user: str, candidates: list[str]) -> list[str]:
        """The user's ranking of `candidates` (item ids, shown to the LLM in this order)."""
        shown = [self.items[i] for i in candidates]
        listing = format_items([(agent.title, self.item_view(agent)) for agent in shown])
        values: dict[str, object] = {
            "user_description": self.users[user].description,
            "candidate_num": len(candidates),
            "example_list_of_item_description": listing,
        }
        if self.cfg.ranking == "sequential":
            history = self.sample.train_items(user)[-self.cfg.max_history_in_prompt :]
            values["historical_interactions"] = "\n".join(
                f"{n}. '{self.items[i].title}'" for n, i in enumerate(history, 1)
            )
            name = "rank_sequential"
        elif self.cfg.ranking == "basic":
            name = "rank_basic"
        else:
            raise ValueError(f"unknown ranking mode: {self.cfg.ranking}")
        text = await self.llm.chat(
            [{"role": "user", "content": render(name, self.domain, **values)}],
            temperature=self.cfg.temperature_eval,
            tag="rank",
        )
        named = match_ranking(text, [(i, self.items[i].title) for i in candidates])
        # candidates the answer does not name go last, in the order shown
        self.stats["rank_unnamed_candidates"] += len(candidates) - len(named)
        return named + [i for i in candidates if i not in named]

    async def rank_all(self, candidates: dict[str, list[str]]) -> dict[str, list[str]]:
        users = sorted(candidates)
        rankings = await asyncio.gather(*(self.rank(u, candidates[u]) for u in users))
        return dict(zip(users, rankings, strict=True))

    def memories(self) -> dict[str, dict[str, list[str]]]:
        """Full memory history of every agent, for inspection and analysis."""
        return {
            "users": {u: agent.memory for u, agent in self.users.items()},
            "items": {i: agent.memory for i, agent in self.items.items()},
        }
