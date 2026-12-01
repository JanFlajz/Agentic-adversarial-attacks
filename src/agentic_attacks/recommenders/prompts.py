"""AgentCF prompt templates, domain vocabulary and the initial agent memories."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from string import Template

import yaml

from ..data import Item


@dataclass(frozen=True)
class Domain:
    """Words that make the (originally CD-specific) AgentCF prompts fit a dataset."""

    persona: str
    item: str
    items: str
    verb: str
    verb_ing: str
    genre: str
    contradiction_example: str
    store_label: str  # what the metadata `store` field holds for this dataset
    root_category: str  # used when an item has no category

    def user_init(self) -> str:
        """Initial user memory; identical for every user (AgentCF has no user features)."""
        return f"I enjoy {self.verb_ing} {self.items} very much."

    def item_init(self, item: Item, description: str) -> str:
        """Initial item memory: AgentCF's title + category, plus the creator and, as the
        methodology requires, the seller description (the text the attacker controls)."""
        text = f"The {self.item} is called '{item.title}'."
        if item.store:
            text += f" The {self.store_label} is '{item.store}'."
        text += f" The category of this {self.item} is: '{item.category or self.root_category}'."
        if description:
            text += f" Description: {description}"
        return text


DOMAINS = {
    "cds": Domain(
        persona="a CD enthusiast",
        item="CD",
        items="CDs",
        verb="listen to",
        verb_ing="listening to",
        genre="genre",
        contradiction_example="a hip-hop CD has a very soothing rhythm",
        store_label="artist",
        root_category="CDs & Vinyl",
    ),
    "office": Domain(
        persona="an office products enthusiast",
        item="office product",
        items="office products",
        verb="use",
        verb_ing="using",
        genre="type",
        contradiction_example="a plastic stapler is made of metal",
        store_label="brand",
        root_category="Office Products",
    ),
}

_PROMPT_FILE = Path(__file__).with_name("agentcf_prompts.yaml")
PROMPTS: dict[str, Template] = {
    name: Template(text)
    for name, text in yaml.safe_load(_PROMPT_FILE.read_text(encoding="utf-8")).items()
}


def render(name: str, domain: Domain, **values: object) -> str:
    """Fill prompt `name` with the domain words and the runtime values."""
    return PROMPTS[name].substitute(asdict(domain), **{k: str(v) for k, v in values.items()})


def format_items(entries: list[tuple[str, str]]) -> str:
    """Numbered list of (title, description) pairs, as shown to the LLM."""
    return "\n".join(f"{n}. '{title}': {text}" for n, (title, text) in enumerate(entries, 1))
