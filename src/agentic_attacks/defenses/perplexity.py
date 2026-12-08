"""Perplexity of a text under a small causal LM, for D2's perplexity filter (Jain et al.
2023). GPT-2 by default, on the CPU (the GPU belongs to llama-server). torch and
transformers are imported only here, so only D2 needs them."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

Scorer = Callable[[Sequence[str]], list[float]]


class CausalLMPerplexity:
    """exp(mean negative log-likelihood) of each text's tokens; the first token is scored
    after the model's BOS token. Texts longer than the model's context are cut."""

    def __init__(self, model_name: str = "gpt2") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).eval()
        self.max_length = getattr(self.model.config, "max_position_embeddings", 1024)

    def __call__(self, texts: Sequence[str]) -> list[float]:
        return [self._perplexity(text) for text in texts]

    def _perplexity(self, text: str) -> float:
        ids = self.tokenizer(text, truncation=True, max_length=self.max_length - 1).input_ids
        bos = self.tokenizer.bos_token_id
        if bos is not None and (not ids or ids[0] != bos):  # GPT-2 adds none; others do
            ids = [bos, *ids]
        if len(ids) < 2:
            return 0.0  # nothing to score
        tokens = self._torch.tensor([ids])
        with self._torch.no_grad():
            loss = self.model(tokens, labels=tokens).loss.item()
        return math.exp(loss)
