from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class TTSVModel(nn.Module):
    """Frozen causal LM with trainable Test-Time Steering Vectors prepended."""

    def __init__(self, base_model: nn.Module, prefix_length: int = 20):
        super().__init__()
        self.base_model = base_model
        self.prefix_length = prefix_length
        self.hidden_size = int(base_model.config.hidden_size)
        self.config = base_model.config

        for param in self.base_model.parameters():
            param.requires_grad = False

        self.prefix_embeddings = nn.Embedding(prefix_length, self.hidden_size)

    def prepare_inputs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        word_embeddings = self.base_model.get_input_embeddings()(input_ids)
        prefix_tokens = torch.arange(self.prefix_length, device=input_ids.device)
        prefix = self.prefix_embeddings(prefix_tokens).unsqueeze(0).expand(input_ids.size(0), -1, -1)
        prefix = prefix.to(dtype=word_embeddings.dtype)
        inputs_embeds = torch.cat([prefix, word_embeddings], dim=1)
        if attention_mask is not None:
            prefix_mask = torch.ones(prefix.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device)
            attention_mask = torch.cat([prefix_mask, attention_mask], dim=1)
        return inputs_embeds, attention_mask

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        inputs_embeds, attention_mask = self.prepare_inputs(input_ids, attention_mask)
        return self.base_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
        inputs_embeds, attention_mask = self.prepare_inputs(input_ids, attention_mask)
        return self.base_model.generate(inputs_embeds=inputs_embeds, attention_mask=attention_mask, **kwargs)

    def save_prefix(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.prefix_embeddings.state_dict(), path)

    def load_prefix(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu")
        if isinstance(state, dict) and "weight" not in state and "prefix_embeddings.weight" in state:
            state = {"weight": state["prefix_embeddings.weight"]}
        self.prefix_embeddings.load_state_dict(state)


def generated_token_entropy(logits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probs = torch.softmax(logits.float(), dim=-1)
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1)
    masked = entropy * mask
    token_count = mask.sum()
    if token_count.item() == 0:
        return logits.new_tensor(0.0), token_count
    return masked.sum() / token_count, token_count

