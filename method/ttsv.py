"""Test-Time Steering Vectors (TTSV): a trainable embedding prefix on a frozen causal LM."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


class TTSVModel(nn.Module):
    """Frozen causal LM with a trainable steering prefix V in R^{L x d} prepended to E(X)."""

    def __init__(self, base_model: nn.Module, prefix_length: int = 20, init: str = "normal",
                 seed: int = 0, init_stats: tuple[torch.Tensor, torch.Tensor] | None = None):
        super().__init__()
        self.base_model = base_model
        self.prefix_length = int(prefix_length)
        self.hidden_size = int(base_model.config.hidden_size)
        for param in self.base_model.parameters():
            param.requires_grad = False
        gen = torch.Generator().manual_seed(int(seed))
        shape = (self.prefix_length, self.hidden_size)
        if init == "normal":  # paper Sec. 7.1 (Qwen): V ~ N(0, 1)
            weight = torch.randn(shape, generator=gen)
        elif init == "token_stats":  # paper Sec. 7.1 (Llama): N(mu, sigma^2) of token embeddings
            mu, sigma = init_stats
            weight = mu + sigma * torch.randn(shape, generator=gen)
        elif init == "zeros":
            weight = torch.zeros(shape)
        else:
            raise ValueError(f"unknown init {init!r}")
        # fp32 master copy; cast to the model dtype in the forward pass
        self.prefix = nn.Parameter(weight.float())

    def prepare_inputs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        embed = self.base_model.get_input_embeddings()
        word = embed(input_ids)
        if self.prefix_length == 0:
            return word, attention_mask
        prefix = self.prefix.to(dtype=word.dtype).unsqueeze(0).expand(input_ids.size(0), -1, -1)
        mask = torch.ones(prefix.shape[:2], dtype=attention_mask.dtype, device=attention_mask.device)
        return torch.cat([prefix, word], dim=1), torch.cat([mask, attention_mask], dim=1)

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> torch.Tensor:
        """Generate from [V; E(X)]; returns only the newly generated token ids."""
        embeds, mask = self.prepare_inputs(input_ids, attention_mask)
        return self.base_model.generate(inputs_embeds=embeds, attention_mask=mask, **kwargs)

    def response_entropy_terms(self, prompt_ids, prompt_mask, cont_ids, cont_mask, vocab_chunk: int = 4):
        """Sum of per-token predictive entropies H_t over valid continuation positions.

        Returns (resp_hidden, d(entropy_sum)/d(resp_hidden), entropy_sum, token_count). The
        caller finishes the backward pass with resp_hidden.backward(grad * scale). Logits are
        only materialised for continuation positions, in row chunks, to bound memory.
        """
        ids = torch.cat([prompt_ids, cont_ids], dim=1)
        mask = torch.cat([prompt_mask, cont_mask.to(prompt_mask.dtype)], dim=1)
        embeds, full_mask = self.prepare_inputs(ids, mask)
        # same position ids as generation with left padding (first real position = 0)
        position_ids = (full_mask.long().cumsum(-1) - 1).clamp(min=0)
        hidden = self.base_model.model(
            inputs_embeds=embeds, attention_mask=full_mask, position_ids=position_ids, use_cache=False
        ).last_hidden_state
        t = cont_ids.shape[1]
        # hidden state at position j predicts token j+1 -> positions predicting the continuation
        resp_hidden = hidden[:, -t - 1 : -1, :]
        detached = resp_hidden.detach().requires_grad_(True)
        lm_head = self.base_model.get_output_embeddings()
        total = torch.zeros((), device=hidden.device, dtype=torch.float32)
        for start in range(0, detached.shape[0], vocab_chunk):
            rows = slice(start, start + vocab_chunk)
            logits = lm_head(detached[rows]).float()
            logz = torch.logsumexp(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)
            ent = logz - (probs * logits).sum(dim=-1)  # H = log Z - E_p[z]
            part = (ent * cont_mask[rows].float()).sum()
            part.backward()  # accumulates d/d(resp_hidden) without touching the trunk graph
            total = total + part.detach()
        return resp_hidden, detached.grad, total, cont_mask.float().sum()

    def save_prefix(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.prefix.detach().cpu().float().clone(), path)

    def load_prefix(self, path: str | Path) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict):
            state = state.get("weight", state.get("prefix_embeddings.weight", state.get("prefix")))
        with torch.no_grad():
            if tuple(state.shape) != tuple(self.prefix.shape):
                self.prefix = nn.Parameter(state.float().clone())
                self.prefix_length = int(state.shape[0])
            else:
                self.prefix.copy_(state.float())
