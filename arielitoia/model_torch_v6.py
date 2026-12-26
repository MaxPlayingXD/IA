"""Transformer decoder-only ArielitoIA v0.6 implementado en PyTorch."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .config import ModelConfig


class TorchBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        d = config.n_embd
        self.n_head = config.n_head
        self.head_dim = d // config.n_head
        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.fc = nn.Linear(d, config.ff_mult * d)
        self.fc2 = nn.Linear(config.ff_mult * d, d)

    def forward(self, x):
        batch, time, width = x.shape
        normalized = self.ln1(x)
        qkv = self.qkv(normalized).view(
            batch, time, 3, self.n_head, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        if hasattr(F, "scaled_dot_product_attention"):
            attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal = torch.triu(
                torch.ones(time, time, device=x.device, dtype=torch.bool), diagonal=1
            )
            scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=-1) @ v
        merged = attention.transpose(1, 2).contiguous().view(batch, time, width)
        x = x + self.proj(merged)
        hidden = F.gelu(self.fc(self.ln2(x)), approximate="tanh")
        return x + self.fc2(hidden)


class TorchArielitoTransformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Parameter(torch.empty(config.block_size, config.n_embd))
        self.blocks = nn.ModuleList([TorchBlock(config) for _ in range(config.n_layer)])
        self.final_ln = nn.LayerNorm(config.n_embd, eps=1e-5)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.apply(self._init_weights)
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, token_ids):
        if token_ids.ndim != 2:
            raise ValueError("token_ids debe tener forma [batch, time]")
        _, time = token_ids.shape
        if time > self.config.block_size:
            raise ValueError("La secuencia supera block_size")
        x = self.tok_emb(token_ids) + self.pos_emb[:time].unsqueeze(0)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_ln(x))

    def parameter_count(self):
        return sum(parameter.numel() for parameter in self.parameters())
