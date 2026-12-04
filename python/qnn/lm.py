"""Quadratic transformer with the ingredients the toy example leaves out.

`model.QuadraticTransformer` reproduces `documentation/example_transformer.cpp`
exactly, and that stack has no residual connections and no positional
information, so it can only condition on the multiset of preceding tokens.

The reference project's own reported results (2.65 validation loss on
TinyStories with a 120k model, 62% BLiMP on BabyLM) come from a different
implementation described as "exactly the same as a transformer just with
squarewise FFN". This module is that recipe:

    tokens -> embedding
           -> blocks of [LayerNorm -> causal self-attention (RoPE) -> +x]
                        [LayerNorm -> QuadraticDense(->ff) -> GELU
                                     -> QuadraticDense(->dim) -> +x]
           -> LayerNorm -> QuadraticDense(->vocab)

Differences from `example_transformer.cpp`, all of them standard transformer
parts that the C++ example does not use:

  * residual connections around attention and feedforward;
  * pre-norm (LayerNorm before each sublayer, not a learned LayerNorm block
    sitting in the middle of the residual path);
  * Rotary Position Embeddings applied to q and k, so the model can tell where
    a token is;
  * attention heads computed in parallel instead of one after another;
  * GELU in the feedforward instead of ReLU.

The quadratic layer itself is unchanged: ``y = x @ W_lin.T + (x*x) @ W_quad.T
+ bias``. ``linear=True`` freezes that quadratic term at zero, which gives the
linear-FFN baseline the reference project compares against (a linear layer is
the subset of a quadratic one with ``W_quad = 0``).
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import QuadraticDense

LAYER_NORM_EPS = 1e-5
ROPE_BASE = 10000.0


def _rotate_half(x):
    first, second = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    """Standard RoPE: rotate each (q, k) pair of features by position * freq."""

    def __init__(self, head_dimension, max_length=4096, base=ROPE_BASE):
        super().__init__()
        if head_dimension % 2:
            raise ValueError("RoPE needs an even head dimension")
        inverse = base ** (-torch.arange(0, head_dimension, 2, dtype=torch.float32) / head_dimension)
        positions = torch.arange(max_length, dtype=torch.float32)
        frequencies = torch.outer(positions, inverse)
        cos = frequencies.cos()
        sin = frequencies.sin()
        self.register_buffer("cos", torch.cat((cos, cos), dim=-1), persistent=False)
        self.register_buffer("sin", torch.cat((sin, sin), dim=-1), persistent=False)

    def forward(self, x):
        """x: (batch, heads, length, head_dimension)."""
        length = x.shape[-2]
        cos = self.cos[:length].view(1, 1, length, -1)
        sin = self.sin[:length].view(1, 1, length, -1)
        return x * cos + _rotate_half(x) * sin


class MultiHeadAttention(nn.Module):
    """Causal self-attention with RoPE on q and k, heads in parallel."""

    def __init__(self, dimension, heads, max_length):
        super().__init__()
        if dimension % heads:
            raise ValueError("dimension must be divisible by the head count")
        self.dimension = int(dimension)
        self.heads = int(heads)
        self.head_dimension = self.dimension // self.heads
        self.Wq = nn.Parameter(torch.empty(self.dimension, self.dimension))
        self.Wk = nn.Parameter(torch.empty(self.dimension, self.dimension))
        self.Wv = nn.Parameter(torch.empty(self.dimension, self.dimension))
        self.Wo = nn.Parameter(torch.empty(self.dimension, self.dimension))
        self.rope = RotaryEmbedding(self.head_dimension, max_length)

    def _split(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.heads, self.head_dimension).transpose(1, 2)

    def forward(self, x):
        batch, length, _ = x.shape
        q = self.rope(self._split(x @ self.Wq))
        k = self.rope(self._split(x @ self.Wk))
        v = self._split(x @ self.Wv)
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dimension))
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal, float("-inf"))
        context = torch.softmax(scores, dim=-1) @ v
        context = context.transpose(1, 2).reshape(batch, length, self.dimension)
        return context @ self.Wo

    def flat_tensors(self, prefix):
        base = math.sqrt(6.0 / (2 * self.dimension))
        for name in ("Wq", "Wk", "Wv", "Wo"):
            yield f"{prefix}.{name}", getattr(self, name), base


class QuadraticFeedForward(nn.Module):
    """``QuadraticDense -> GELU -> QuadraticDense`` (squarewise FFN)."""

    def __init__(self, dimension, feedforward_dimension, linear=False):
        super().__init__()
        self.up = QuadraticDense(dimension, feedforward_dimension)
        self.down = QuadraticDense(feedforward_dimension, dimension)
        self.linear = bool(linear)
        if self.linear:
            for layer in (self.up, self.down):
                with torch.no_grad():
                    layer.W_quad.zero_()
                layer.W_quad.requires_grad_(False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))

    def flat_tensors(self, prefix):
        yield from self.up.flat_tensors(f"{prefix}.up")
        yield from self.down.flat_tensors(f"{prefix}.down")


class Block(nn.Module):
    """Pre-norm residual block: attention, then quadratic feedforward."""

    def __init__(self, dimension, feedforward_dimension, heads, max_length, linear=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dimension, eps=LAYER_NORM_EPS)
        self.attention = MultiHeadAttention(dimension, heads, max_length)
        self.norm2 = nn.LayerNorm(dimension, eps=LAYER_NORM_EPS)
        self.feedforward = QuadraticFeedForward(dimension, feedforward_dimension, linear)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feedforward(self.norm2(x))

    def flat_tensors(self, prefix):
        yield f"{prefix}.norm1.weight", self.norm1.weight, 0.0
        yield f"{prefix}.norm1.bias", self.norm1.bias, 0.0
        yield from self.attention.flat_tensors(f"{prefix}.attention")
        yield f"{prefix}.norm2.weight", self.norm2.weight, 0.0
        yield f"{prefix}.norm2.bias", self.norm2.bias, 0.0
        yield from self.feedforward.flat_tensors(f"{prefix}.feedforward")


class QuadraticTransformerLM(nn.Module):
    """The reference project's model: a pre-norm transformer with a squarewise FFN."""

    def __init__(
        self,
        vocabulary_size,
        embedding_dimension=128,
        feedforward_dimension=512,
        transformer_layers=4,
        attention_heads=4,
        max_sequence_length=256,
        linear=False,
    ):
        super().__init__()
        self.vocabulary_size = int(vocabulary_size)
        self.embedding_dimension = int(embedding_dimension)
        self.feedforward_dimension = int(feedforward_dimension)
        self.transformer_layers = int(transformer_layers)
        self.attention_heads = int(attention_heads)
        self.max_sequence_length = int(max_sequence_length)
        self.linear = bool(linear)

        self.embedding = nn.Embedding(self.vocabulary_size, self.embedding_dimension)
        self.position_dropout = nn.Dropout(0.0)
        self.blocks = nn.ModuleList(
            [
                Block(
                    self.embedding_dimension,
                    self.feedforward_dimension,
                    self.attention_heads,
                    self.max_sequence_length,
                    self.linear,
                )
                for _ in range(self.transformer_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.embedding_dimension, eps=LAYER_NORM_EPS)
        self.output = QuadraticDense(self.embedding_dimension, self.vocabulary_size)

    def forward(self, tokens):
        """Return logits of shape (batch, sequence, vocabulary)."""
        if tokens.shape[-1] > self.max_sequence_length:
            raise ValueError(
                f"sequence of {tokens.shape[-1]} tokens exceeds max_sequence_length "
                f"({self.max_sequence_length})"
            )
        h = self.position_dropout(self.embedding(tokens))
        for block in self.blocks:
            h = block(h)
        return self.output(self.final_norm(h))

    # -- parameters ---------------------------------------------------------
    def flat_tensors(self):
        """(name, tensor, xavier bound) over the trainable parameters."""
        base = math.sqrt(6.0 / (1 + self.embedding_dimension))
        yield "embedding.weight", self.embedding.weight, base
        for index, block in enumerate(self.blocks):
            yield from block.flat_tensors(f"blocks.{index}")
        yield "final_norm.weight", self.final_norm.weight, 0.0
        yield "final_norm.bias", self.final_norm.bias, 0.0
        yield from self.output.flat_tensors("output")

    def trainable_flat_tensors(self):
        return [(name, tensor, bound) for name, tensor, bound in self.flat_tensors() if tensor.requires_grad]

    def num_parameters(self):
        return sum(int(t.numel()) for _, t, _ in self.trainable_flat_tensors())

    def init_xavier(self, seed=1):
        """Uniform(-b, b) on the linear maps, LayerNorm at weight 1 / bias 0."""
        generator = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for _, tensor, bound in self.trainable_flat_tensors():
                if bound > 0:
                    tensor.uniform_(-bound, bound, generator=generator)
            for module in self.modules():
                if isinstance(module, nn.LayerNorm):
                    module.weight.fill_(1.0)
                    module.bias.zero_()
        return self

    # -- flat weight file ---------------------------------------------------
    def save_flat(self, path):
        chunks = [
            tensor.detach().to("cpu", torch.float32).numpy().reshape(-1)
            for _, tensor, _ in self.trainable_flat_tensors()
        ]
        with open(path, "wb") as handle:
            handle.write(np.concatenate(chunks).astype("<f4").tobytes())
        return path

    def load_flat(self, path):
        with open(path, "rb") as handle:
            data = np.frombuffer(handle.read(), dtype="<f4")
        expected = self.num_parameters()
        if data.size != expected:
            raise ValueError(f"{path}: {data.size} floats, expected {expected}")
        offset = 0
        with torch.no_grad():
            for _, tensor, _ in self.trainable_flat_tensors():
                count = int(tensor.numel())
                tensor.copy_(
                    torch.from_numpy(data[offset : offset + count].copy()).view_as(tensor)
                )
                offset += count
        return self
