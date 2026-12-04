"""PyTorch port of the quadratic neural net implemented by the C++ sources.

The port is written against, and checked against, these files:

    documentation/example_transformer.cpp   architecture of the transformer
    model/network.cpp                       Layer / ParametricLayer forward, flat
                                            weight buffer, save_weights()
    boilerplate/activations.h               LearnableLayerNorm, EmbeddingForward,
                                            AttentionForward, Softmax, ReLuHook
    boilerplate/layers.h                    layer constructors
    boilerplate/weight_inits.h              xavier_initialisation

Everything the C++ does is reproduced here:

  * a dense layer computes ``y = x @ W_lin.T + (x * x) @ W_quad.T + bias`` with
    its weights stored as ``[W_quad (out, in)][W_lin (out, in)][bias (out)]``;
  * a norm block is that dense layer followed by LayerNorm over features
    (biased variance, eps 1e-5) with learnable gamma/beta, whose weights are
    stored right after the dense weights: ``[gamma][beta]``;
  * attention is a *parametric* layer holding ``3 * dim * dim`` weights
    ``[Wq][Wk][Wv]``, applied as ``x @ W`` (no transpose, no bias), single head,
    causal mask of -1e30 above the diagonal, scale ``1/sqrt(dim)``; the block
    runs ``attention_heads`` of them one after another, not in parallel;
  * the transformer is ``embedding -> blocks -> final norm -> output layer``
    with no residual connections and no positional information;
  * the output layer's softmax is applied by the loss / generation, exactly
    like the C++ ``Softmax`` hook on the last layer.

``flat_tensors()`` yields the parameters in exactly the C++ buffer order, so
``load_flat`` reads a ``transformer_weights.bin`` written by the C++
``save_weights()`` and ``save_flat`` writes a file the C++ can load back.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

LAYER_NORM_EPS = 1e-5
CAUSAL_MASK_VALUE = -1e30
WEIGHT_MAGIC = b"Q2CP"


class QuadraticDense(nn.Module):
    """``y = x @ W_lin.T + (x * x) @ W_quad.T + bias`` (C++ ``Layer::forward``)."""

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.W_quad = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.W_lin = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features))

    def forward(self, x):
        return x @ self.W_lin.t() + (x * x) @ self.W_quad.t() + self.bias

    def flat_tensors(self, prefix):
        """(name, tensor, xavier bound) in C++ buffer order."""
        base = math.sqrt(6.0 / (self.in_features + self.out_features))
        yield f"{prefix}.W_quad", self.W_quad, base / math.sqrt(3.0)
        yield f"{prefix}.W_lin", self.W_lin, base
        yield f"{prefix}.bias", self.bias, base


class QuadraticNorm(nn.Module):
    """Quadratic dense layer followed by LayerNorm (C++ norm block).

    The C++ ``LearnableLayerNormImpl`` normalises the *pre-activation* per row
    with the biased variance and ``eps = 1e-5``, then applies gamma and beta.
    """

    def __init__(self, dimension):
        super().__init__()
        self.dimension = int(dimension)
        self.dense = QuadraticDense(dimension, dimension)
        self.gamma = nn.Parameter(torch.empty(self.dimension))
        self.beta = nn.Parameter(torch.empty(self.dimension))

    def forward(self, x):
        h = self.dense(x)
        mean = h.mean(dim=-1, keepdim=True)
        variance = (h - mean).pow(2).mean(dim=-1, keepdim=True)
        return (h - mean) / torch.sqrt(variance + LAYER_NORM_EPS) * self.gamma + self.beta

    def flat_tensors(self, prefix):
        yield from self.dense.flat_tensors(prefix)
        base = math.sqrt(6.0 / (2 * self.dimension))
        yield f"{prefix}.gamma", self.gamma, base
        yield f"{prefix}.beta", self.beta, base


class Attention(nn.Module):
    """C++ ``AttentionForward``: single head causal attention, ``x @ W``, no bias."""

    def __init__(self, dimension):
        super().__init__()
        self.dimension = int(dimension)
        # Stored as one [Wq][Wk][Wv] block in the C++ buffer; three parameters
        # here, yielded in that same order.
        self.Wq = nn.Parameter(torch.empty(self.dimension, self.dimension))
        self.Wk = nn.Parameter(torch.empty(self.dimension, self.dimension))
        self.Wv = nn.Parameter(torch.empty(self.dimension, self.dimension))

    def forward(self, x):
        q = x @ self.Wq
        k = x @ self.Wk
        v = x @ self.Wv
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dimension))
        length = x.shape[-2]
        causal = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal, CAUSAL_MASK_VALUE)
        return torch.softmax(scores, dim=-1) @ v

    def flat_tensors(self, prefix):
        base = math.sqrt(6.0 / (2 * self.dimension))
        yield f"{prefix}.Wq", self.Wq, base
        yield f"{prefix}.Wk", self.Wk, base
        yield f"{prefix}.Wv", self.Wv, base


class TokenEmbedding(nn.Module):
    """C++ embedding layer: one row per token id (its input dimension is 1)."""

    def __init__(self, vocabulary_size, dimension):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(int(vocabulary_size), int(dimension)))

    def forward(self, tokens):
        return self.weight[tokens]

    def flat_tensors(self, prefix):
        base = math.sqrt(6.0 / (1 + self.weight.shape[1]))
        yield f"{prefix}.weight", self.weight, base


class TransformerBlock(nn.Module):
    """One C++ transformer layer, in the exact C++ order."""

    def __init__(self, dimension, feedforward_dimension, heads):
        super().__init__()
        self.norm1 = QuadraticNorm(dimension)
        self.attention = nn.ModuleList([Attention(dimension) for _ in range(heads)])
        self.norm2 = QuadraticNorm(dimension)
        self.ff1 = QuadraticDense(dimension, feedforward_dimension)
        self.ff2 = QuadraticDense(feedforward_dimension, dimension)

    def forward(self, x):
        x = self.norm1(x)
        for head in self.attention:
            x = head(x)
        x = self.norm2(x)
        return self.ff2(torch.relu(self.ff1(x)))


class QuadraticTransformer(nn.Module):
    """The transformer built by ``documentation/example_transformer.cpp``.

    Defaults are that file's defaults: embedding 128, feedforward 512, 4
    layers, 4 sequential single-head attentions per layer.
    """

    def __init__(
        self,
        vocabulary_size,
        embedding_dimension=128,
        feedforward_dimension=512,
        transformer_layers=4,
        attention_heads=4,
    ):
        super().__init__()
        self.vocabulary_size = int(vocabulary_size)
        self.embedding_dimension = int(embedding_dimension)
        self.feedforward_dimension = int(feedforward_dimension)
        self.transformer_layers = int(transformer_layers)
        self.attention_heads = int(attention_heads)

        self.embedding = TokenEmbedding(vocabulary_size, embedding_dimension)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embedding_dimension, feedforward_dimension, attention_heads)
                for _ in range(transformer_layers)
            ]
        )
        self.final_norm = QuadraticNorm(embedding_dimension)
        self.output = QuadraticDense(embedding_dimension, vocabulary_size)

    # -- forward ------------------------------------------------------------
    def forward(self, tokens):
        """Return logits of shape (batch, sequence, vocabulary)."""
        h = self.embedding(tokens)
        for block in self.blocks:
            h = block(h)
        return self.output(self.final_norm(h))

    def forward_debug(self, tokens):
        """Run the forward pass and return every stage output, in C++ order.

        The keys line up one-to-one with the C++ layer stack, so the values can
        be compared against the per-layer dumps written by
        ``python/cpp/reference_dump.cpp``:

            embedding, blockN.norm1, blockN.attention.H, blockN.norm2,
            blockN.ff1 (post-ReLU), blockN.ff2, ..., final_norm, probs
        """
        stages = {}
        h = self.embedding(tokens)
        stages["embedding"] = h
        for index, block in enumerate(self.blocks, start=1):
            h = block.norm1(h)
            stages[f"block{index}.norm1"] = h
            for head_index, head in enumerate(block.attention, start=1):
                h = head(h)
                stages[f"block{index}.attention.{head_index}"] = h
            h = block.norm2(h)
            stages[f"block{index}.norm2"] = h
            h = torch.relu(block.ff1(h))
            stages[f"block{index}.ff1"] = h
            h = block.ff2(h)
            stages[f"block{index}.ff2"] = h
        h = self.final_norm(h)
        stages["final_norm"] = h
        stages["probs"] = torch.softmax(self.output(h), dim=-1)
        return stages

    # -- parameters ---------------------------------------------------------
    def flat_tensors(self):
        """(name, tensor, xavier bound) in the C++ flat buffer order."""
        yield from self.embedding.flat_tensors("embedding")
        for block_index, block in enumerate(self.blocks, start=1):
            prefix = f"blocks.{block_index - 1}"
            yield from block.norm1.flat_tensors(f"{prefix}.norm1")
            for head_index, head in enumerate(block.attention, start=1):
                yield from head.flat_tensors(f"{prefix}.attention.{head_index - 1}")
            yield from block.norm2.flat_tensors(f"{prefix}.norm2")
            yield from block.ff1.flat_tensors(f"{prefix}.ff1")
            yield from block.ff2.flat_tensors(f"{prefix}.ff2")
        yield from self.final_norm.flat_tensors("final_norm")
        yield from self.output.flat_tensors("output")

    def num_parameters(self):
        return sum(int(t.numel()) for _, t, _ in self.flat_tensors())

    def init_xavier(self, seed=1):
        """C++ ``xavier_initialisation``: U(-b, b) per tensor, in buffer order.

        The C++ draws from ``rand()``, whose stream cannot be reproduced here;
        the distributions, the bounds and the traversal order are identical.
        """
        generator = torch.Generator().manual_seed(int(seed))
        with torch.no_grad():
            for _, tensor, bound in self.flat_tensors():
                tensor.uniform_(-bound, bound, generator=generator)
        return self

    # -- C++ weight file ----------------------------------------------------
    def load_flat(self, path):
        """Load a ``transformer_weights.bin`` written by the C++ ``save_weights``.

        Both the plain and the ``Q2CP`` run-length compressed formats are read.
        """
        with open(path, "rb") as handle:
            raw = handle.read()
        if raw[:4] == WEIGHT_MAGIC:
            raw = _decode_compressed(raw[4:])
        data = np.frombuffer(raw, dtype="<f4")
        expected = self.num_parameters()
        if data.size != expected:
            raise ValueError(
                f"{path}: {data.size} floats, expected {expected} "
                f"(vocabulary {self.vocabulary_size}, embedding "
                f"{self.embedding_dimension}, feedforward "
                f"{self.feedforward_dimension}, {self.transformer_layers} layers, "
                f"{self.attention_heads} heads)"
            )
        offset = 0
        with torch.no_grad():
            for _, tensor, _ in self.flat_tensors():
                count = int(tensor.numel())
                tensor.copy_(
                    torch.from_numpy(data[offset : offset + count].copy()).view_as(tensor)
                )
                offset += count
        return self

    def save_flat(self, path, compress=False):
        """Write the weights in the C++ ``transformer_weights.bin`` format."""
        chunks = [
            tensor.detach().to("cpu", torch.float32).numpy().reshape(-1)
            for _, tensor, _ in self.flat_tensors()
        ]
        flat = np.concatenate(chunks).astype("<f4")
        with open(path, "wb") as handle:
            if compress:
                handle.write(WEIGHT_MAGIC)
                handle.write(_encode_compressed(flat.tobytes()))
            else:
                handle.write(flat.tobytes())
        return path


def _decode_compressed(payload):
    """Inverse of the C++ ``Q2CP`` run-length encoding (count byte, value byte)."""
    out = bytearray()
    index = 0
    while index + 1 < len(payload):
        count = payload[index]
        value = payload[index + 1]
        out.extend(bytes([value]) * count)
        index += 2
    return bytes(out)


def _encode_compressed(raw):
    """The C++ ``save_weights(..., compress=true)`` encoding."""
    if isinstance(raw, bytes):
        raw = bytearray(raw)
    out = bytearray()
    index = 0
    size = len(raw)
    while index < size:
        value = raw[index]
        count = 1
        while index + count < size and count < 255 and raw[index + count] == value:
            count += 1
        out.append(count)
        out.append(value)
        index += count
    return bytes(out)
