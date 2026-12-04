"""Sampling, following ``generate_tokens`` in ``boilerplate/inference.h``.

The C++ generator pads a short prompt with token 0 up to the context window and
then samples from the *last row of the padded grid* — i.e. from a padding
position, not from the last real token. This port predicts from the last real
token instead; everything else (causal forward, softmax over the vocabulary, one
token per step, sliding context) is the same. The deviation is deliberate and
only affects prompts shorter than the context window.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def generate(model, prompt_ids, max_new_tokens=128, max_sequence_length=128,
             temperature=1.0, greedy=False, generator=None):
    """Return the prompt followed by ``max_new_tokens`` sampled token ids."""
    tokens = [int(token_id) for token_id in prompt_ids]
    if not tokens:
        raise ValueError("prompt must contain at least one token")
    model.eval()
    for _ in range(max_new_tokens):
        window = tokens[-max_sequence_length:]
        logits = model(torch.tensor([window], dtype=torch.long))[0, -1]
        if greedy or temperature <= 0:
            next_id = int(torch.argmax(logits))
        else:
            probabilities = torch.softmax(logits / float(temperature), dim=-1)
            next_id = int(torch.multinomial(probabilities, 1, generator=generator))
        tokens.append(next_id)
    return tokens


def text_of(tokenizer, token_ids):
    """Decode with replacement so a partially decoded byte sequence prints."""
    return tokenizer.decode(token_ids).decode("utf-8", errors="replace")
