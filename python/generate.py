#!/usr/bin/env python3
"""Sample text from a trained checkpoint.

    python python/generate.py --weights transformer_weights.bin \
        --vocab transformer_vocab.txt --seq 128 --prompt "The hero "

``--weights`` is the flat ``transformer_weights.bin`` format written by both the
C++ ``save_weights`` and ``python/train.py``; ``--vocab`` is the matching
vocabulary file.
"""

from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from qnn.generate import generate, text_of  # noqa: E402
from qnn.lm import QuadraticTransformerLM  # noqa: E402
from qnn.model import QuadraticTransformer  # noqa: E402
from qnn.tokenizer import BPETokenizer  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="transformer_weights.bin")
    parser.add_argument("--vocab", default="transformer_vocab.txt")
    parser.add_argument("--arch", default="faithful", choices=("faithful", "lm"),
                        help="architecture the weights were trained with")
    parser.add_argument("--linear", action="store_true",
                        help="with --arch lm, the weights are a linear-FFN baseline")
    parser.add_argument("--emb", type=int, default=128)
    parser.add_argument("--ff", type=int, default=512)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seq", type=int, default=128, help="context window")
    parser.add_argument("--tokens", type=int, default=128, help="tokens to generate")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--greedy", action="store_true", help="argmax instead of sampling")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--prompt", default="The hero ")
    args = parser.parse_args(argv)

    tokenizer = BPETokenizer.load(args.vocab)
    if args.arch == "lm":
        model = QuadraticTransformerLM(
            vocabulary_size=tokenizer.vocabulary_size,
            embedding_dimension=args.emb,
            feedforward_dimension=args.ff,
            transformer_layers=args.blocks,
            attention_heads=args.heads,
            max_sequence_length=max(args.seq, 256),
            linear=args.linear,
        )
    else:
        model = QuadraticTransformer(
            vocabulary_size=tokenizer.vocabulary_size,
            embedding_dimension=args.emb,
            feedforward_dimension=args.ff,
            transformer_layers=args.blocks,
            attention_heads=args.heads,
        )
    model.load_flat(args.weights)
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt.encode("utf-8"))
    if not prompt_ids:
        raise SystemExit("prompt produced no tokens; is the vocabulary the one the weights were trained with?")
    generator = torch.Generator().manual_seed(args.seed)
    output = generate(
        model,
        prompt_ids,
        max_new_tokens=args.tokens,
        max_sequence_length=args.seq,
        temperature=args.temperature,
        greedy=args.greedy,
        generator=generator,
    )
    print(text_of(tokenizer, output))
    return 0


if __name__ == "__main__":
    sys.exit(main())
