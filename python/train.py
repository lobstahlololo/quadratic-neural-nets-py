#!/usr/bin/env python3
"""Train the quadratic transformer — the Python counterpart of
``documentation/example_transformer.cpp``.

    python python/train.py --train documentation/heroes_journey.txt --epochs 3
    python python/train.py --train data/TinyStories/tinystories-train.txt \
        --vocab transformer_vocab.txt --emb 128 --ff 512 --blocks 4 --heads 4 \
        --seq 64 --batch 8 --epochs 1 --max-steps-per-epoch 500

Defaults are that file's: embedding 128, feedforward 512, 4 layers, 4 sequential
heads, sequence 128 (stride 64), batch 8, Adam lr 0.001 -> 1e-5 cosine per
epoch, weight decay 0.01, quad scale 0.7, 100 epochs, BPE vocabulary of 128.

Training a BPE vocabulary is the C++ ``train_bpe_vocabulary`` algorithm, which
is O(tokens x merges): pass ``--vocab`` to reuse an existing vocabulary file
instead, which is what you want for a large corpus.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from qnn.lm import QuadraticTransformerLM  # noqa: E402
from qnn.model import QuadraticTransformer  # noqa: E402
from qnn.tokenizer import BPETokenizer, DEFAULT_TARGET_VOCABULARY_SIZE  # noqa: E402
from qnn.trainer import TrainConfig, Trainer  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="training_data.txt", help="training text file")
    parser.add_argument("--valid", default="", help="validation text file (optional)")
    parser.add_argument("--vocab", default="", help="existing vocabulary file to reuse")
    parser.add_argument("--vocab-size", type=int, default=DEFAULT_TARGET_VOCABULARY_SIZE,
                        dest="vocab_size", help="BPE target vocabulary size when training one")
    parser.add_argument("--arch", default="faithful", choices=("faithful", "lm"),
                        help="'faithful' is the example_transformer.cpp stack; 'lm' adds "
                             "residuals, pre-norm, RoPE and GELU (qnn.lm)")
    parser.add_argument("--linear", action="store_true",
                        help="with --arch lm, freeze the quadratic term (linear FFN baseline)")
    parser.add_argument("--emb", type=int, default=128, help="embedding dimension")
    parser.add_argument("--ff", type=int, default=512, help="feedforward dimension")
    parser.add_argument("--blocks", type=int, default=4, help="transformer layers")
    parser.add_argument("--heads", type=int, default=4, help="sequential attention heads per layer")
    parser.add_argument("--seq", type=int, default=128, help="sequence length")
    parser.add_argument("--stride", type=int, default=0, help="window stride (0 -> seq / 2)")
    parser.add_argument("--batch", type=int, default=8, help="batch size")
    parser.add_argument("--epochs", type=int, default=100, help="epochs")
    parser.add_argument("--lr", type=float, default=0.001, help="learning rate")
    parser.add_argument("--min-lr", type=float, default=0.00001, dest="min_lr", help="minimum learning rate")
    parser.add_argument("--weight-decay", type=float, default=0.01, dest="weight_decay")
    parser.add_argument("--quad-scale", type=float, default=0.7, dest="quad_scale",
                        help="lr / weight-decay scale for the W_quad block")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", default="runs/python", dest="output_dir")
    parser.add_argument("--steps-per-epoch", type=int, default=0, dest="steps_per_epoch",
                        help="override the counted steps per epoch")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, dest="max_steps_per_epoch",
                        help="stop an epoch early (the cosine schedule still uses the full epoch)")
    parser.add_argument("--max-valid-batches", type=int, default=25, dest="max_valid_batches")
    parser.add_argument("--log-every", type=int, default=1, dest="log_every")
    parser.add_argument("--init-weights", default="", dest="init_weights",
                        help="start from a flat transformer_weights.bin")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    if args.vocab:
        tokenizer = BPETokenizer.load(args.vocab)
        print(f"vocabulary: {tokenizer.vocabulary_size} tokens from {args.vocab}")
    else:
        started = time.time()
        print(f"training BPE vocabulary (target {args.vocab_size}) on {args.train} ...")
        from qnn.tokenizer import build_tokenizer

        tokenizer = build_tokenizer(args.train, args.vocab_size)
        print(f"vocabulary: {tokenizer.vocabulary_size} tokens in {time.time() - started:.1f}s")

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
        print(f"architecture: pre-norm transformer, residuals + RoPE + GELU, "
              f"{'linear' if args.linear else 'quadratic'} FFN")
    else:
        if args.linear:
            raise SystemExit("--linear only applies to --arch lm")
        model = QuadraticTransformer(
            vocabulary_size=tokenizer.vocabulary_size,
            embedding_dimension=args.emb,
            feedforward_dimension=args.ff,
            transformer_layers=args.blocks,
            attention_heads=args.heads,
        )
    if args.init_weights:
        model.load_flat(args.init_weights)
        print(f"initialised from {args.init_weights}")
    else:
        model.init_xavier(seed=args.seed)
    print(f"parameters: {model.num_parameters():,}")

    config = TrainConfig(
        train_path=args.train,
        valid_path=args.valid,
        sequence_length=args.seq,
        stride=args.stride,
        batch_size=args.batch,
        epochs=args.epochs,
        learning_rate=args.lr,
        min_learning_rate=args.min_lr,
        weight_decay=args.weight_decay,
        quad_scale=args.quad_scale,
        seed=args.seed,
        log_every=args.log_every,
        max_steps_per_epoch=args.max_steps_per_epoch,
        max_valid_batches=args.max_valid_batches,
    )
    trainer = Trainer(model, tokenizer, config, device=args.device)
    steps = args.steps_per_epoch
    if not steps:
        from qnn.data import count_steps

        started = time.time()
        print("counting tokens ...")
        steps, windows, tokens = count_steps(
            args.train, tokenizer, config.sequence_length, config.stride, config.batch_size
        )
        print(f"{tokens:,} tokens, {windows:,} windows, {steps:,} steps per epoch "
              f"({time.time() - started:.1f}s)")
    trainer.run(steps_per_epoch=steps, output_dir=args.output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
