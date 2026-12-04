"""Python port of the quadratic neural net in this repository.

``python/qnn`` mirrors the C++ implementation file by file:

    model.py       model/network.cpp, boilerplate/activations.h, weight_inits.h
    tokenizer.py   boilerplate/tokenizers.h, boilerplate/inference.h
    data.py        documentation/example_transformer.cpp windowing
    optim.py       boilerplate/train_functions.h (train_adams) + cosine schedule
    trainer.py     train/train.cpp (trainScheduler)
    generate.py    boilerplate/inference.h (generate_tokens)

Run ``python python/train.py --help`` to train, ``python python/generate.py
--help`` to sample, and ``python python/check_equivalence.py`` to compare the
port against the C++ sources tensor by tensor.
"""

from .generate import generate
from .lm import QuadraticTransformerLM
from .model import QuadraticDense, QuadraticNorm, QuadraticTransformer, Attention, TokenEmbedding
from .optim import CosineSchedule, QuadraticAdamW
from .tokenizer import BPETokenizer
from .trainer import TrainConfig, Trainer, reported_loss

__all__ = [
    "Attention",
    "BPETokenizer",
    "CosineSchedule",
    "QuadraticAdamW",
    "QuadraticDense",
    "QuadraticNorm",
    "QuadraticTransformer",
    "QuadraticTransformerLM",
    "TokenEmbedding",
    "TrainConfig",
    "Trainer",
    "generate",
    "reported_loss",
]
