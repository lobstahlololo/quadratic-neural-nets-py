"""Training loop, mirroring ``train/train.cpp`` (``trainScheduler`` + ``train``).

For each epoch, for each step ``j`` in ``[0, steps_per_epoch)``:

    learning_rate = min_lr + (lr - min_lr) * (1 + cos(pi * j / steps_per_epoch)) / 2
    batch         = windows [j * batch_size, (j + 1) * batch_size)
    loss          = forward + backward of the SUM-reduced cross entropy
    step          = Adam with lr_eff = learning_rate / batch_size

Reported loss is the C++ value, ``mean(-log(p_target + 1e-7))`` over the batch
rows, matching ``CrossEntropyLossForSoftmax``.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from . import data as data_mod
from .optim import CosineSchedule, QuadraticAdamW

# ``CrossEntropyLossForSoftmax`` adds 1e-7 inside the log.
LOSS_EPSILON = 1e-7


@dataclass
class TrainConfig:
    """Defaults are ``documentation/example_transformer.cpp``'s settings."""

    train_path: str = "training_data.txt"
    valid_path: str = ""
    sequence_length: int = 128
    stride: int = 0
    batch_size: int = 8
    epochs: int = 100
    learning_rate: float = 0.001
    min_learning_rate: float = 0.00001
    weight_decay: float = 0.01
    quad_scale: float = 0.7
    seed: int = 1
    log_every: int = 1
    max_steps_per_epoch: int = 0
    max_valid_batches: int = 25

    def __post_init__(self):
        if self.stride <= 0:
            self.stride = data_mod.default_stride(self.sequence_length)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def reported_loss(probabilities, targets):
    """C++ loss: ``mean(-log(p_target + 1e-7))`` over the batch rows."""
    flat = probabilities.reshape(-1, probabilities.shape[-1])
    target = targets.reshape(-1)
    picked = flat.gather(1, target.view(-1, 1)).squeeze(1)
    return float(torch.mean(-torch.log(picked + LOSS_EPSILON)).detach())


class Trainer:
    def __init__(self, model, tokenizer, config: TrainConfig, device="cpu"):
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.device = torch.device(device)
        self.model.to(self.device)
        self.global_step = 0
        self.epoch = 0
        seed_everything(config.seed)
        self.optimizer = QuadraticAdamW(
            model,
            learning_rate=config.learning_rate,
            batch_size=config.batch_size,
            weight_decay=config.weight_decay,
            quad_scale=config.quad_scale,
        )

    # -- one step -----------------------------------------------------------
    def _train_batch(self, inputs, targets):
        x = torch.from_numpy(inputs).to(self.device)
        y = torch.from_numpy(targets).to(self.device)
        self.optimizer.zero_grad()
        logits = self.model(x)
        # SUM over rows, exactly like the C++ softmax-onehot gradient.
        loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum")
        loss_sum.backward()
        self.optimizer.step()
        loss = reported_loss(torch.softmax(logits.detach(), dim=-1), y)
        return loss, float(loss_sum.detach())

    def _validate(self, max_batches):
        if not self.config.valid_path:
            return None
        self.model.eval()
        losses = []
        with torch.no_grad():
            for inputs, targets in data_mod.iter_batches(
                self.config.valid_path, self.tokenizer, self.config.sequence_length,
                self.config.stride, self.config.batch_size,
            ):
                y = torch.from_numpy(targets).to(self.device)
                logits = self.model(torch.from_numpy(inputs).to(self.device))
                losses.append(reported_loss(torch.softmax(logits, dim=-1), y))
                if max_batches and len(losses) >= max_batches:
                    break
        self.model.train()
        return float(np.mean(losses)) if losses else None

    # -- full run -----------------------------------------------------------
    def run(self, steps_per_epoch=None, output_dir=None, log=print):
        config = self.config
        if steps_per_epoch is None:
            steps_per_epoch = data_mod.count_steps(
                config.train_path, self.tokenizer, config.sequence_length,
                config.stride, config.batch_size,
            )[0]
        if steps_per_epoch < 1:
            raise ValueError("corpus too small for one batch of windows")

        schedule = CosineSchedule(steps_per_epoch, config.learning_rate, config.min_learning_rate)
        self.model.train()

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            metrics_path = os.path.join(output_dir, "metrics.jsonl")
            metrics = open(metrics_path, "w", encoding="utf-8")
        else:
            metrics, metrics_path = None, None

        start = time.time()
        for epoch in range(config.epochs):
            self.epoch = epoch
            epoch_start = time.time()
            steps = steps_per_epoch
            if config.max_steps_per_epoch:
                steps = min(steps, config.max_steps_per_epoch)

            batches = data_mod.iter_batches(
                config.train_path, self.tokenizer, config.sequence_length,
                config.stride, config.batch_size,
            )
            running = []
            completed = 0
            for j in range(steps):
                try:
                    inputs, targets = next(batches)
                except StopIteration:
                    # The corpus holds fewer windows than `steps_per_epoch` claims
                    # (possible when that count was passed in by hand). The C++
                    # loop just runs out of batches, so end the epoch there.
                    log(f"epoch {epoch + 1}/{config.epochs}: corpus exhausted after {completed} steps")
                    break
                completed += 1
                learning_rate = schedule.get(j)
                self.optimizer.set_learning_rate(learning_rate)
                loss, loss_sum = self._train_batch(inputs, targets)
                self.global_step += 1
                running.append(loss)
                if metrics and (self.global_step % max(config.log_every, 1) == 0):
                    metrics.write(json.dumps({
                        "step": self.global_step,
                        "epoch": epoch + 1,
                        "step_in_epoch": j,
                        "train_loss": loss,
                        "sum_cross_entropy": loss_sum,
                        "learning_rate": learning_rate,
                    }) + "\n")
                if j % max(config.log_every, 1) == 0 or j == steps - 1:
                    log(f"epoch {epoch + 1}/{config.epochs} step {j + 1}/{steps} "
                        f"loss {loss:.6f} lr {learning_rate:.8f}")

            if completed == 0:
                raise ValueError("corpus too small for one batch of windows")

            epoch_loss = float(np.mean(running)) if running else float("nan")
            validation = self._validate(config.max_valid_batches)
            log(f"epoch {epoch + 1}/{config.epochs} done: train_loss {epoch_loss:.6f} "
                f"val_loss {validation if validation is None else round(validation, 6)} "
                f"({time.time() - epoch_start:.1f}s)")
            if metrics:
                metrics.write(json.dumps({
                    "step": self.global_step,
                    "epoch": epoch + 1,
                    "train_loss": epoch_loss,
                    "val_loss": validation,
                }) + "\n")
                metrics.flush()

        if metrics:
            metrics.close()

        saved = {}
        if output_dir:
            saved["checkpoint"] = os.path.join(output_dir, "checkpoint.pt")
            torch.save({
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "global_step": self.global_step,
                "config": asdict(config),
                "vocabulary_size": self.tokenizer.vocabulary_size,
                "vocabulary": os.path.join(output_dir, "transformer_vocab.txt"),
            }, saved["checkpoint"])
            self.tokenizer.save(os.path.join(output_dir, "transformer_vocab.txt"))
            saved["weights"] = self.model.save_flat(os.path.join(output_dir, "transformer_weights.bin"))
            saved["metrics"] = metrics_path
            log(f"saved {saved['checkpoint']} and {saved['weights']}")
        log(f"finished {self.global_step} steps in {time.time() - start:.1f}s")
        return saved
