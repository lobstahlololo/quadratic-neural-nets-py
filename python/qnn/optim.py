"""AdamW and the cosine schedule, matching ``boilerplate/train_functions.h``.

``train_adams`` updates every weight with

    lr_eff  = learning_rate / batch_size
    m       = 0.9 * m + 0.1 * g
    v       = 0.999 * v + 0.001 * g * g
    m_hat   = m / (1 - 0.9^(step + 1))
    v_hat   = v / (1 - 0.999^(step + 1))
    adam    = m_hat / (sqrt(v_hat) + 1e-8)
    w      -= lr_eff * s * (adam + wd * d * w)

where ``s = d = quad_lr_scale / quad_wd_scale`` (0.7 in
``documentation/example_transformer.cpp``) for the W_quad block of a dense
layer, and ``s = d = 1`` for every other weight (W_lin, bias, gamma/beta,
embedding, attention).

Two explicit ``torch.optim.AdamW`` parameter groups reproduce that algebraically:
a group with ``lr = lr_eff * s`` and ``weight_decay = wd * d`` steps

    w -= lr * (adam + wd * w) = lr_eff * s * adam + lr_eff * s * wd * d * w

which is the C++ update written with the group's own lr and decay. Gradients
must therefore be SUM-reduced over the batch (the C++ per-token
``softmax - onehot`` gradient is never divided by the row count), while the
reported loss stays a mean.
"""

from __future__ import annotations

import math

import torch

from .model import QuadraticTransformer


class QuadraticAdamW:
    """C++ ``train_adams`` with a per-step learning rate (the cosine schedule)."""

    def __init__(self, model, learning_rate, batch_size, weight_decay=0.01,
                 quad_scale=0.7, betas=(0.9, 0.999), epsilon=1e-8):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.batch_size = int(batch_size)
        self.quad_scale = float(quad_scale)
        self.lr_eff = float(learning_rate) / self.batch_size

        default, quadratic = [], []
        for name, tensor, _ in model.flat_tensors():
            if not tensor.requires_grad:
                # frozen parameters, e.g. the quadratic term of a linear baseline
                continue
            (quadratic if name.endswith(".W_quad") else default).append(tensor)

        groups = [{"params": default, "lr": self.lr_eff, "weight_decay": weight_decay}]
        if quadratic:
            groups.append({
                "params": quadratic,
                "lr": self.quad_scale * self.lr_eff,
                "weight_decay": self.quad_scale * weight_decay,
            })
        self.optimizer = torch.optim.AdamW(
            groups, lr=self.lr_eff, betas=betas, eps=epsilon, weight_decay=weight_decay
        )

    def set_learning_rate(self, learning_rate):
        """Apply the scheduled LR, keeping the C++ /batch_size and quad scale."""
        base = float(learning_rate) / self.batch_size
        self.optimizer.param_groups[0]["lr"] = base
        if len(self.optimizer.param_groups) > 1:
            self.optimizer.param_groups[1]["lr"] = self.quad_scale * base

    def zero_grad(self):
        self.optimizer.zero_grad(set_to_none=True)

    def step(self):
        self.optimizer.step()

    def state_dict(self):
        return self.optimizer.state_dict()

    def load_state_dict(self, state):
        self.optimizer.load_state_dict(state)


class CosineSchedule:
    """C++ per-epoch cosine schedule.

        lr(j) = min_lr + (lr - min_lr) * (1 + cos(pi * j / steps_per_epoch)) / 2

    ``j`` is the step inside the current epoch and restarts every epoch.
    """

    def __init__(self, steps_per_epoch, learning_rate, min_learning_rate):
        if steps_per_epoch < 1:
            raise ValueError("steps_per_epoch must be >= 1")
        self.steps_per_epoch = int(steps_per_epoch)
        self.learning_rate = float(learning_rate)
        self.min_learning_rate = float(min_learning_rate)

    def get(self, step_in_epoch):
        j = int(step_in_epoch)
        return self.min_learning_rate + (self.learning_rate - self.min_learning_rate) * (
            1.0 + math.cos(math.pi * j / self.steps_per_epoch)
        ) / 2.0
