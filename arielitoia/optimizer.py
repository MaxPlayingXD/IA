"""Optimizador AdamW pequeño, implementado con NumPy."""
from __future__ import annotations

import numpy as np


class AdamW:
    def __init__(self, params, learning_rate=2e-4, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.01, clip_norm=1.0):
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.clip_norm = float(clip_norm)
        self.step_count = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params, grads):
        total_sq = 0.0
        for grad in grads.values():
            if not np.all(np.isfinite(grad)):
                raise FloatingPointError("Se detectó un gradiente NaN o infinito")
            total_sq += float(np.sum(grad.astype(np.float64) ** 2))
        grad_norm = float(np.sqrt(total_sq))
        scale = min(1.0, self.clip_norm / (grad_norm + 1e-12)) if self.clip_norm > 0 else 1.0
        self.step_count += 1
        b1_correction = 1.0 - self.beta1 ** self.step_count
        b2_correction = 1.0 - self.beta2 ** self.step_count
        for name, param in params.items():
            grad = grads[name] * scale
            self.m[name] = self.beta1 * self.m[name] + (1.0 - self.beta1) * grad
            self.v[name] = self.beta2 * self.v[name] + (1.0 - self.beta2) * (grad * grad)
            m_hat = self.m[name] / b1_correction
            v_hat = self.v[name] / b2_correction
            update = m_hat / (np.sqrt(v_hat) + self.eps)
            param -= self.learning_rate * (update + self.weight_decay * param)
        return grad_norm

    def state_dict(self):
        state = {"step_count": np.asarray(self.step_count, dtype=np.int64)}
        for name in self.m:
            state["m." + name] = self.m[name]
            state["v." + name] = self.v[name]
        return state
