"""Transformer decoder-only en NumPy, con retropropagación explícita.

Implementación educativa: todos los pesos se inicializan aleatoriamente y
las derivadas se calculan aquí, sin pesos ni modelos preentrenados.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import ModelConfig


Array = np.ndarray


def _softmax(x: Array, axis: int = -1) -> Array:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _gelu(x: Array) -> Array:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x**3)
    return 0.5 * x * (1.0 + np.tanh(u))


def _gelu_backward(x: Array, grad: Array) -> Array:
    c = np.sqrt(2.0 / np.pi)
    u = c * (x + 0.044715 * x**3)
    t = np.tanh(u)
    du = c * (1.0 + 3.0 * 0.044715 * x**2)
    derivative = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * du
    return grad * derivative


def _layer_norm(x: Array, gamma: Array, beta: Array, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + eps)
    norm = (x - mean) * inv_std
    out = norm * gamma + beta
    return out, (norm, inv_std, gamma)


def _layer_norm_backward(grad: Array, cache):
    norm, inv_std, gamma = cache
    dgamma = np.sum(grad * norm, axis=(0, 1))
    dbeta = np.sum(grad, axis=(0, 1))
    dnorm = grad * gamma
    width = grad.shape[-1]
    dx = (inv_std / width) * (
        width * dnorm
        - np.sum(dnorm, axis=-1, keepdims=True)
        - norm * np.sum(dnorm * norm, axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


class ArielitoTransformer:
    def __init__(self, config: ModelConfig, seed: int = 2026):
        self.config = config
        self.rng = np.random.default_rng(seed)
        self.params: dict[str, Array] = {}
        self._initialize()

    def _weight(self, fan_in: int, fan_out: int):
        scale = np.sqrt(2.0 / (fan_in + fan_out))
        return (self.rng.standard_normal((fan_in, fan_out)) * scale).astype(np.float32)

    def _initialize(self):
        c = self.config
        d = c.n_embd
        self.params["tok_emb"] = (self.rng.standard_normal((c.vocab_size, d)) * 0.02).astype(np.float32)
        self.params["pos_emb"] = (self.rng.standard_normal((c.block_size, d)) * 0.02).astype(np.float32)
        self.params["final_ln_g"] = np.ones((d,), dtype=np.float32)
        self.params["final_ln_b"] = np.zeros((d,), dtype=np.float32)
        self.params["lm_head_w"] = self._weight(d, c.vocab_size)
        self.params["lm_head_b"] = np.zeros((c.vocab_size,), dtype=np.float32)
        ff = c.ff_mult * d
        for i in range(c.n_layer):
            prefix = f"blocks.{i}."
            self.params[prefix + "ln1_g"] = np.ones((d,), dtype=np.float32)
            self.params[prefix + "ln1_b"] = np.zeros((d,), dtype=np.float32)
            self.params[prefix + "qkv_w"] = self._weight(d, 3 * d)
            self.params[prefix + "qkv_b"] = np.zeros((3 * d,), dtype=np.float32)
            self.params[prefix + "proj_w"] = self._weight(d, d)
            self.params[prefix + "proj_b"] = np.zeros((d,), dtype=np.float32)
            self.params[prefix + "ln2_g"] = np.ones((d,), dtype=np.float32)
            self.params[prefix + "ln2_b"] = np.zeros((d,), dtype=np.float32)
            self.params[prefix + "fc_w"] = self._weight(d, ff)
            self.params[prefix + "fc_b"] = np.zeros((ff,), dtype=np.float32)
            self.params[prefix + "fc2_w"] = self._weight(ff, d)
            self.params[prefix + "fc2_b"] = np.zeros((d,), dtype=np.float32)

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward(self, token_ids: Array, with_cache: bool = False):
        ids = np.asarray(token_ids, dtype=np.int64)
        if ids.ndim != 2:
            raise ValueError("token_ids debe tener forma [batch, time]")
        batch, time = ids.shape
        c = self.config
        if time > c.block_size:
            raise ValueError(f"La secuencia ({time}) supera block_size ({c.block_size})")
        if np.any(ids < 0) or np.any(ids >= c.vocab_size):
            raise ValueError("Hay IDs fuera del vocabulario")

        p = self.params
        x = p["tok_emb"][ids] + p["pos_emb"][None, :time, :]
        block_caches = []
        head_dim = c.n_embd // c.n_head
        mask = np.triu(np.ones((time, time), dtype=bool), k=1)[None, None, :, :]

        for i in range(c.n_layer):
            prefix = f"blocks.{i}."
            residual1 = x
            norm1, ln1_cache = _layer_norm(x, p[prefix + "ln1_g"], p[prefix + "ln1_b"])
            qkv = norm1 @ p[prefix + "qkv_w"] + p[prefix + "qkv_b"]
            qkv = qkv.reshape(batch, time, 3, c.n_head, head_dim)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            scores = (q @ k.transpose(0, 1, 3, 2)) / np.sqrt(head_dim)
            scores = np.where(mask, -1e9, scores)
            attention = _softmax(scores, axis=-1)
            context = attention @ v
            context_flat = context.transpose(0, 2, 1, 3).reshape(batch, time, c.n_embd)
            attention_out = context_flat @ p[prefix + "proj_w"] + p[prefix + "proj_b"]
            residual2 = residual1 + attention_out

            norm2, ln2_cache = _layer_norm(residual2, p[prefix + "ln2_g"], p[prefix + "ln2_b"])
            pre_gelu = norm2 @ p[prefix + "fc_w"] + p[prefix + "fc_b"]
            hidden = _gelu(pre_gelu)
            ff_out = hidden @ p[prefix + "fc2_w"] + p[prefix + "fc2_b"]
            x = residual2 + ff_out

            if with_cache:
                block_caches.append({
                    "residual1": residual1,
                    "ln1_cache": ln1_cache,
                    "norm1": norm1,
                    "q": q, "k": k, "v": v,
                    "attention": attention,
                    "context_flat": context_flat,
                    "residual2": residual2,
                    "ln2_cache": ln2_cache,
                    "norm2": norm2,
                    "pre_gelu": pre_gelu,
                    "hidden": hidden,
                })

        final_norm, final_ln_cache = _layer_norm(x, p["final_ln_g"], p["final_ln_b"])
        logits = final_norm @ p["lm_head_w"] + p["lm_head_b"]
        if with_cache:
            return logits, {"ids": ids, "blocks": block_caches, "final_ln_cache": final_ln_cache, "final_norm": final_norm, "hidden_final": x}
        return logits

    def loss_and_gradients(self, token_ids: Array, targets: Array, loss_mask: Array | None = None):
        """Cross-entropy next-token loss; optionally train only selected target positions.

        loss_mask is 1 for assistant response characters and 0 for user prompts,
        role markers and padding/boundary tokens.
        """
        logits, cache = self.forward(token_ids, with_cache=True)
        targets = np.asarray(targets, dtype=np.int64)
        if targets.shape != logits.shape[:2]:
            raise ValueError("targets debe tener forma [batch, time]")
        batch, time, vocab = logits.shape
        if loss_mask is None:
            weights = np.ones((batch, time), dtype=np.float32)
        else:
            weights = np.asarray(loss_mask, dtype=np.float32)
            if weights.shape != (batch, time):
                raise ValueError("loss_mask debe tener forma [batch, time]")
            if np.any(weights < 0) or not np.all(np.isfinite(weights)):
                raise ValueError("loss_mask debe contener pesos finitos no negativos")
        weight_sum = float(weights.sum())
        if weight_sum <= 0:
            raise ValueError("El lote no contiene posiciones objetivo para entrenar")
        probs = _softmax(logits, axis=-1)
        flat_probs = probs.reshape(-1, vocab)
        flat_targets = targets.reshape(-1)
        selected = flat_probs[np.arange(flat_targets.size), flat_targets]
        token_losses = -np.log(np.maximum(selected, 1e-12)).reshape(batch, time)
        loss = float(np.sum(token_losses * weights) / weight_sum)

        dlogits = flat_probs.copy()
        dlogits[np.arange(flat_targets.size), flat_targets] -= 1.0
        dlogits = dlogits.reshape(batch, time, vocab)
        dlogits *= (weights / weight_sum)[..., None]

        p = self.params
        grads = {name: np.zeros_like(value) for name, value in p.items()}
        grads["lm_head_w"] = cache["final_norm"].reshape(-1, self.config.n_embd).T @ dlogits.reshape(-1, vocab)
        grads["lm_head_b"] = dlogits.sum(axis=(0, 1))
        dh = dlogits @ p["lm_head_w"].T
        dh, grads["final_ln_g"], grads["final_ln_b"] = _layer_norm_backward(dh, cache["final_ln_cache"])

        c = self.config
        head_dim = c.n_embd // c.n_head
        for i in reversed(range(c.n_layer)):
            prefix = f"blocks.{i}."
            bc = cache["blocks"][i]
            dresidual2 = dh.copy()
            dff = dh
            grads[prefix + "fc2_w"] = bc["hidden"].reshape(-1, c.ff_mult * c.n_embd).T @ dff.reshape(-1, c.n_embd)
            grads[prefix + "fc2_b"] = dff.sum(axis=(0, 1))
            dhidden = dff @ p[prefix + "fc2_w"].T
            dpre = _gelu_backward(bc["pre_gelu"], dhidden)
            grads[prefix + "fc_w"] = bc["norm2"].reshape(-1, c.n_embd).T @ dpre.reshape(-1, c.ff_mult * c.n_embd)
            grads[prefix + "fc_b"] = dpre.sum(axis=(0, 1))
            dnorm2 = dpre @ p[prefix + "fc_w"].T
            dnorm2, dgamma2, dbeta2 = _layer_norm_backward(dnorm2, bc["ln2_cache"])
            grads[prefix + "ln2_g"] = dgamma2
            grads[prefix + "ln2_b"] = dbeta2
            dresidual2 += dnorm2

            dresidual1 = dresidual2.copy()
            dattention_out = dresidual2
            grads[prefix + "proj_w"] = bc["context_flat"].reshape(-1, c.n_embd).T @ dattention_out.reshape(-1, c.n_embd)
            grads[prefix + "proj_b"] = dattention_out.sum(axis=(0, 1))
            dcontext_flat = dattention_out @ p[prefix + "proj_w"].T
            dcontext = dcontext_flat.reshape(batch, time, c.n_head, head_dim).transpose(0, 2, 1, 3)

            dattention = dcontext @ bc["v"].transpose(0, 1, 3, 2)
            dv = bc["attention"].transpose(0, 1, 3, 2) @ dcontext
            dattention = bc["attention"] * (dattention - np.sum(dattention * bc["attention"], axis=-1, keepdims=True))
            dscores = dattention
            dq = (dscores @ bc["k"]) / np.sqrt(head_dim)
            dk = (dscores.transpose(0, 1, 3, 2) @ bc["q"]) / np.sqrt(head_dim)
            dqkv = np.empty((batch, time, 3, c.n_head, head_dim), dtype=np.float32)
            dqkv[:, :, 0] = dq.transpose(0, 2, 1, 3)
            dqkv[:, :, 1] = dk.transpose(0, 2, 1, 3)
            dqkv[:, :, 2] = dv.transpose(0, 2, 1, 3)
            dqkv_flat = dqkv.reshape(batch, time, 3 * c.n_embd)
            grads[prefix + "qkv_w"] = bc["norm1"].reshape(-1, c.n_embd).T @ dqkv_flat.reshape(-1, 3 * c.n_embd)
            grads[prefix + "qkv_b"] = dqkv_flat.sum(axis=(0, 1))
            dnorm1 = dqkv_flat @ p[prefix + "qkv_w"].T
            dnorm1, dgamma1, dbeta1 = _layer_norm_backward(dnorm1, bc["ln1_cache"])
            grads[prefix + "ln1_g"] = dgamma1
            grads[prefix + "ln1_b"] = dbeta1
            dh = dresidual1 + dnorm1

        np.add.at(grads["tok_emb"], cache["ids"].reshape(-1), dh.reshape(-1, c.n_embd))
        grads["pos_emb"][:time] = dh.sum(axis=0)
        return loss, grads

    def generate(self, token_ids: list[int], max_new_tokens: int = 160, temperature: float = 0.9, top_k: int = 20, stop_id: int | None = None, seed: int | None = None):
        if not token_ids:
            raise ValueError("Se necesita al menos un token de contexto")
        if temperature <= 0:
            raise ValueError("temperature debe ser mayor que cero")
        rng = np.random.default_rng(seed)
        output = list(token_ids)
        for _ in range(max_new_tokens):
            context = output[-self.config.block_size:]
            logits = self.forward(np.asarray([context], dtype=np.int64))[0, -1].astype(np.float64)
            logits /= temperature
            if top_k > 0 and top_k < logits.size:
                cutoff = np.partition(logits, -top_k)[-top_k]
                logits[logits < cutoff] = -np.inf
            probs = _softmax(logits)
            next_id = int(rng.choice(len(probs), p=probs))
            output.append(next_id)
            if stop_id is not None and next_id == stop_id:
                break
        return output

    def save(self, path: str | Path, step: int = 0, optimizer_state: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: value for name, value in self.params.items()}
        payload["__config_json__"] = np.asarray(json.dumps(self.config.to_dict()))
        payload["__step__"] = np.asarray(step, dtype=np.int64)
        if optimizer_state:
            for name, value in optimizer_state.items():
                payload["__opt__" + name] = np.asarray(value)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str | Path):
        path = Path(path)
        with np.load(path, allow_pickle=False) as archive:
            config = ModelConfig.from_dict(json.loads(str(archive["__config_json__"])))
            model = cls(config)
            for name in model.params:
                model.params[name] = archive[name].astype(np.float32, copy=True)
            step = int(archive["__step__"]) if "__step__" in archive else 0
        return model, step
