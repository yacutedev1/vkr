"""Двухслойный MLP на numpy (forward + ручной backprop)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _xavier(rng: np.random.Generator, fan_in: int, fan_out: int) -> np.ndarray:
    scale = np.sqrt(2.0 / (fan_in + fan_out))
    return rng.normal(0.0, scale, size=(fan_in, fan_out)).astype(np.float64)


@dataclass
class LayerGrads:
    dW: np.ndarray
    db: np.ndarray


class MLP:
    """``y = W1 @ tanh(W0 @ x + b0) + b1`` (и опционально ещё слои)."""

    def __init__(self, sizes: list[int], rng: np.random.Generator) -> None:
        if len(sizes) < 2:
            raise ValueError("sizes must have at least input and output")
        self.sizes = list(sizes)
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
            self.weights.append(_xavier(rng, fan_in, fan_out))
            self.biases.append(np.zeros(fan_out, dtype=np.float64))

    def forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Возвращает выход и список активаций ``[x, h1, ..., y]`` для backprop."""
        a = np.asarray(x, dtype=np.float64)
        if a.ndim == 1:
            a = a.reshape(1, -1)
        acts = [a]
        h = a
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = h @ W + b
            if i < len(self.weights) - 1:
                h = np.tanh(z)
            else:
                h = z
            acts.append(h)
        return h, acts

    def backward(self, acts: list[np.ndarray], d_out: np.ndarray) -> list[LayerGrads]:
        """Градиенты слоёв по ``dL/dy = d_out`` (batch × out)."""
        dout = np.asarray(d_out, dtype=np.float64)
        if dout.ndim == 1:
            dout = dout.reshape(1, -1)
        grads: list[LayerGrads] = []
        for i in range(len(self.weights) - 1, -1, -1):
            h_prev = acts[i]
            dW = h_prev.T @ dout
            db = dout.sum(axis=0)
            grads.append(LayerGrads(dW=dW, db=db))
            if i > 0:
                d_h = dout @ self.weights[i].T
                # d tanh / d z = 1 - tanh^2
                dout = d_h * (1.0 - acts[i] ** 2)
        grads.reverse()
        return grads

    def apply_grads(self, grads: list[LayerGrads], lr: float) -> None:
        for W, b, g in zip(self.weights, self.biases, grads):
            W -= lr * g.dW
            b -= lr * g.db

    def copy_params(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        return [w.copy() for w in self.weights], [b.copy() for b in self.biases]

    def load_params(self, weights: list[np.ndarray], biases: list[np.ndarray]) -> None:
        if len(weights) != len(self.weights) or len(biases) != len(self.biases):
            raise ValueError("param count mismatch")
        for i, (W, b) in enumerate(zip(weights, biases)):
            if W.shape != self.weights[i].shape or b.shape != self.biases[i].shape:
                raise ValueError(f"shape mismatch at layer {i}")
            self.weights[i] = np.asarray(W, dtype=np.float64).copy()
            self.biases[i] = np.asarray(b, dtype=np.float64).copy()
