"""Masked feed-forward network over the disjunctive concept cover relation."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp, ndtr

from .lattice import bitset, induced_edges


def nonlinearity(z, kind):
    if kind == "sigmoid":
        return expit(z)
    if kind == "relu":
        return np.maximum(z, 0)
    if kind == "gelu":
        return z * ndtr(z)
    raise ValueError(f"Unknown activation: {kind}")


def derivative(z, kind):
    if kind == "sigmoid":
        p = expit(z)
        return p * (1 - p)
    if kind == "relu":
        return z > 0
    return ndtr(z) + z * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)


@dataclass
class Layer:
    start: int
    end: int
    mask: np.ndarray
    weight: np.ndarray
    bias: np.ndarray


class ConceptNetwork:
    """Preserve the guide's sparse graph while batching all nodes of one level."""

    def __init__(self, x, y, concepts, activation, init, readout, seed):
        if init not in ("semantic", "random") or readout not in ("maximal", "all"):
            raise ValueError("Invalid initialization or readout")
        rng = np.random.default_rng(seed)
        self.n_inputs = x.shape[1]
        self.activation = activation
        self.concepts = sorted(concepts, key=lambda c: (len(c.intent), c.intent))
        covers = induced_edges(self.concepts)
        self.levels = []
        self.edges = []
        for j, c in enumerate(self.concepts):
            parents = [i for i, b in covers if b == j]
            self.levels.append(1 + max((self.levels[i] for i in parents), default=0))
            inherited = {a for i in parents for a in self.concepts[i].intent}
            self.edges.extend((i, j, bitset(x[:, i]).bit_count() / c.count)
                              for i in c.intent if i not in inherited)
            self.edges.extend((self.n_inputs + i, j, self.concepts[i].count / c.count)
                              for i in parents)
        order = sorted(range(len(self.concepts)), key=lambda j: (self.levels[j], j))
        reindex = {j: i for i, j in enumerate(order)}
        self.concepts = [self.concepts[j] for j in order]
        self.levels = [self.levels[j] for j in order]
        self.edges = [(src if src < self.n_inputs else self.n_inputs + reindex[src - self.n_inputs],
                       reindex[dst], w) for src, dst, w in self.edges]
        terminals = {reindex[j] for j in range(len(order)) if all(a != j for a, _ in covers)}
        masks_by_layer = []
        for depth in sorted(set(self.levels)):
            nodes = np.flatnonzero(np.asarray(self.levels) == depth)
            start, end = int(nodes[0]), int(nodes[-1]) + 1
            sigma = np.zeros((self.n_inputs + start, end - start))
            mask = np.zeros(sigma.shape, dtype=bool)
            for source, dest, value in self.edges:
                if start <= dest < end:
                    mask[source, dest - start] = True
                    sigma[source, dest - start] = value
            masks_by_layer.append((self.n_inputs + start, self.n_inputs + end, mask, sigma))

        self.classes = len(np.unique(y))
        class_bits = [bitset(y == c) for c in range(self.classes)]
        sigma = np.zeros((len(order), self.classes))
        output_mask = np.zeros(sigma.shape, dtype=bool)
        for i, c in enumerate(self.concepts):
            if readout == "all" or i in terminals:
                output_mask[i] = True
                sigma[i] = [(c.extent & cls).bit_count() / c.count for cls in class_bits]
        self.output_mask = output_mask
        if init == "semantic":
            self.output_weight = sigma
        else:
            self.output_weight = rng.normal(0, 0.35, sigma.shape) * output_mask
        self.output_bias = np.log(np.bincount(y) / len(y))
        self.output_initial = self.output_weight.copy()
        self.layers = []
        for start, end, mask, initial in masks_by_layer:
            weight = initial if init == "semantic" else rng.normal(0, 0.55, mask.shape) * mask
            bias = np.full(end - start, -0.25)
            self.layers.append(Layer(start, end, mask, weight, bias))

    @property
    def parameters(self):
        return int(sum(l.mask.sum() + len(l.bias) for l in self.layers) +
                   self.output_mask.sum() + len(self.output_bias))

    def forward(self, x):
        activity = np.zeros((len(x), self.n_inputs + len(self.concepts)))
        activity[:, :self.n_inputs] = x
        pre = []
        for layer in self.layers:
            affine = activity[:, :layer.start] @ layer.weight + layer.bias
            pre.append(affine)
            activity[:, layer.start:layer.end] = nonlinearity(affine, self.activation)
        return activity, pre, activity[:, self.n_inputs:] @ self.output_weight + self.output_bias

    def proba(self, x):
        logits = self.forward(x)[2]
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))

    def fit(self, x, y, epochs=380, lr=0.025, penalty=0.002, validation=None):
        classes = np.eye(self.classes)[y]
        params = [self.output_weight, self.output_bias]
        for layer in self.layers:
            params.extend((layer.weight, layer.bias))
        first = [np.zeros_like(p) for p in params]
        second = [np.zeros_like(p) for p in params]
        history = []
        for step in range(1, epochs + 1):
            activity, pre, logits = self.forward(x)
            log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
            error = (np.exp(log_prob) - classes) / len(y)
            hidden = activity[:, self.n_inputs:]
            gout = (hidden.T @ error + penalty * self.output_weight) * self.output_mask
            gradients = [gout, error.sum(axis=0)]
            upstream = np.zeros_like(activity)
            upstream[:, self.n_inputs:] = error @ self.output_weight.T
            hidden_gradients = []
            for layer, affine in reversed(list(zip(self.layers, pre))):
                dz = upstream[:, layer.start:layer.end] * derivative(affine, self.activation)
                gw = (activity[:, :layer.start].T @ dz + penalty * layer.weight) * layer.mask
                upstream[:, :layer.start] += dz @ layer.weight.T
                hidden_gradients.append((gw, dz.sum(axis=0)))
            for gw, gb in reversed(hidden_gradients):
                gradients.extend([gw, gb])
            step_size = lr * (0.25 + 0.75 * (1 + np.cos(np.pi * (step - 1) / epochs)) / 2)
            for p, g, m, v in zip(params, gradients, first, second):
                m[:] = 0.9 * m + 0.1 * g
                v[:] = 0.999 * v + 0.001 * g * g
                p -= step_size * (m / (1 - 0.9**step)) / (np.sqrt(v / (1 - 0.999**step)) + 1e-8)
            if step == 1 or step % 20 == 0 or step == epochs:
                train_loss = -np.log(np.clip(self.proba(x)[np.arange(len(y)), y], 1e-15, 1)).mean()
                record = {"epoch": step, "train_log_loss": float(train_loss)}
                if validation is not None:
                    xv, yv = validation
                    prob = self.proba(xv)
                    record["val_log_loss"] = float(
                        -np.log(np.clip(prob[np.arange(len(yv)), yv], 1e-15, 1)).mean())
                history.append(record)
        return history

    def edge_table(self):
        result = []
        for source, dest, conditional in self.edges:
            node = self.n_inputs + dest
            layer = next(layer for layer in self.layers if layer.start <= node < layer.end)
            result.append({"source": source, "destination": node, "kind": "hidden",
                           "conditional": conditional, "trained": layer.weight[source, node - layer.start]})
        for i, j in np.argwhere(self.output_mask).tolist():
            result.append({"source": self.n_inputs + i,
                           "destination": self.n_inputs + len(self.concepts) + j, "kind": "readout",
                           "conditional": None, "trained": self.output_weight[i, j]})
        return result

    def save(self, path):
        contents = {"output_mask": self.output_mask, "output_weight": self.output_weight,
                    "output_bias": self.output_bias, "activation": self.activation,
                    "levels": self.levels, "n_inputs": self.n_inputs}
        for i, layer in enumerate(self.layers):
            for name in ("weight", "bias", "mask", "start", "end"):
                contents[f"layer{i}_{name}"] = getattr(layer, name)
        np.savez_compressed(path, **contents)


def predict_checkpoint(path, x):
    """Apply a saved numeric model to an already binarized design matrix."""
    with np.load(path, allow_pickle=False) as data:
        n = int(data["n_inputs"])
        if x.ndim != 2 or x.shape[1] != n:
            raise ValueError(f"Expected a binary matrix with {n} columns")
        activity = np.zeros((len(x), n + len(data["levels"])))
        activity[:, :n] = x
        kind = str(data["activation"])
        for i, _ in enumerate(sorted(set(data["levels"]))):
            start, end = int(data[f"layer{i}_start"]), int(data[f"layer{i}_end"])
            activity[:, start:end] = nonlinearity(
                activity[:, :start] @ data[f"layer{i}_weight"] + data[f"layer{i}_bias"], kind)
        logits = activity[:, n:] @ data["output_weight"] + data["output_bias"]
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
