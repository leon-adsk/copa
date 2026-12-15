"""
Anomaly Detection Models of Varying Complexity (AP2 & AP3 - Research Question 1).

Implements the four model families named in the COPA-DATA project description:
1. Statistical baseline: EWMA-smoothed z-scores
2. Isolation Forest: scikit-learn `IsolationForest` on standardized variables
3. Autoencoder (AE): PyTorch MLP reconstruction autoencoder
4. LSTM: PyTorch LSTM next-step forecaster

PyTorch and scikit-learn are required. There are deliberately no substitute
implementations: if a library is missing or a model fails, the error surfaces instead of
results silently coming from a different method.

All detectors learn "normal" from the training data they are given. Filter the training
data to one machine state (e.g. PackML Execute) before fitting, because the process
signals of M7 depend strongly on the state.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest


def _mean_std(X_train: Sequence[Sequence[float]]) -> Tuple[List[float], List[float]]:
    n_samples = len(X_train)
    n_features = len(X_train[0])
    means = [sum(row[j] for row in X_train) / n_samples for j in range(n_features)]
    stds = [
        max(1e-4, math.sqrt(sum((row[j] - means[j]) ** 2 for row in X_train) / max(1, n_samples - 1)))
        for j in range(n_features)
    ]
    return means, stds


def _standardize(X: Sequence[Sequence[float]], means: List[float], stds: List[float]) -> List[List[float]]:
    return [[(row[j] - means[j]) / stds[j] for j in range(len(means))] for row in X]


def _smooth(raw: List[float], weight: float) -> List[float]:
    smoothed: List[float] = []
    cur = raw[0] if raw else 0.0
    for val in raw:
        cur = weight * val + (1.0 - weight) * cur
        smoothed.append(cur)
    return smoothed


def _threshold(train_scores: List[float], quantile: float, margin: float) -> float:
    s = sorted(train_scores)
    return s[min(len(s) - 1, int(len(s) * quantile))] * margin


class StatisticalEWMAZScoreDetector:
    """
    Level 1 baseline: EWMA control chart on z-scores.
    Learns the mean and standard deviation of each variable from healthy training data.
    The score is the root mean square of the EWMA-smoothed z-scores.
    """

    def __init__(self, alpha: float = 0.05, threshold_quantile: float = 0.998):
        self.alpha = alpha
        self.threshold_quantile = threshold_quantile
        self.means: List[float] = []
        self.stds: List[float] = []
        self.threshold: float = 3.5

    def fit(self, X_train: Sequence[Sequence[float]]) -> "StatisticalEWMAZScoreDetector":
        self.means, self.stds = _mean_std(X_train)
        self.threshold = _threshold(self.score_samples(X_train), self.threshold_quantile, 1.25)
        return self

    def score_samples(self, X: Sequence[Sequence[float]]) -> List[float]:
        n_features = len(self.means)
        ewma_z = [0.0] * n_features
        scores: List[float] = []
        for row in X:
            rms_sq = 0.0
            for j in range(n_features):
                z = (row[j] - self.means[j]) / self.stds[j]
                ewma_z[j] = self.alpha * z + (1.0 - self.alpha) * ewma_z[j]
                rms_sq += ewma_z[j] ** 2
            scores.append(math.sqrt(rms_sq / n_features))
        return scores

    def predict(self, X: Sequence[Sequence[float]]) -> Tuple[List[int], List[float]]:
        scores = self.score_samples(X)
        return [1 if s > self.threshold else 0 for s in scores], scores


class IsolationForestDetector:
    """
    Level 2 ML model: scikit-learn Isolation Forest on standardized process variables.
    """

    def __init__(self, n_trees: int = 60, max_samples: int = 256, threshold_quantile: float = 0.995,
                 seed: int = 42):
        self.n_trees = n_trees
        self.max_samples = max_samples
        self.threshold_quantile = threshold_quantile
        self.seed = seed
        self.means: List[float] = []
        self.stds: List[float] = []
        self.threshold: float = 0.6
        self._sk_model: IsolationForest | None = None

    def fit(self, X_train: Sequence[Sequence[float]]) -> "IsolationForestDetector":
        self.means, self.stds = _mean_std(X_train)
        X_std = _standardize(X_train, self.means, self.stds)
        self._sk_model = IsolationForest(n_estimators=self.n_trees, max_samples=min(self.max_samples, len(X_std)),
                                         random_state=self.seed)
        self._sk_model.fit(X_std)
        self.threshold = _threshold(self.score_samples(X_train), self.threshold_quantile, 1.03)
        return self

    def score_samples(self, X: Sequence[Sequence[float]]) -> List[float]:
        X_std = _standardize(X, self.means, self.stds)
        raw = [-float(v) for v in self._sk_model.score_samples(X_std)]
        return _smooth(raw, 0.15)  # light smoothing against point jitter

    def predict(self, X: Sequence[Sequence[float]]) -> Tuple[List[int], List[float]]:
        scores = self.score_samples(X)
        return [1 if s > self.threshold else 0 for s in scores], scores


class AutoencoderDetector:
    """
    Level 3 deep learning model: PyTorch MLP reconstruction autoencoder.
    Learns a low-dimensional representation of healthy, coupled process variables.
    Anomalies that break the couplings produce a high reconstruction error.
    """

    def __init__(self, latent_dim: int = 3, epochs: int = 15, threshold_quantile: float = 0.995, seed: int = 42):
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.threshold_quantile = threshold_quantile
        self.seed = seed
        self.means: List[float] = []
        self.stds: List[float] = []
        self.threshold: float = 1.0
        self._torch_net: nn.Sequential | None = None

    def fit(self, X_train: Sequence[Sequence[float]]) -> "AutoencoderDetector":
        self.means, self.stds = _mean_std(X_train)
        X_std = _standardize(X_train, self.means, self.stds)
        n_features = len(self.means)

        torch.manual_seed(self.seed)
        hidden = max(self.latent_dim + 2, n_features * 2)
        net = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_features),
        )
        optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
        criterion = nn.MSELoss()
        tensor_x = torch.tensor(X_std[::2], dtype=torch.float32)
        batch_size = 256
        net.train()
        for _ in range(self.epochs):
            for i in range(0, len(tensor_x), batch_size):
                batch = tensor_x[i : i + batch_size]
                optimizer.zero_grad()
                loss = criterion(net(batch), batch)
                loss.backward()
                optimizer.step()
        net.eval()
        self._torch_net = net

        self.threshold = _threshold(self.score_samples(X_train), self.threshold_quantile, 1.35)
        return self

    def score_samples(self, X: Sequence[Sequence[float]]) -> List[float]:
        X_std = _standardize(X, self.means, self.stds)
        with torch.no_grad():
            tx = torch.tensor(X_std, dtype=torch.float32)
            mse = torch.mean((tx - self._torch_net(tx)) ** 2, dim=1).tolist()
        return _smooth([float(v) for v in mse], 0.10)

    def predict(self, X: Sequence[Sequence[float]]) -> Tuple[List[int], List[float]]:
        scores = self.score_samples(X)
        return [1 if s > self.threshold else 0 for s in scores], scores


class TemporalLSTMDetector:
    """
    Level 4 sequence model: PyTorch LSTM next-step forecaster.
    Predicts each sample from the previous `seq_len` samples; the anomaly score is the
    forecast error. The first `seq_len` samples get a score of 0.
    """

    def __init__(self, seq_len: int = 10, hidden_dim: int = 16, epochs: int = 10, threshold_quantile: float = 0.995,
                 seed: int = 42):
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.threshold_quantile = threshold_quantile
        self.seed = seed
        self.means: List[float] = []
        self.stds: List[float] = []
        self.threshold: float = 1.0
        self._torch_lstm: nn.LSTM | None = None
        self._torch_head: nn.Linear | None = None

    def fit(self, X_train: Sequence[Sequence[float]]) -> "TemporalLSTMDetector":
        self.means, self.stds = _mean_std(X_train)
        X_std = _standardize(X_train, self.means, self.stds)
        n_features = len(self.means)

        torch.manual_seed(self.seed)
        lstm = nn.LSTM(input_size=n_features, hidden_size=self.hidden_dim, num_layers=1, batch_first=True)
        head = nn.Linear(self.hidden_dim, n_features)
        optimizer = torch.optim.Adam(list(lstm.parameters()) + list(head.parameters()), lr=3e-3)
        criterion = nn.MSELoss()

        # Stride-4 training sequences for fast training
        seqs, targets = [], []
        for i in range(self.seq_len, len(X_std), 4):
            seqs.append(X_std[i - self.seq_len : i])
            targets.append(X_std[i])
        tx = torch.tensor(seqs, dtype=torch.float32)
        ty = torch.tensor(targets, dtype=torch.float32)

        batch_size = 256
        for _ in range(self.epochs):
            for i in range(0, len(tx), batch_size):
                bx, by = tx[i : i + batch_size], ty[i : i + batch_size]
                optimizer.zero_grad()
                out, _ = lstm(bx)
                loss = criterion(head(out[:, -1, :]), by)
                loss.backward()
                optimizer.step()
        self._torch_lstm = lstm.eval()
        self._torch_head = head.eval()

        self.threshold = _threshold(self.score_samples(X_train), self.threshold_quantile, 1.30)
        return self

    def score_samples(self, X: Sequence[Sequence[float]]) -> List[float]:
        X_std = _standardize(X, self.means, self.stds)
        raw = [0.0] * self.seq_len
        seqs = [X_std[i - self.seq_len : i] for i in range(self.seq_len, len(X_std))]
        if seqs:
            with torch.no_grad():
                tx = torch.tensor(seqs, dtype=torch.float32)
                ty = torch.tensor(X_std[self.seq_len :], dtype=torch.float32)
                preds = []
                for i in range(0, len(tx), 1024):
                    out, _ = self._torch_lstm(tx[i : i + 1024])
                    preds.append(self._torch_head(out[:, -1, :]))
                mse = torch.mean((ty - torch.cat(preds, dim=0)) ** 2, dim=1).tolist()
            raw.extend(float(v) for v in mse)
        return _smooth(raw[: len(X_std)], 0.08)

    def predict(self, X: Sequence[Sequence[float]]) -> Tuple[List[int], List[float]]:
        scores = self.score_samples(X)
        return [1 if s > self.threshold else 0 for s in scores], scores
