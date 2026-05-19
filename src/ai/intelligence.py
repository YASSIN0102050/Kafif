"""
Meta-learning intelligence: hybrid Random Forest + LSTM ensemble and
cognitive load estimation from interaction dynamics.

All training and inference are designed for **on-device, zero-knowledge**
operation: raw keystroke timings and voice metadata never leave the local
process; optional federated hooks aggregate only minimal gradients or
scalar summaries (not implemented here — privacy contract preserved).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InteractionSample:
    """
    One labeled window of learner behavior.

    Attributes
    ----------
    inter_key_latencies_ms:
        Sequence of deltas between successive key events (Key-Flight Dynamics).
    error_correction_latency_ms:
        Time from erroneous key to successful correction (0 if none).
    voice_command_hesitation_ms:
        Silence gap before issuing a voice command (0 if N/A).
    label_frustrated:
        Binary supervision: 1 if expert-labeled frustration / disengagement.
    """

    inter_key_latencies_ms: Sequence[float]
    error_correction_latency_ms: float
    voice_command_hesitation_ms: float
    label_frustrated: int


class TypingDynamicsFeatureExtractor:
    """
    Maps raw timing streams into a fixed-length feature vector for static models.

    Feature vector (12 dimensions)
    ------------------------------
    0-3: log-moments of inter-key latency — mean, std, skew proxy, max.
    4-6: percentiles p25, p50, p90 of latencies.
    7: log1p(error_correction_latency_ms).
    8: log1p(voice_command_hesitation_ms).
    9-11: burstiness: fraction of latencies <50ms, 50–200ms, >200ms.

    Complexity
    ----------
    ``transform_one``: O(n) for n = len(latencies).
    ``transform_batch``: O(m * n̄) for m samples, average sequence length n̄.
    """

    def transform_one(self, sample: InteractionSample) -> NDArray[np.float64]:
        lat = np.asarray(sample.inter_key_latencies_ms, dtype=np.float64)
        if lat.size == 0:
            lat = np.array([0.0], dtype=np.float64)
        log_lat = np.log1p(np.clip(lat, 0.0, None))
        mean_l = float(np.mean(log_lat))
        std_l = float(np.std(log_lat))
        skew_p = float(np.mean(((log_lat - mean_l) / (std_l + 1e-6)) ** 3))
        p25, p50, p90 = np.percentile(lat, [25, 50, 90])
        b_fast = float(np.mean(lat < 50.0))
        b_mid = float(np.mean((lat >= 50.0) & (lat <= 200.0)))
        b_slow = float(np.mean(lat > 200.0))
        feats = np.array(
            [
                mean_l,
                std_l,
                skew_p,
                float(np.max(log_lat)),
                float(np.log1p(p25)),
                float(np.log1p(p50)),
                float(np.log1p(p90)),
                math.log1p(max(0.0, sample.error_correction_latency_ms)),
                math.log1p(max(0.0, sample.voice_command_hesitation_ms)),
                b_fast,
                b_mid,
                b_slow,
            ],
            dtype=np.float64,
        )
        return feats

    def transform_batch(self, samples: Sequence[InteractionSample]) -> NDArray[np.float64]:
        return np.stack([self.transform_one(s) for s in samples], axis=0)


class _TorchLSTMBackend:
    """Thin optional backend; keeps imports lazy for environments without torch."""

    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        import torch
        from torch import nn

        self._torch = torch

        class _Net(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
                self.head = nn.Linear(hidden_dim, 1)

            def forward(self, x: "torch.Tensor") -> "torch.Tensor":
                out, _ = self.lstm(x)
                return self.head(out[:, -1, :])

        self._net = _Net()
        self._device = torch.device("cpu")
        self._net.to(self._device)

    def fit(
        self,
        sequences: list[NDArray[np.float64]],
        labels: NDArray[np.float64],
        epochs: int = 40,
        lr: float = 1e-2,
    ) -> None:
        torch = self._torch
        self._net.train()
        opt = torch.optim.Adam(self._net.parameters(), lr=lr)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        for _ in range(epochs):
            total_loss = 0.0
            for seq, y in zip(sequences, labels, strict=False):
                x = torch.tensor(seq, dtype=torch.float32, device=self._device).unsqueeze(0)
                target = torch.tensor([[y]], dtype=torch.float32, device=self._device)
                logits = self._net(x)
                loss = loss_fn(logits, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss.detach().cpu().item())
            if total_loss < 1e-3:
                break

    def predict_proba_last(self, seq: NDArray[np.float64]) -> float:
        torch = self._torch
        self._net.eval()
        with torch.no_grad():
            x = torch.tensor(seq, dtype=torch.float32, device=self._device).unsqueeze(0)
            logit = self._net(x)
            return float(torch.sigmoid(logit).squeeze().cpu().numpy())


class HybridCognitiveModel:
    """
    Hybrid ensemble: **Random Forest** on static features + **LSTM** on temporal
    normalized latency sequences (optional torch); sklearn **MLP** fallback when
    torch is unavailable so the module remains importable in minimal CI images.

    Final score (frustration probability):

    .. math::

        p = \\sigma\\big(w_{RF} z_{RF} + w_{LSTM} z_{LSTM} + b\\big)

    where z_* are logits from sub-models and weights are trainable or fixed
    (default equal mixing in probability space).

    Complexity
    ----------
    ``fit``: O(T · n_trees · n log n) for RF on N samples (sklearn implementation
    dependent); LSTM training O(epochs · N · L · h^2) for sequence length L and
    hidden h; overall dominated by the larger term.
    ``predict_frustration_proba``: O(n_trees · d) + O(L · h^2) for depth d
    feature dim and sequence length L.
    """

    def __init__(
        self,
        n_estimators: int = 200,
        lstm_hidden: int = 32,
        random_state: int = 42,
    ) -> None:
        self._rf = RandomForestClassifier(
            n_estimators=n_estimators,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )
        self._static_extractor = TypingDynamicsFeatureExtractor()
        self._lstm: Optional[_TorchLSTMBackend] = None
        self._mlp_fallback: Optional[MLPClassifier] = None
        self._lstm_hidden = lstm_hidden
        self._weights = (0.55, 0.45)  # RF, sequence branch

    def _build_sequence_matrix(self, sample: InteractionSample) -> NDArray[np.float64]:
        lat = np.asarray(sample.inter_key_latencies_ms, dtype=np.float64)
        if lat.size == 0:
            lat = np.zeros(1, dtype=np.float64)
        mu = float(np.mean(lat)) + 1e-6
        seq = (lat / mu).reshape(-1, 1)
        return seq

    def fit(self, samples: Sequence[InteractionSample]) -> None:
        X_static = self._static_extractor.transform_batch(samples)
        y = np.array([s.label_frustrated for s in samples], dtype=np.int64)
        self._rf.fit(X_static, y)

        seqs = [self._build_sequence_matrix(s) for s in samples]
        y_f = y.astype(np.float64)
        try:
            self._lstm = _TorchLSTMBackend(input_dim=1, hidden_dim=self._lstm_hidden)
            self._lstm.fit(seqs, y_f)
            self._mlp_fallback = None
        except ImportError:
            logger.info("torch not installed; using MLP on pooled sequence stats for temporal branch")
            self._lstm = None
            pooled = np.stack(
                [
                    np.array(
                        [
                            float(np.mean(s)),
                            float(np.std(s)),
                            float(np.max(s)),
                            float(len(s)),
                        ],
                        dtype=np.float64,
                    )
                    for s in seqs
                ],
                axis=0,
            )
            self._mlp_fallback = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                max_iter=1200,
                tol=1e-3,
                random_state=42,
            )
            self._mlp_fallback.fit(pooled, y)

    def predict_frustration_proba(self, sample: InteractionSample) -> float:
        x_static = self._static_extractor.transform_one(sample).reshape(1, -1)
        rf_p = float(self._rf.predict_proba(x_static)[0, 1])
        seq = self._build_sequence_matrix(sample)
        if self._lstm is not None:
            lstm_p = self._lstm.predict_proba_last(seq)
        elif self._mlp_fallback is not None:
            pooled = np.array(
                [
                    [
                        float(np.mean(seq)),
                        float(np.std(seq)),
                        float(np.max(seq)),
                        float(len(seq)),
                    ]
                ],
                dtype=np.float64,
            )
            lstm_p = float(self._mlp_fallback.predict_proba(pooled)[0, 1])
        else:
            lstm_p = rf_p
        w_rf, w_seq = self._weights
        z = w_rf * rf_p + w_seq * lstm_p
        return float(1.0 / (1.0 + math.exp(-5.0 * (z - 0.5))))


class CognitiveLoadQuantifier:
    r"""
    Computes a **Cognitive Load Index (CLI)** in :math:`[0,1]` from interaction
    telemetry and model-estimated frustration.

    Definition
    ----------

    Let :math:`\bar{d}` be mean inter-key latency (ms), :math:`c` error-correction
    latency (ms), :math:`h` voice hesitation (ms), and :math:`\hat{f}` hybrid
    frustration probability. With saturation scales
    :math:`\tau_d,\tau_c,\tau_h > 0`:

    .. math::

        \text{CLI} = \mathrm{clip}\Big(
            \alpha_d \tanh\frac{\bar{d}}{\tau_d}
            + \alpha_c \tanh\frac{c}{\tau_c}
            + \alpha_h \tanh\frac{h}{\tau_h}
            + \alpha_f \hat{f},\ 0,\ 1\Big)

    Default weights sum to 1 and emphasize sustained typing cost plus model signal.

    **Routing policy:** if CLI exceeds ``threshold``, the curriculum controller
    should insert a micro-break module or simplify the next objective (caller-side).

    Complexity
    ----------
    ``compute``: O(n) for mean latency over n samples in the window; otherwise O(1).
    """

    def __init__(
        self,
        tau_d: float = 180.0,
        tau_c: float = 900.0,
        tau_h: float = 1200.0,
        alpha_d: float = 0.25,
        alpha_c: float = 0.2,
        alpha_h: float = 0.15,
        alpha_f: float = 0.4,
        threshold: float = 0.72,
    ) -> None:
        self.tau_d = tau_d
        self.tau_c = tau_c
        self.tau_h = tau_h
        self.alpha_d = alpha_d
        self.alpha_c = alpha_c
        self.alpha_h = alpha_h
        self.alpha_f = alpha_f
        self.threshold = threshold

    def compute(self, sample: InteractionSample, frustration_proba: float) -> float:
        lat = np.asarray(sample.inter_key_latencies_ms, dtype=np.float64)
        d_bar = float(np.mean(lat)) if lat.size else 0.0
        c = max(0.0, sample.error_correction_latency_ms)
        h = max(0.0, sample.voice_command_hesitation_ms)
        cli = (
            self.alpha_d * math.tanh(d_bar / self.tau_d)
            + self.alpha_c * math.tanh(c / self.tau_c)
            + self.alpha_h * math.tanh(h / self.tau_h)
            + self.alpha_f * frustration_proba
        )
        return float(max(0.0, min(1.0, cli)))

    def should_reroute(self, cli: float) -> bool:
        return cli >= self.threshold


def federated_scalar_summary(local_metrics: dict[str, float]) -> dict[str, float]:
    """
    Produce a minimal, non-identifying summary for optional federation uplink.

    Only aggregates pre-computed scalars (never raw key logs).

    Time: O(k) for k metric keys.
    """
    allowed = {"mean_cli", "mean_frustration_proba", "session_minutes"}
    return {k: float(v) for k, v in local_metrics.items() if k in allowed}
