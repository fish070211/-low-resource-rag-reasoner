"""Contrastive retrieval augmentation with hard negatives and InfoNCE re-ranking."""
import numpy as np

import config
from .calibration import sigmoid


class ContrastiveReranker:
    """Linear re-ranker trained to separate supported paths from hallucinated chains."""

    def __init__(self, temperature=0.5, epochs=config.CONTRASTIVE_EPOCHS,
                 lr=config.CONTRASTIVE_LR, l2=1e-3, seed=config.SEED):
        self.temperature = temperature
        self.epochs = epochs
        self.lr = lr
        self.l2 = l2
        self.seed = seed
        self.w = None
        self.mu, self.sd = None, None
        self.mid, self.scale = 0.0, 1.0

    def fit(self, positives, negatives):
        P = np.asarray(positives, dtype=float)
        N = np.asarray(negatives, dtype=float)
        if len(P) == 0 or len(N) == 0 or P.shape[1] != N.shape[1]:
            self.w = np.zeros(P.shape[1] if len(P) else 8)
            self.mu = np.zeros_like(self.w)
            self.sd = np.ones_like(self.w)
            return self
        X = np.vstack([P, N])
        self.mu, self.sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
        Zp, Zn = (P - self.mu) / self.sd, (N - self.mu) / self.sd
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0, 0.05, size=Zp.shape[1])
        for _ in range(self.epochs):
            self.w -= self.lr * (self._exact_grad(Zp, Zn) + self.l2 * self.w)
        sp, sn = Zp @ self.w, Zn @ self.w
        self.mid = float((sp.mean() + sn.mean()) / 2.0)
        self.scale = float(max((sp.std() + sn.std()) / 2.0, 0.5))
        return self

    def _exact_grad(self, Zp, Zn):
        """Exact gradient of InfoNCE: -E[grad log exp(s(p)/tau)/(exp(s(p)/tau)+sum exp(s(n)/tau))]."""
        tau = self.temperature
        sp = (Zp @ self.w) / tau
        sn = (Zn @ self.w) / tau
        g = np.zeros_like(self.w)
        for i in range(len(Zp)):
            logits = np.concatenate([[sp[i]], sn])
            logits -= logits.max()
            e = np.exp(logits)
            q = e / e.sum()
            # d/dw [-log q_0] = -(Zp_i - sum_j q_j Z_j) / tau
            weighted = q[0] * Zp[i] + (q[1:] @ Zn) if len(Zn) else q[0] * Zp[i]
            g += -(Zp[i] - weighted) / tau
        return g / max(len(Zp), 1)

    def score(self, features):
        if self.w is None:
            return 0.0
        z = (np.asarray(features, dtype=float) - self.mu) / self.sd
        return float((z @ self.w - self.mid) / self.scale)

    def hallucination_risk(self, features):
        return float(1.0 - sigmoid(self.score(features)))
