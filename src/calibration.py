"""Few-shot feature calibration (L2 logistic regression + temperature scaling)."""
import numpy as np

from .search import concept_alignment, path_concept_coverage, path_quality


def extract_features(path, retrieval_feats, query_concepts, max_hops=3, query_seq=None):
    """Observable features only; no ground-truth labels are used at inference."""
    if not path:
        return np.zeros(8, dtype=float)
    docs = [e["doc_id"] for e in path]
    scores = [retrieval_feats.get(d, {}).get("score", 0.0) for d in docs]
    gloss = [retrieval_feats.get(d, {}).get("gloss_overlap", 0.0) for d in docs]
    ents = [retrieval_feats.get(d, {}).get("entity_hit", 0.0) for d in docs]
    ranked = sorted(retrieval_feats.values(), key=lambda x: x["score"], reverse=True)
    margin = (ranked[0]["score"] - ranked[1]["score"]) if len(ranked) > 1 else ranked[0]["score"]
    align = concept_alignment(query_seq or [], [e["gloss_en"] for e in path])
    return np.array([
        path_quality(path, query_concepts, max_hops, query_seq),
        float(np.mean(scores)),
        float(np.min(scores)),
        path_concept_coverage(path, query_concepts),
        float(np.mean(gloss)),
        float(np.mean(ents)),
        float(margin),
        float(align),
    ], dtype=float)


def sigmoid(x):
    x = np.clip(x, -30, 30)
    return 1.0 / (1.0 + np.exp(-x))


class FeatureCalibrator:
    def __init__(self, lr=0.05, epochs=80, l2=0.1, seed=2026):
        self.lr, self.epochs, self.l2, self.seed = lr, epochs, l2, seed
        self.w = None
        self.b = 0.0
        self.temperature = 1.0
        self.mu, self.sd = None, None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if len(X) < 2 or len(np.unique(y)) < 2:
            self.w = np.zeros(X.shape[1])
            self.b = float(np.mean(y)) if len(y) else 0.5
            self.mu, self.sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
            return self
        self.mu, self.sd = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
        Z = (X - self.mu) / self.sd
        rng = np.random.default_rng(self.seed)
        self.w = rng.normal(0, 0.05, size=Z.shape[1])
        self.b = 0.0
        for _ in range(self.epochs):
            logits = Z @ self.w + self.b
            err = sigmoid(logits) - y
            grad_w = Z.T @ err / len(y) + self.l2 * self.w
            grad_b = float(np.mean(err))
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        # temperature scaling on the calibration set
        logits = Z @ self.w + self.b
        best_t, best_loss = 1.0, float("inf")
        for t in np.linspace(0.4, 3.0, 27):
            p = sigmoid(logits / t)
            loss = float(np.mean((p - y) ** 2))
            if loss < best_loss:
                best_t, best_loss = float(t), loss
        self.temperature = max(best_t, 0.4)
        return self

    def predict_proba(self, X):
        if self.w is None:
            return 0.5
        Z = (np.asarray(X, dtype=float) - self.mu) / self.sd
        return float(sigmoid((Z @ self.w + self.b) / self.temperature))


def brier_score(probs, labels):
    if not probs:
        return 0.0
    return float(np.mean((np.asarray(probs) - np.asarray(labels)) ** 2))


def expected_calibration_error(probs, labels, bins=5):
    if not probs:
        return 0.0
    p, y = np.asarray(probs), np.asarray(labels)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(ece)
