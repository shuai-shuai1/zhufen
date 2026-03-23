from __future__ import annotations

import numpy as np
from sklearn.preprocessing import RobustScaler

from .adaptive_hdbscan import AdaptiveHDBSCAN
from .noise_handler import NoiseHandler
from .cluster_confidence import ClusterConfidence


class PreclusterModule:
    """
    Stage-1 precluster module:
    physics features -> scaling -> UMAP -> adaptive HDBSCAN -> noise handling.
    """

    def __init__(
        self,
        target_clusters: int = 12,
        noise_strategy: str = "knn_assign",
        confidence_threshold: float = 0.5,
        random_state: int = 42,
    ):
        self.target_clusters = int(target_clusters)
        self.noise_strategy = noise_strategy
        self.confidence_threshold = float(confidence_threshold)
        self.random_state = int(random_state)

        self.scaler = RobustScaler()
        self.reducer = None
        self.clusterer = None

        self.adaptive = AdaptiveHDBSCAN(target_clusters=target_clusters)
        self.noise_handler = NoiseHandler(strategy=noise_strategy)
        self.confidence = ClusterConfidence()

    @staticmethod
    def _safe_pri(toa: np.ndarray) -> np.ndarray:
        pri = np.diff(toa, prepend=toa[0])
        return np.clip(pri, 1e-6, None)

    def _physics_transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] < 5:
            raise ValueError(f"Expected X shape [N,5+] but got {X.shape}")
        toa, rf, pw, pa, doa = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4]
        pri = self._safe_pri(toa)
        feat = np.column_stack(
            [
                (toa - toa.min()) / (toa.std() + 1e-6),
                np.log1p(np.abs(rf)),
                np.log1p(np.abs(pw)),
                pa,
                np.sin(np.deg2rad(doa)),
                np.cos(np.deg2rad(doa)),
                pw / pri,
            ]
        )
        return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    def _build_reducer(self, est_noise: float):
        try:
            import umap
        except ImportError as exc:
            raise ImportError("umap-learn is required for precluster mode. Please install umap-learn.") from exc

        if est_noise < 0.1:
            nn, md, nc, metric = 30, 0.05, 4, "euclidean"
        elif est_noise < 0.35:
            nn, md, nc, metric = 20, 0.08, 3, "cosine"
        else:
            nn, md, nc, metric = 15, 0.12, 2, "cosine"
        return umap.UMAP(
            n_neighbors=int(nn),
            min_dist=float(md),
            n_components=int(nc),
            metric=metric,
            random_state=self.random_state,
        )

    def fit(self, X: np.ndarray, hint_noise_level: float | None = None) -> np.ndarray:
        est_noise = 0.2 if hint_noise_level is None else float(hint_noise_level)
        X_feat = self._physics_transform(X)
        X_scaled = self.scaler.fit_transform(X_feat)
        self.reducer = self._build_reducer(est_noise)
        X_emb = self.reducer.fit_transform(X_scaled)

        self.clusterer, labels = self.adaptive.fit_predict(X_emb, hint_noise_level=est_noise)
        labels = self.noise_handler.handle(X_emb, labels)
        return labels

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.reducer is None or self.clusterer is None:
            raise RuntimeError("PreclusterModule is not fitted. Call fit() first.")
        try:
            import hdbscan
        except ImportError as exc:
            raise ImportError("hdbscan is required for precluster mode.") from exc

        X_feat = self._physics_transform(X)
        X_scaled = self.scaler.transform(X_feat)
        X_emb = self.reducer.transform(X_scaled)

        labels, strengths = hdbscan.approximate_predict(self.clusterer, X_emb)
        labels = self.noise_handler.handle(X_emb, labels)
        confidence = self.confidence.compute(X_emb, labels, strengths)
        return labels.astype(np.int64), confidence.astype(np.float32)

