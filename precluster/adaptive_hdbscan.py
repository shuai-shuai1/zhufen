from __future__ import annotations

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import RobustScaler


class AdaptiveHDBSCAN:
    """Select HDBSCAN params according to estimated noise level."""

    def __init__(self, target_clusters: int = 12):
        self.target_clusters = int(target_clusters)

    def _candidate_params(self, est_noise: float) -> dict[str, list[int]]:
        if est_noise < 0.1:
            return {"min_cluster_sizes": [10, 14, 20], "min_samples": [1, 2, 5]}
        if est_noise < 0.35:
            return {"min_cluster_sizes": [14, 20, 28], "min_samples": [2, 5, 8]}
        return {"min_cluster_sizes": [20, 30, 40], "min_samples": [5, 8, 12]}

    def _score_labels(self, labels: np.ndarray) -> float:
        labels = np.asarray(labels)
        mask = labels >= 0
        if not np.any(mask):
            return -1e9
        clean_labels = labels[mask]
        n_clusters = len(np.unique(clean_labels))
        if n_clusters <= 1:
            return -1e9
        noise_ratio = float(np.mean(labels == -1))
        cluster_penalty = abs(n_clusters - self.target_clusters)
        return -cluster_penalty * 8.0 - noise_ratio * 2.0

    def fit_predict(self, X_emb: np.ndarray, hint_noise_level: float | None = None):
        try:
            import hdbscan
        except ImportError as exc:
            raise ImportError("hdbscan is required for precluster mode. Please install hdbscan.") from exc

        est_noise = 0.2 if hint_noise_level is None else float(hint_noise_level)
        params = self._candidate_params(est_noise)
        X_scaled = RobustScaler().fit_transform(np.asarray(X_emb, dtype=np.float32))

        best_clusterer = None
        best_labels = None
        best_score = -1e12

        for mcs in params["min_cluster_sizes"]:
            for ms in params["min_samples"]:
                clusterer = hdbscan.HDBSCAN(
                    min_cluster_size=int(mcs),
                    min_samples=int(ms),
                    prediction_data=True,
                )
                labels = clusterer.fit_predict(X_scaled)
                score = self._score_labels(labels)
                if score > best_score:
                    best_score = score
                    best_clusterer = clusterer
                    best_labels = labels

        if best_clusterer is None or best_labels is None:
            fallback = hdbscan.HDBSCAN(min_cluster_size=20, min_samples=5, prediction_data=True)
            best_labels = fallback.fit_predict(X_scaled)
            best_clusterer = fallback
        return best_clusterer, best_labels

