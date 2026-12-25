"""Clustering Evaluation Metrics: Cosine Silhouette Score, NMI (Normalized Mutual Information), and Elbow Scan."""

from collections import Counter
import math
from typing import Dict, List
import numpy as np

from src.kmeans_cosine import CosineKMeans


class ClusteringEvaluator:
    """Computes internal (Cosine Silhouette, SSE) and external (NMI) clustering evaluation metrics."""

    @staticmethod
    def compute_cosine_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
        """Compute mean Silhouette Coefficient using Cosine Distance: d(u, v) = 1 - cos(u, v)."""
        n = len(labels)
        unique_clusters = np.unique(labels)
        if n <= 2 or len(unique_clusters) <= 1 or len(unique_clusters) >= n:
            return 0.0

        sim_mat = CosineKMeans.compute_cosine_similarity_matrix(X, X)
        dist_mat = np.clip(1.0 - sim_mat, 0.0, 2.0)

        sil_scores: List[float] = []
        for i in range(n):
            own_c = labels[i]
            own_mask = (labels == own_c)
            own_count = int(np.sum(own_mask))

            if own_count <= 1:
                sil_scores.append(0.0)
                continue

            a_i = float(np.sum(dist_mat[i, own_mask]) / (own_count - 1))

            b_i = float("inf")
            for other_c in unique_clusters:
                if other_c == own_c:
                    continue
                other_mask = (labels == other_c)
                if np.any(other_mask):
                    dist_other = float(np.mean(dist_mat[i, other_mask]))
                    if dist_other < b_i:
                        b_i = dist_other

            denom = max(a_i, b_i)
            s_i = ((b_i - a_i) / denom) if denom > 0.0 else 0.0
            sil_scores.append(s_i)

        return float(np.mean(sil_scores)) if sil_scores else 0.0

    @staticmethod
    def compute_nmi(true_labels: List[str], cluster_labels: List[int]) -> float:
        """Compute Normalized Mutual Information: NMI(X, Y) = I(X, Y) / sqrt(H(X) * H(Y))."""
        n = len(true_labels)
        if n == 0 or len(true_labels) != len(cluster_labels):
            return 0.0

        x_counts = Counter(true_labels)
        y_counts = Counter(cluster_labels)
        xy_counts = Counter(zip(true_labels, cluster_labels))

        h_x = -sum((c / n) * math.log2(c / n) for c in x_counts.values() if c > 0)
        h_y = -sum((c / n) * math.log2(c / n) for c in y_counts.values() if c > 0)

        if h_x <= 1e-12 or h_y <= 1e-12:
            return 1.0 if h_x == h_y else 0.0

        mi = 0.0
        for (x_val, y_val), cnt in xy_counts.items():
            p_xy = cnt / n
            p_x = x_counts[x_val] / n
            p_y = y_counts[y_val] / n
            if p_xy > 0:
                mi += p_xy * math.log2(p_xy / (p_x * p_y))

        return float(np.clip(mi / math.sqrt(h_x * h_y), 0.0, 1.0))

    @classmethod
    def run_elbow_and_silhouette_scan(
        cls,
        X: np.ndarray,
        max_k: int = 8,
        init_method: str = "kmeans++",
        random_state: int = 42,
    ) -> List[Dict[str, float]]:
        """Evaluate K = 2 .. max_k to help find optimal number of clusters."""
        n = X.shape[0]
        upper_k = min(max_k, n - 1)
        if upper_k < 2:
            return []

        results: List[Dict[str, float]] = []
        for k in range(2, upper_k + 1):
            km = CosineKMeans(n_clusters=k, init_method=init_method, n_init=3, random_state=random_state)
            km.fit(X)
            sil = cls.compute_cosine_silhouette(X, km.labels_)
            results.append(
                {
                    "K": k,
                    "Cosine SSE": round(km.cosine_sse_, 4),
                    "Total Cosine Similarity": round(km.total_cosine_similarity_, 4),
                    "Silhouette Score": round(sil, 4),
                }
            )
        return results
