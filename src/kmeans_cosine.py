"""From-scratch Spherical K-Means Clustering with Cosine Similarity, K-Means++ & Multi-Start Restarts."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class IterationRecord:
    """Stores metrics at each iteration of K-Means."""

    iteration: int
    total_cosine_similarity: float
    cosine_sse: float
    reassigned_count: int


class CosineKMeans:
    """K-Means Clustering using Cosine Similarity (Spherical K-Means).

    Implements:
    - Random or K-Means++ centroid initialization (using Cosine Distance D(x)^2).
    - Multiple restarts (`n_init`) keeping the run with maximum total intra-cluster Cosine Similarity.
    - Assignment step: argmax_k cos(x_i, c_k) = (x_i . c_k) / (||x_i|| * ||c_k||).
    - Update step: normalized spherical centroid c_k = sum(x in C_k) / ||sum(x in C_k)||.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        init_method: str = "kmeans++",
        n_init: int = 5,
        max_iter: int = 100,
        tol: float = 1e-6,
        random_state: int = 42,
    ) -> None:
        self.n_clusters = max(1, n_clusters)
        self.init_method = init_method.lower()
        self.n_init = max(1, n_init)
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

        self.centroids_: Optional[np.ndarray] = None
        self.labels_: Optional[np.ndarray] = None
        self.doc_to_centroid_sims_: Optional[np.ndarray] = None
        self.similarity_matrix_: Optional[np.ndarray] = None
        self.iteration_history_: List[IterationRecord] = []
        self.n_iter_: int = 0
        self.total_cosine_similarity_: float = 0.0
        self.cosine_sse_: float = 0.0

    @staticmethod
    def compute_cosine_similarity_matrix(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Compute pairwise Cosine Similarity matrix between rows of A (N x D) and B (M x D)."""
        norms_a = np.linalg.norm(A, axis=1, keepdims=True)
        norms_b = np.linalg.norm(B, axis=1, keepdims=True)
        norms_a[norms_a == 0.0] = 1.0
        norms_b[norms_b == 0.0] = 1.0
        A_norm = A / norms_a
        B_norm = B / norms_b
        sim = np.dot(A_norm, B_norm.T)
        return np.clip(sim, -1.0, 1.0)

    def _initialize_centroids(self, X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
        """Initialize k centroids using either Random or K-Means++ (Cosine distance squared)."""
        n_samples = X.shape[0]
        if self.init_method != "kmeans++":
            chosen_idx = rng.choice(n_samples, size=k, replace=False)
            return X[chosen_idx].copy()

        centroids = []
        first_idx = int(rng.integers(0, n_samples))
        centroids.append(X[first_idx].copy())

        for _ in range(1, k):
            cent_mat = np.vstack(centroids)
            sims = self.compute_cosine_similarity_matrix(X, cent_mat)
            max_sims = np.max(sims, axis=1)
            cos_dists = np.clip(1.0 - max_sims, 0.0, 2.0)
            weights = cos_dists ** 2
            total_w = float(np.sum(weights))
            if total_w <= 1e-12:
                next_idx = int(rng.integers(0, n_samples))
            else:
                probs = weights / total_w
                next_idx = int(rng.choice(n_samples, p=probs))
            centroids.append(X[next_idx].copy())

        return np.vstack(centroids)

    def _fit_single_run(
        self,
        X_norm: np.ndarray,
        k: int,
        seed: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[IterationRecord], int, float, float]:
        """Execute a single K-Means run and return all convergence artifacts."""
        n_samples, n_features = X_norm.shape
        rng = np.random.default_rng(seed)

        centroids = self._initialize_centroids(X_norm, k, rng)
        prev_labels = np.full(n_samples, -1, dtype=int)
        history: List[IterationRecord] = []
        iters_done = 0

        for it in range(1, self.max_iter + 1):
            sim_matrix = self.compute_cosine_similarity_matrix(X_norm, centroids)
            labels = np.argmax(sim_matrix, axis=1)
            assigned_sims = sim_matrix[np.arange(n_samples), labels]

            total_sim = float(np.sum(assigned_sims))
            cos_sse = float(np.sum(2.0 * np.clip(1.0 - assigned_sims, 0.0, 2.0)))
            reassigned = int(np.sum(labels != prev_labels)) if it > 1 else n_samples

            history.append(
                IterationRecord(
                    iteration=it,
                    total_cosine_similarity=total_sim,
                    cosine_sse=cos_sse,
                    reassigned_count=reassigned,
                )
            )
            iters_done = it

            if it > 1 and np.array_equal(labels, prev_labels):
                break

            new_centroids = np.zeros((k, n_features), dtype=np.float64)
            for c_idx in range(k):
                members = X_norm[labels == c_idx]
                if len(members) > 0:
                    mean_vec = np.mean(members, axis=0)
                    m_norm = float(np.linalg.norm(mean_vec))
                    new_centroids[c_idx] = (mean_vec / m_norm) if m_norm > 0.0 else mean_vec
                else:
                    farthest_idx = int(np.argmin(assigned_sims))
                    new_centroids[c_idx] = X_norm[farthest_idx].copy()

            centroid_shift = float(np.linalg.norm(new_centroids - centroids))
            centroids = new_centroids
            prev_labels = labels.copy()

            if centroid_shift < self.tol:
                break

        final_sim_matrix = self.compute_cosine_similarity_matrix(X_norm, centroids)
        final_labels = np.argmax(final_sim_matrix, axis=1)
        final_assigned_sims = final_sim_matrix[np.arange(n_samples), final_labels]
        final_total_sim = float(np.sum(final_assigned_sims))
        final_cos_sse = float(np.sum(2.0 * np.clip(1.0 - final_assigned_sims, 0.0, 2.0)))

        return (
            centroids,
            final_labels,
            final_assigned_sims,
            history,
            iters_done,
            final_total_sim,
            final_cos_sse,
        )

    def fit(self, X: np.ndarray) -> "CosineKMeans":
        """Run K-Means clustering `n_init` times and keep the best clustering by Cosine Similarity."""
        n_samples, _ = X.shape
        if n_samples == 0:
            raise ValueError("ورودی نمی‌تواند خالی باشد.")

        k = min(self.n_clusters, n_samples)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        X_norm = X / norms

        best_total_sim = -float("inf")
        best_result = None

        for run_i in range(self.n_init):
            res = self._fit_single_run(X_norm, k, seed=self.random_state + run_i)
            if res[5] > best_total_sim:
                best_total_sim = res[5]
                best_result = res

        (
            self.centroids_,
            self.labels_,
            self.doc_to_centroid_sims_,
            self.iteration_history_,
            self.n_iter_,
            self.total_cosine_similarity_,
            self.cosine_sse_,
        ) = best_result

        self.similarity_matrix_ = self.compute_cosine_similarity_matrix(X_norm, X_norm)
        return self

    def get_cluster_top_keywords(
        self,
        vocab_list: List[str],
        top_n: int = 5,
    ) -> Dict[int, List[Tuple[str, float]]]:
        """Return top-N highest weighted TF-IDF terms for each cluster centroid."""
        if self.centroids_ is None or not vocab_list:
            return {}

        top_kw: Dict[int, List[Tuple[str, float]]] = {}
        for c_idx in range(self.centroids_.shape[0]):
            cent_vec = self.centroids_[c_idx]
            sorted_indices = np.argsort(cent_vec)[::-1][:top_n]
            top_kw[c_idx] = [
                (vocab_list[i], float(cent_vec[i]))
                for i in sorted_indices
                if i < len(vocab_list) and cent_vec[i] > 0.0
            ]
        return top_kw

    @staticmethod
    def project_to_2d(X: np.ndarray, centroids: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Project TF-IDF vectors and centroids into 2D space using SVD for visual scatter plotting."""
        n_samples = X.shape[0]
        if n_samples == 0 or X.shape[1] == 0:
            return np.zeros((n_samples, 2)), None

        X_centered = X - np.mean(X, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(X_centered, full_matrices=False)
        n_comp = min(2, vt.shape[0])
        components = vt[:n_comp]

        coords_2d = np.dot(X_centered, components.T)
        if coords_2d.shape[1] == 1:
            coords_2d = np.hstack([coords_2d, np.zeros((n_samples, 1))])

        cent_2d = None
        if centroids is not None and centroids.shape[0] > 0:
            cent_centered = centroids - np.mean(X, axis=0, keepdims=True)
            cent_2d = np.dot(cent_centered, components.T)
            if cent_2d.shape[1] == 1:
                cent_2d = np.hstack([cent_2d, np.zeros((centroids.shape[0], 1))])

        return coords_2d, cent_2d
