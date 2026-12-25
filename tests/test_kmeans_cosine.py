"""Unit tests verifying TF-IDF, Spherical K-Means (Cosine Similarity), K-Means++, Silhouette, NMI, and UI."""

import numpy as np
import pytest
from src.text_processor import PureNumpyTfidfVectorizer, TextDatasetLoader
from src.kmeans_cosine import CosineKMeans
from src.evaluator import ClusteringEvaluator
from src.ui.styles import get_custom_css


SAMPLE_TEXTS = [
    "تیم ملی فوتبال ایران در جام جهانی پیروز شد و صعود کرد",
    "مسابقات قهرمانی فوتبال لیگ برتر و پیروزی تیم ملی ایران",
    "بانک مرکزی نرخ سود بانکی و کاهش تورم اقتصاد را اعلام کرد",
    "شاخص کل بورس و اقتصاد کشور با رشد تسهیلات بانکی همراه شد",
    "سازمان هواشناسی از بارش شدید باران و برف در جاده‌ها خبر داد",
    "هشدار هواشناسی برای بارش باران و برف در مناطق کوهستانی",
]
SAMPLE_TOPICS = ["ورزشی", "ورزشی", "اقتصادی", "اقتصادی", "هواشناسی", "هواشناسی"]


class TestCosineKMeansTextClustering:
    """Verify Persian/English TF-IDF vectorization, Cosine K-Means convergence, and evaluation metrics."""

    def test_persian_preprocessing_and_tfidf_unit_norm(self) -> None:
        vec = PureNumpyTfidfVectorizer(remove_stopwords=True)
        X, _ = vec.fit_transform(SAMPLE_TEXTS)

        assert X.shape[0] == len(SAMPLE_TEXTS)
        assert X.shape[1] > 10
        norms = np.linalg.norm(X, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-6)

    def test_cosine_kmeans_clusters_topics_accurately(self) -> None:
        vec = PureNumpyTfidfVectorizer(remove_stopwords=True)
        X, _ = vec.fit_transform(SAMPLE_TEXTS)

        km = CosineKMeans(n_clusters=3, init_method="kmeans++", n_init=5, random_state=42)
        km.fit(X)

        assert km.labels_ is not None
        assert len(km.labels_) == len(SAMPLE_TEXTS)
        nmi = ClusteringEvaluator.compute_nmi(SAMPLE_TOPICS, km.labels_.tolist())
        assert pytest.approx(nmi, abs=1e-6) == 1.0

        sil = ClusteringEvaluator.compute_cosine_silhouette(X, km.labels_)
        assert sil > 0.1

    def test_centroid_unit_length_and_top_keywords(self) -> None:
        vec = PureNumpyTfidfVectorizer(remove_stopwords=True)
        X, _ = vec.fit_transform(SAMPLE_TEXTS)

        km = CosineKMeans(n_clusters=3, init_method="random", n_init=5, random_state=7)
        km.fit(X)

        centroid_norms = np.linalg.norm(km.centroids_, axis=1)
        assert np.allclose(centroid_norms, 1.0, atol=1e-6)

        top_kw = km.get_cluster_top_keywords(vec.vocab_list_, top_n=3)
        assert len(top_kw) == 3
        assert all(len(kws) > 0 for kws in top_kw.values())

    def test_bilingual_and_raw_text_parsing(self) -> None:
        raw_input = "Machine learning neural networks\nDatabase SQL queries\nهواشناسی بارش برف و باران"
        docs, labels = TextDatasetLoader.parse_raw_texts(raw_input)
        assert len(docs) == 3
        assert labels == []

        vec = PureNumpyTfidfVectorizer(remove_stopwords=True)
        X, _ = vec.fit_transform(docs)
        km = CosineKMeans(n_clusters=3, init_method="kmeans++", n_init=3, random_state=42)
        km.fit(X)
        assert len(set(km.labels_.tolist())) == 3

    def test_elbow_scan_and_2d_svd_projection(self) -> None:
        vec = PureNumpyTfidfVectorizer(remove_stopwords=True)
        X, _ = vec.fit_transform(SAMPLE_TEXTS)
        km = CosineKMeans(n_clusters=3, random_state=42).fit(X)

        coords_2d, cent_2d = CosineKMeans.project_to_2d(X, km.centroids_)
        assert coords_2d.shape == (6, 2)
        assert cent_2d.shape == (3, 2)

        scan = ClusteringEvaluator.run_elbow_and_silhouette_scan(X, max_k=4)
        assert len(scan) == 3  # K = 2, 3, 4

    def test_custom_css_valid(self) -> None:
        css = get_custom_css()
        assert "<style>" in css
        assert "Vazirmatn" in css
