"""UI subpackage for K-Means Text Clustering with Cosine Similarity."""

from src.ui.styles import get_custom_css
from src.ui.components import (
    render_header,
    render_summary_kpis,
    render_clusters_and_keywords_tab,
    render_2d_projection_and_similarity_tab,
    render_elbow_and_iterations_tab,
    render_formulas_reference,
)

__all__ = [
    "get_custom_css",
    "render_header",
    "render_summary_kpis",
    "render_clusters_and_keywords_tab",
    "render_2d_projection_and_similarity_tab",
    "render_elbow_and_iterations_tab",
    "render_formulas_reference",
]
