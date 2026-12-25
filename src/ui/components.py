"""Streamlit UI rendering components for Spherical K-Means Text Clustering."""

import html
from typing import Dict, List, Optional
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from src.kmeans_cosine import CosineKMeans

CLUSTER_COLORS = [
    "#7c3aed", "#0284c7", "#16a34a", "#ea580c",
    "#db2777", "#0d9488", "#ca8a04", "#dc2626",
    "#4f46e5", "#059669", "#d97706", "#9333ea",
]


def render_header(dataset_title: str, n_docs: int, k_clusters: int, init_method: str) -> None:
    """Render hero header banner with Material Symbols icons."""
    init_label = "K-Means++" if init_method == "kmeans++" else "تصادفی (Random)"
    header_html = (
        '<div class="app-hero-header">'
        '<div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 14px;">'
        '<div>'
        '<h1 style="display: flex; align-items: center; gap: 10px;">'
        '<span class="ms-icon" style="font-size: 2.1rem;">hub</span>'
        '<span>خوشه‌بندی متون با الگوریتم K-Means و معیار شباهت کسینوسی</span>'
        '</h1>'
        '<p>تبدیل متون به بردارهای TF-IDF نرمال‌شده • خوشه‌بندی کروی (Spherical K-Means) با Cosine Similarity • استخراج کلیدواژه‌ها و ارزیابی Silhouette / NMI</p>'
        '</div>'
        '<div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">'
        f'<span class="hero-pill"><span class="ms-icon">article</span> {html.escape(dataset_title)} ({n_docs} متن)</span>'
        f'<span class="hero-pill"><span class="ms-icon">workspaces</span> تعداد خوشه: K = {k_clusters}</span>'
        f'<span class="hero-pill"><span class="ms-icon">auto_fix_high</span> {html.escape(init_label)}</span>'
        '</div></div></div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_summary_kpis(
    n_docs: int,
    vocab_size: int,
    km: CosineKMeans,
    silhouette_score: float,
    nmi_score: Optional[float],
) -> None:
    """Render top 4 KPI cards with clean RTL alignment."""
    fourth_title = "معیار ارزیابی NMI" if nmi_score is not None else "ضریب همبستگی (Cosine SSE)"
    fourth_val = f"{nmi_score:.4f}" if nmi_score is not None else f"{km.cosine_sse_:.2f}"
    fourth_sub = (
        f"تطابق با برچسب‌های مرجع: {nmi_score*100:.1f}%"
        if nmi_score is not None
        else f"در {km.n_iter_} تکرار تا همگرایی"
    )

    avg_sim = (km.total_cosine_similarity_ / n_docs) if n_docs > 0 else 0.0

    kpi_html = (
        '<div class="kpi-grid">'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">تعداد متون و واژگان یکتا</span><span class="ms-icon" style="color:#7c3aed;">library_books</span></div>'
        f'<div class="kpi-value">{n_docs} متن</div>'
        f'<div class="kpi-sub">ابعاد بردار TF-IDF: {vocab_size} واژه یکتا</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">میانگین شباهت کسینوسی به مرکز</span><span class="ms-icon" style="color:#7c3aed;">insights</span></div>'
        f'<div class="kpi-value">{avg_sim*100:.1f}%</div>'
        f'<div class="kpi-sub">مجموع شباهت: {km.total_cosine_similarity_:.3f} | همگرایی: {km.n_iter_} تکرار</div>'
        '</div>'
        '<div class="kpi-card">'
        '<div class="kpi-header-row"><span class="kpi-title">ضریب سیلوئت کسینوسی</span><span class="ms-icon" style="color:#7c3aed;">verified</span></div>'
        f'<div class="kpi-value">{silhouette_score:.4f}</div>'
        f'<div class="kpi-sub">بازه استاندارد [-1, +1] (بیشتر = خوشه‌های بهتر)</div>'
        '</div>'
        '<div class="kpi-card">'
        f'<div class="kpi-header-row"><span class="kpi-title">{fourth_title}</span><span class="ms-icon" style="color:#7c3aed;">analytics</span></div>'
        f'<div class="kpi-value">{fourth_val}</div>'
        f'<div class="kpi-sub">{fourth_sub}</div>'
        '</div>'
        '</div>'
    )
    st.markdown(kpi_html, unsafe_allow_html=True)


def render_clusters_and_keywords_tab(
    documents: List[str],
    km: CosineKMeans,
    vocab_list: List[str],
    true_labels: List[str],
    top_n_keywords: int = 5,
) -> None:
    """Render each discovered cluster with its top centroid keywords and member texts."""
    labels = km.labels_
    sims = km.doc_to_centroid_sims_
    top_keywords = km.get_cluster_top_keywords(vocab_list, top_n=top_n_keywords)
    actual_k = km.centroids_.shape[0]

    st.markdown(
        f'<h3 style="display:flex; align-items:center; gap:8px;"><span class="ms-icon" style="color:#7c3aed;">workspaces</span> خوشه‌های متنی کشف‌شده ({actual_k} خوشه)</h3>',
        unsafe_allow_html=True,
    )

    for c_idx in range(actual_k):
        color = CLUSTER_COLORS[c_idx % len(CLUSTER_COLORS)]
        member_indices = [i for i, lbl in enumerate(labels) if lbl == c_idx]
        # Sort members by descending Cosine Similarity to centroid
        member_indices.sort(key=lambda i: -sims[i])

        kws = top_keywords.get(c_idx, [])
        kw_chips = "".join(
            f'<span class="kw-chip">{html.escape(w)} ({score:.2f})</span>'
            for w, score in kws
        )
        if not kw_chips:
            kw_chips = '<span style="opacity:0.65;">بدون کلیدواژه</span>'

        members_html = ""
        for doc_i in member_indices:
            doc_txt = html.escape(documents[doc_i])
            sim_val = float(sims[doc_i])
            topic_badge = (
                f'<span style="font-size:0.74rem; opacity:0.75; margin-right:8px;">[برچسب مرجع: {html.escape(true_labels[doc_i])}]</span>'
                if true_labels
                else ""
            )
            members_html += (
                f'<div class="doc-row">'
                f'<div style="flex:1; font-size:0.93rem; line-height:1.75;">'
                f'<b>متن #{doc_i + 1}:</b> {doc_txt} {topic_badge}'
                f'</div>'
                f'<span class="sim-pill">cos(x, c) = {sim_val:.4f} ({sim_val*100:.1f}%)</span>'
                f'</div>'
            )

        if not members_html:
            members_html = '<div style="opacity:0.7; padding:8px;">هیچ متنی به این خوشه اختصاص نیافته است.</div>'

        card_html = (
            f'<div class="cluster-card" style="border-right: 6px solid {color};">'
            f'<div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:10px;">'
            f'<span style="font-weight:900; font-size:1.12rem; color:{color};">خوشه #{c_idx + 1} ({len(member_indices)} متن)</span>'
            f'<div><span style="font-size:0.84rem; font-weight:700; opacity:0.8;">کلیدواژه‌های شاخص مرکز خوشه:</span> {kw_chips}</div>'
            f'</div>'
            f'{members_html}'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)

    # Full tabular summary + CSV export
    st.markdown("#### جدول کامل نتایج خوشه‌بندی متون")
    rows = []
    for i, doc in enumerate(documents):
        c_id = int(labels[i])
        row_d: Dict[str, object] = {
            "شماره متن": i + 1,
            "خوشه تخصیص‌یافته": f"خوشه #{c_id + 1}",
            "شباهت کسینوسی به مرکز": round(float(sims[i]), 4),
            "کلیدواژه‌های خوشه": "، ".join(w for w, _ in top_keywords.get(c_id, [])),
            "متن ورودی": doc,
        }
        if true_labels:
            row_d["برچسب مرجع"] = true_labels[i]
        rows.append(row_d)

    df_res = pd.DataFrame(rows)
    st.dataframe(df_res, width="stretch", hide_index=True)

    csv_bytes = df_res.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="خروجی CSV از نتایج خوشه‌بندی",
        data=csv_bytes,
        file_name="kmeans_cosine_clusters.csv",
        mime="text/csv",
    )


def render_2d_projection_and_similarity_tab(
    X: np.ndarray,
    documents: List[str],
    km: CosineKMeans,
) -> None:
    """Render 2D SVD Cluster Scatter Plot (Altair) and Document-to-Document Cosine Similarity Matrix."""
    st.markdown(
        '<h3 style="display:flex; align-items:center; gap:8px;"><span class="ms-icon" style="color:#7c3aed;">scatter_plot</span> نمودار پراکندگی دو‌بعدی خوشه‌ها و مراکز (SVD Projection)</h3>',
        unsafe_allow_html=True,
    )

    coords_2d, cent_2d = CosineKMeans.project_to_2d(X, km.centroids_)

    scatter_rows = []
    for i, doc in enumerate(documents):
        c_id = int(km.labels_[i])
        preview = doc[:80] + ("..." if len(doc) > 80 else "")
        scatter_rows.append(
            {
                "Component 1": float(coords_2d[i, 0]),
                "Component 2": float(coords_2d[i, 1]),
                "Cluster": f"خوشه #{c_id + 1}",
                "Type": "متن (Document)",
                "Label": f"متن #{i+1}: {preview}",
                "CosineSim": round(float(km.doc_to_centroid_sims_[i]), 4),
            }
        )

    if cent_2d is not None:
        for c_id in range(cent_2d.shape[0]):
            scatter_rows.append(
                {
                    "Component 1": float(cent_2d[c_id, 0]),
                    "Component 2": float(cent_2d[c_id, 1]),
                    "Cluster": f"خوشه #{c_id + 1}",
                    "Type": "مرکز خوشه (Centroid)",
                    "Label": f"مرکز خوشه #{c_id + 1}",
                    "CosineSim": 1.0,
                }
            )

    df_scatter = pd.DataFrame(scatter_rows)
    chart = (
        alt.Chart(df_scatter)
        .mark_point(filled=True, opacity=0.9)
        .encode(
            x=alt.X("Component 1:Q", title="مؤلفه اول (SVD Axis 1)"),
            y=alt.Y("Component 2:Q", title="مؤلفه دوم (SVD Axis 2)"),
            color=alt.Color("Cluster:N", title="خوشه"),
            shape=alt.Shape("Type:N", title="نوع نقطه"),
            size=alt.condition(alt.datum.Type == "مرکز خوشه (Centroid)", alt.value(280), alt.value(110)),
            tooltip=["Label:N", "Cluster:N", "Type:N", "CosineSim:Q"],
        )
        .properties(height=420)
        .interactive()
    )
    st.altair_chart(chart, width="stretch")

    st.markdown("---")
    st.markdown(
        '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#0284c7;">grid_on</span> ماتریس شباهت کسینوسی زوجی بین متون (Pairwise Cosine Similarity Matrix)</h4>',
        unsafe_allow_html=True,
    )
    if km.similarity_matrix_ is not None:
        n_docs = len(documents)
        # Show up to 20x20 cleanly in table
        limit_n = min(n_docs, 20)
        doc_names = [f"متن #{i+1}" for i in range(limit_n)]
        sim_df = pd.DataFrame(
            np.round(km.similarity_matrix_[:limit_n, :limit_n], 3),
            index=doc_names,
            columns=doc_names,
        )
        st.dataframe(sim_df, width="stretch")


def render_elbow_and_iterations_tab(
    km: CosineKMeans,
    scan_results: List[Dict[str, float]],
) -> None:
    """Render K-Means iteration convergence log and Elbow/Silhouette scan charts."""
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown(
            '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#7c3aed;">timeline</span> روند همگرایی الگوریتم در تکرارهای متوالی (Convergence Log)</h4>',
            unsafe_allow_html=True,
        )
        iter_rows = [
            {
                "تکرار (Iteration)": r.iteration,
                "مجموع شباهت کسینوسی (هدف ↑)": round(r.total_cosine_similarity, 4),
                "مجموع مربعات خطا Cosine SSE (↓)": round(r.cosine_sse, 4),
                "تعداد جابه‌جایی متون": r.reassigned_count,
            }
            for r in km.iteration_history_
        ]
        st.dataframe(pd.DataFrame(iter_rows), width="stretch", hide_index=True)

    with col2:
        st.markdown(
            '<h4 style="display:flex; align-items:center; gap:6px;"><span class="ms-icon" style="color:#0284c7;">show_chart</span> اسکن تعداد خوشه بهینه (Elbow & Silhouette برای K مختلف)</h4>',
            unsafe_allow_html=True,
        )
        if scan_results:
            df_scan = pd.DataFrame(scan_results)
            st.dataframe(df_scan, width="stretch", hide_index=True)

            elbow_chart = (
                alt.Chart(df_scan)
                .mark_line(point=True, color="#7c3aed", strokeWidth=3)
                .encode(
                    x=alt.X("K:O", title="تعداد خوشه (K)"),
                    y=alt.Y("Cosine SSE:Q", title="خطای داخل خوشه‌ای (Cosine SSE)"),
                    tooltip=["K:O", "Cosine SSE:Q", "Silhouette Score:Q"],
                )
                .properties(height=240, title="نمودار آرنج (Elbow Method - Cosine SSE)")
            )
            st.altair_chart(elbow_chart, width="stretch")
        else:
            st.info("برای رسم نمودار آرنج حداقل به ۳ متن نیاز است.")


def render_formulas_reference() -> None:
    """Render clean, pure-English LTR mathematical formulas for Spherical K-Means."""
    st.markdown('<div class="math-ltr-box"><h4>1. TF-IDF Text Vectorization & L2 Unit Normalization</h4></div>', unsafe_allow_html=True)
    st.latex(r"w_{i,t} = \left(1 + \ln \text{TF}(t, d_i)\right) \times \left(\ln\frac{1 + N}{1 + \text{DF}(t)} + 1\right), \qquad \hat{\mathbf{x}}_i = \frac{\mathbf{x}_i}{\|\mathbf{x}_i\|_2}")

    st.markdown('<div class="math-ltr-box"><h4>2. Spherical K-Means: Cosine Assignment & Normalized Centroid Update</h4></div>', unsafe_allow_html=True)
    st.latex(r"\cos(\hat{\mathbf{x}}_i, \mathbf{c}_k) = \frac{\hat{\mathbf{x}}_i \cdot \mathbf{c}_k}{\|\hat{\mathbf{x}}_i\|_2 \|\mathbf{c}_k\|_2} = \hat{\mathbf{x}}_i \cdot \mathbf{c}_k, \qquad p(i) = \arg\max_{1 \le k \le K} \cos(\hat{\mathbf{x}}_i, \mathbf{c}_k)")
    st.latex(r"\mathbf{c}_k^{\text{new}} = \frac{\sum_{p(i)=k} \hat{\mathbf{x}}_i}{\left\|\sum_{p(i)=k} \hat{\mathbf{x}}_i\right\|_2}")

    st.markdown('<div class="math-ltr-box"><h4>3. Connection Between Cosine Similarity and SSE on Unit Sphere</h4></div>', unsafe_allow_html=True)
    st.latex(r"\text{SSE}_{\cos} = \sum_{k=1}^{K} \sum_{\hat{\mathbf{x}}_i \in C_k} \|\hat{\mathbf{x}}_i - \mathbf{c}_k\|_2^2 = 2 \sum_{k=1}^{K} \sum_{\hat{\mathbf{x}}_i \in C_k} \left(1 - \cos(\hat{\mathbf{x}}_i, \mathbf{c}_k)\right)")

    st.markdown('<div class="math-ltr-box"><h4>4. Evaluation Metrics: Cosine Silhouette & Normalized Mutual Information (NMI)</h4></div>', unsafe_allow_html=True)
    st.latex(r"\text{Silhouette}(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}, \qquad \text{NMI}(X, Y) = \frac{I(X, Y)}{\sqrt{H(X) \, H(Y)}}")
