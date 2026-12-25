"""K-Means Text Clustering with Cosine Similarity - Interactive Streamlit Web Application."""

from pathlib import Path
import sys
from typing import List
import streamlit as st
from streamlit import runtime

if not runtime.exists():
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", sys.argv[0]] + sys.argv[1:]
    sys.exit(stcli.main())

import config
from src.evaluator import ClusteringEvaluator
from src.kmeans_cosine import CosineKMeans
from src.text_processor import PureNumpyTfidfVectorizer, TextDatasetLoader
from src.ui import (
    get_custom_css,
    render_2d_projection_and_similarity_tab,
    render_clusters_and_keywords_tab,
    render_elbow_and_iterations_tab,
    render_formulas_reference,
    render_header,
    render_summary_kpis,
)

st.set_page_config(
    page_title="خوشه‌بندی متون با K-Means و شباهت کسینوسی",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(get_custom_css(), unsafe_allow_html=True)


def main() -> None:
    with st.sidebar:
        st.markdown(
            '<h3 style="display:flex; align-items:center; gap:8px;"><span class="ms-icon">tune</span> تنظیمات متون ورودی و K-Means</h3>',
            unsafe_allow_html=True,
        )

        input_source = st.radio(
            "منبع متون ورودی:",
            [
                "دیتاست‌های متنی نمونه آماده",
                "ورود مستقیم متون دلخواه (هر خط یک متن)",
                "آپلود فایل متنی یا CSV (TXT / CSV)",
            ],
        )

        documents: List[str] = []
        true_labels: List[str] = []
        dataset_title = ""
        default_k = 3

        if input_source == "دیتاست‌های متنی نمونه آماده":
            preset_keys = list(config.PRESET_DATASETS.keys())
            selected_preset = st.selectbox(
                "انتخاب مجموعه متون:",
                options=preset_keys,
                format_func=lambda k: str(config.PRESET_DATASETS[k]["name"]),
            )
            preset_info = config.PRESET_DATASETS[selected_preset]
            dataset_title = str(preset_info["name"]).split("(")[0].strip()
            default_k = int(preset_info["default_k"])
            st.caption(str(preset_info["desc"]))
            csv_txt = Path(str(preset_info["path"])).read_text(encoding="utf-8")
            documents, true_labels = TextDatasetLoader.parse_csv_texts(csv_txt)

        elif input_source == "ورود مستقیم متون دلخواه (هر خط یک متن)":
            sample_multiline = "\n".join([
                "تیم ملی فوتبال ایران در بازی امشب پیروز شد و به مرحله بعد صعود کرد",
                "مسابقات والیبال قهرمانی باشگاه‌ها با برتری تیم میزبان به پایان رسید",
                "بانک مرکزی نرخ جدید سود بانکی و کنترل تورم را اعلام کرد",
                "شاخص بورس تهران امروز با رشد نمادهای بانکی و اقتصادی همراه بود",
                "سازمان هواشناسی از بارش شدید باران و برف در مناطق غربی خبر داد",
                "هشدار هواشناسی برای بارش برف و لغزندگی جاده‌های کوهستانی صادر شد",
            ])
            raw_user_texts = st.text_area(
                "متون دلخواه خود را وارد کنید (هر سطر = یک متن):",
                value=sample_multiline,
                height=210,
                help="می‌توانید متون فارسی یا انگلیسی وارد کنید. در صورت تمایل به محاسبه NMI، بعد از متن علامت | و نام موضوع را بگذارید.",
            )
            documents, true_labels = TextDatasetLoader.parse_raw_texts(raw_user_texts)
            dataset_title = "متون دلخواه کاربر"
            default_k = min(3, max(2, len(documents)))

        else:
            uploaded = st.file_uploader("فایل TXT (هر خط یک متن) یا CSV انتخاب کنید:", type=["txt", "csv"])
            if uploaded is not None:
                content = uploaded.getvalue().decode("utf-8", errors="ignore")
                if uploaded.name.lower().endswith(".csv"):
                    documents, true_labels = TextDatasetLoader.parse_csv_texts(content)
                else:
                    documents, true_labels = TextDatasetLoader.parse_raw_texts(content)
                dataset_title = f"فایل آپلودشده ({uploaded.name})"
                default_k = min(4, max(2, len(documents) // 2))
            else:
                st.info("لطفاً یک فایل TXT یا CSV آپلود کنید.")
                csv_txt = Path(str(config.PRESET_DATASETS["persian_news"]["path"])).read_text(encoding="utf-8")
                documents, true_labels = TextDatasetLoader.parse_csv_texts(csv_txt)
                dataset_title = "اخبار فارسی چندموضوعی"
                default_k = 4

        st.markdown("---")
        st.markdown(
            '<div style="font-weight:700; display:flex; align-items:center; gap:6px; margin-bottom:6px;"><span class="ms-icon">workspaces</span> پارامترهای الگوریتم K-Means کسینوسی:</div>',
            unsafe_allow_html=True,
        )

        n_docs = len(documents)
        max_k_allowed = max(3, min(12, n_docs))
        safe_def_k = max(2, min(default_k, n_docs)) if n_docs >= 2 else 2

        k_clusters = st.slider(
            "تعداد خوشه‌ها (K):",
            min_value=2,
            max_value=max_k_allowed,
            value=min(safe_def_k, max_k_allowed),
            step=1,
        )

        init_method = st.selectbox(
            "روش مقداردهی اولیه مراکز (Initialization):",
            options=["kmeans++", "random"],
            format_func=lambda m: "K-Means++ (بهینه‌سازی مراکز اولیه با فاصله کسینوسی)" if m == "kmeans++" else "Random (انتخاب تصادفی مراکز اولیه)",
        )

        n_init = st.slider(
            "تعداد تکرار اجرای مستقل (Multi-Start n_init):",
            min_value=1,
            max_value=15,
            value=5,
            step=1,
            help="الگوریتم با بذرهای تصادفی مختلف اجرا شده و بهترین خوشه‌بندی بر حسب بیشترین شباهت کسینوسی انتخاب می‌شود.",
        )

        remove_stopwords = st.checkbox(
            "پاک‌سازی متن و حذف کلمات توقف (فارسی و انگلیسی)",
            value=True,
        )

        top_n_kw = st.slider("تعداد کلیدواژه‌های نمایشی هر خوشه:", min_value=3, max_value=10, value=5)

    actual_k = min(k_clusters, max(1, n_docs))
    render_header(dataset_title=dataset_title, n_docs=n_docs, k_clusters=actual_k, init_method=init_method)

    if n_docs < 2:
        st.error("لطفاً حداقل ۲ متن غیرخالی برای انجام خوشه‌بندی وارد نمایید.")
        return

    # Vectorize texts into L2-normalized TF-IDF vectors
    vectorizer = PureNumpyTfidfVectorizer(remove_stopwords=remove_stopwords)
    X, _ = vectorizer.fit_transform(documents)

    if X.shape[1] == 0:
        st.error("پس از پالایش متون، هیچ واژه معتبری یافت نشد. لطفاً متون طولانی‌تری وارد کنید.")
        return

    # Fit Spherical K-Means (Cosine Similarity)
    km = CosineKMeans(
        n_clusters=actual_k,
        init_method=init_method,
        n_init=n_init,
        random_state=42,
    )
    km.fit(X)

    sil_score = ClusteringEvaluator.compute_cosine_silhouette(X, km.labels_)
    nmi_score = (
        ClusteringEvaluator.compute_nmi(true_labels, km.labels_.tolist())
        if true_labels and len(true_labels) == n_docs
        else None
    )

    render_summary_kpis(
        n_docs=n_docs,
        vocab_size=len(vectorizer.vocab_list_),
        km=km,
        silhouette_score=sil_score,
        nmi_score=nmi_score,
    )

    tab_clusters, tab_viz, tab_elbow, tab_math = st.tabs([
        f"خوشه‌های متنی و کلیدواژه‌های شاخص ({actual_k} خوشه)",
        "نمودار دو‌بعدی خوشه‌ها و ماتریس شباهت کسینوسی",
        "روند همگرایی تکرارها و نمودار آرنج (Elbow)",
        "مرجع فرمول‌های ریاضی",
    ])

    with tab_clusters:
        render_clusters_and_keywords_tab(
            documents=documents,
            km=km,
            vocab_list=vectorizer.vocab_list_,
            true_labels=true_labels,
            top_n_keywords=top_n_kw,
        )

    with tab_viz:
        render_2d_projection_and_similarity_tab(X=X, documents=documents, km=km)

    with tab_elbow:
        scan_results = ClusteringEvaluator.run_elbow_and_silhouette_scan(
            X, max_k=min(8, n_docs - 1), init_method=init_method, random_state=42
        )
        render_elbow_and_iterations_tab(km=km, scan_results=scan_results)

    with tab_math:
        render_formulas_reference()


if __name__ == "__main__":
    main()
