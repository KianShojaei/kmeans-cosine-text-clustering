"""Global configuration for K-Means Text Clustering with Cosine Similarity."""

from pathlib import Path
from typing import Dict

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"

PRESET_DATASETS: Dict[str, Dict[str, object]] = {
    "persian_news": {
        "name": "اخبار فارسی چندموضوعی (۱۶ خبر در ۴ موضوع: ورزشی، اقتصادی، هواشناسی، فناوری)",
        "path": str(DATA_DIR / "persian_news_texts.csv"),
        "desc": "۱۶ متن خبری فارسی جهت خوشه‌بندی بدون نظارت؛ دارای برچسب موضوعی جهت محاسبه NMI",
        "default_k": 4,
    },
    "english_tech": {
        "name": "متون علمی انگلیسی (۹ سند در ۳ موضوع: AI/ML, Databases, Security)",
        "path": str(DATA_DIR / "english_tech_docs.csv"),
        "desc": "۹ سند انگلیسی تخصصی علوم کامپیوتر جهت نمایش پشتیبانی دوزبانه الگوریتم",
        "default_k": 3,
    },
    "ecommerce_fa": {
        "name": "نظرات کاربران فروشگاه اینترنتی (۹ نظر در ۳ دسته: کیفیت، ارسال، قیمت)",
        "path": str(DATA_DIR / "ecommerce_reviews_fa.csv"),
        "desc": "۹ دیدگاه مشتریان فارسی جهت خوشه‌بندی بازخوردهای خرید",
        "default_k": 3,
    },
}
