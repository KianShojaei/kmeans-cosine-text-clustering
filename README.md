<div align="center">

# 🧩 سامانه خوشه‌بندی متون با الگوریتم K-Means و معیار شباهت کسینوسی
### Text Clustering Engine using Spherical K-Means (Cosine Similarity & K-Means++)

**پیاده‌سازی صفر تا صد الگوریتم K-Means با معیار Cosine Similarity روی بردارهای TF-IDF برای خوشه‌بندی متون دلخواه (فارسی و انگلیسی)، مقداردهی اولیه K-Means++، استخراج خودکار کلیدواژه‌های هر خوشه و ارزیابی با Silhouette و NMI**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Algorithm](https://img.shields.io/badge/Clustering-K--Means%20%2B%20Cosine-4F46E5?style=for-the-badge)](https://github.com/)
[![Evaluation](https://img.shields.io/badge/Evaluation-Silhouette%20%7C%20NMI%20%7C%20Elbow-0EA5E9?style=for-the-badge)](https://github.com/)
[![Tests](https://img.shields.io/badge/pytest-6%20Passed-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](#-اجرای-تست‌های-خودکار-unit-tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](./LICENSE)

**توسعه‌دهنده:** [Kian Shojaei](https://github.com/KianShojaei) &nbsp;|&nbsp; **پروژه درس:** داده‌کاوی (Data Mining)

</div>

---

## 🎯 معرفی و هدف پروژه

خوشه‌بندی متون (Text Clustering) یکی از مهم‌ترین وظایف یادگیری بدون نظارت (Unsupervised Learning) است که در آن مجموعه‌ای از متون بدون نیاز به برچسب قبلی، بر اساس شباهت محتوایی به $K$ گروه همگن افراز می‌شوند. به دلیل ابعاد بالا و پراکنده بودن ماتریس واژگان متون (High-Dimensional Sparse Vectors)، استفاده از فاصله اقلیدسی ($L_2$) تحت تأثیر طول اسناد قرار می‌گیرد؛ از این رو، **شباهت کسینوسی (Cosine Similarity)** استانداردترین معیار برای سنجش نزدیکی متون است.

در این پروژه، الگوریتم **K-Means مبتنی بر شباهت کسینوسی (Spherical K-Means)** به‌صورت کامل از پایه با Python و NumPy پیاده‌سازی شده است. سامانه می‌تواند **هر تعداد متن دلخواه به زبان فارسی یا انگلیسی** را از ورودی کاربر (تایپ مستقیم، فایل متنی یا CSV) دریافت کند، پیش‌پردازش و بردارسازی **TF-IDF** را انجام دهد، با هر دو روش **Random** و **K-Means++** خوشه‌بندی را اجرا کرده و علاوه بر نمایش تعاملی خوشه‌ها و استخراج کلمات کلیدی هر خوشه، نمودار پراکندگی دو‌بعدی (SVD) و معیارهای **Cosine Silhouette**، **Elbow** و **NMI** را ارائه دهد.

---


## 🎥 ویدیوی دموی محیط برنامه (Project Demo Video)
https://github.com/user-attachments/assets/d5684cc2-fade-44cc-b871-827c262ed372


<div align="center">
  <video src="https://github.com/KianShojaei/kmeans-cosine-text-clustering/raw/main/Video/demo.mp4" width="95%" controls autoplay loop muted></video>
  <br/>
  <p>🎬 <b><a href="https://github.com/KianShojaei/kmeans-cosine-text-clustering/raw/main/Video/demo.mp4">▶️ مشاهده یا دانلود مستقیم ویدیوی دموی پروژه (Video/demo.mp4)</a></b></p>
</div>

---

## 📌 معماری کلان سیستم (System Architecture)

```mermaid
flowchart TB
    subgraph L1["لایه اول: ورود متون و پیش‌پردازش فارسی/انگلیسی - src/text_processor.py"]
        direction LR
        A1["دریافت متون دلخواه کاربر<br/>Text Area / TXT / CSV"]
        A2["نرمال‌سازی متون فارسی و انگلیسی<br/>حذف نویز و کلمات توقف"]
        A3["بردارسازی TF-IDF و نرمال‌سازی L2<br/>تبدیل متون به بردارهای یکه"]
        A1 --> A2 --> A3
    end

    subgraph L2["لایه دوم: موتور خوشه‌بندی K-Means کسینوسی - src/kmeans_cosine.py"]
        direction LR
        B1["مقداردهی اولیه مراکز<br/>K-Means++ یا تصادفی"]
        B2["تخصیص هر متن به نزدیک‌ترین مرکز<br/>argmax Cosine Similarity"]
        B3["بروزرسانی و نرمال‌سازی مراکز خوشه‌ها<br/>تا رسیدن به همگرایی"]
        B1 --> B2 --> B3
    end

    subgraph L3["لایه سوم: ارزیابی و کاهش ابعاد - src/evaluator.py"]
        direction LR
        C1["محاسبه Cosine Silhouette Score<br/>و مجموع مربعات خطا (SSE)"]
        C2["اسکن Elbow برای یافتن K بهینه<br/>و محاسبه NMI برای داده‌های برچسب‌دار"]
        C3["کاهش ابعاد با SVD برای رسم دو‌بعدی<br/>و استخراج کلیدواژه‌های شاخص خوشه"]
    end

    subgraph L4["لایه چهارم: داشبورد تعاملی - app.py & src/ui"]
        direction LR
        D1["نمایش خوشه‌های متنی و کلیدواژه‌ها"]
        D2["نمودار پراکندگی دو‌بعدی و نمودار آرنج"]
        D3["ردیابی گام‌به‌گام تکرارهای الگوریتم"]
    end

    L1 --> L2 --> L3 --> L4

    classDef prep fill:#fde68a,stroke:#b45309,stroke-width:2px,color:#1f2937
    classDef km fill:#bfdbfe,stroke:#1d4ed8,stroke-width:2px,color:#1f2937
    classDef eval fill:#bbf7d0,stroke:#15803d,stroke-width:2px,color:#1f2937
    classDef ui fill:#ddd6fe,stroke:#6d28d9,stroke-width:2px,color:#1f2937

    class A1,A2,A3 prep
    class B1,B2,B3 km
    class C1,C2,C3 eval
    class D1,D2,D3 ui
```

---

## 📐 مبانی ریاضی الگوریتم K-Means با شباهت کسینوسی

### ۱. بردارسازی TF-IDF و نرمال‌سازی $L_2$
هر سند متنی $d_i$ پس از نرمال‌سازی و حذف کلمات توقف، به یک بردار وزن‌دار TF-IDF تبدیل شده و روی ابرکره واحد نرمال می‌شود ($\|\mathbf{x}_i\|_2 = 1$):

$$w_{i, t} = (1 + \ln \text{TF}(t, d_i)) \times \left(\ln\frac{1 + N}{1 + \text{DF}(t)} + 1\right), \qquad \hat{\mathbf{x}}_i = \frac{\mathbf{x}_i}{\|\mathbf{x}_i\|_2}$$

### ۲. گام تخصیص خوشه و بروزرسانی مراکز (Spherical K-Means)
در هر تکرار، میزان شباهت هر متن $\hat{\mathbf{x}}_i$ به مرکز خوشه $\mathbf{c}_k$ با ضرب داخلی (برابر با کسینوس زاویه بین دو بردار یکه) سنجیده می‌شود:

$$\cos(\hat{\mathbf{x}}_i, \mathbf{c}_k) = \frac{\hat{\mathbf{x}}_i \cdot \mathbf{c}_k}{\|\hat{\mathbf{x}}_i\|_2 \|\mathbf{c}_k\|_2} = \hat{\mathbf{x}}_i \cdot \mathbf{c}_k$$

$$p(i) = \arg\max_{1 \le k \le K} \cos(\hat{\mathbf{x}}_i, \mathbf{c}_k), \qquad \mathbf{c}_k^{\text{new}} = \frac{\sum_{p(i)=k} \hat{\mathbf{x}}_i}{\left\|\sum_{p(i)=k} \hat{\mathbf{x}}_i\right\|_2}$$

### ۳. ارتباط خطای SSE با شباهت کسینوسی و ارزیابی خوشه‌بندی
بر روی بردارهای نرمال‌شده، خطای داخل خوشه‌ای (Cosine SSE) به‌صورت مستقیم به شباهت کسینوسی مرتبط است:

$$\text{SSE}_{\cos} = \sum_{k=1}^{K} \sum_{\hat{\mathbf{x}}_i \in C_k} \|\hat{\mathbf{x}}_i - \mathbf{c}_k\|_2^2 = 2 \sum_{k=1}^{K} \sum_{\hat{\mathbf{x}}_i \in C_k} \left(1 - \cos(\hat{\mathbf{x}}_i, \mathbf{c}_k)\right)$$

برای ارزیابی کیفیت خوشه‌ها از **ضریب سیلوئت کسینوسی (Cosine Silhouette)** و برای داده‌های دارای برچسب موضوعی از معیار **NMI (Normalized Mutual Information)** استفاده می‌شود:

$$\text{Silhouette}(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}, \qquad \text{NMI}(X, Y) = \frac{I(X, Y)}{\sqrt{H(X) \, H(Y)}}$$

---

## 🚀 راهنمای نصب و اجرا (Quickstart Guide)

```powershell
git clone https://github.com/KianShojaei/kmeans-cosine-text-clustering.git
cd kmeans-cosine-text-clustering

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pytest tests/ -v
streamlit run app.py
```

---

## 📜 مجوز انتشار (License)

این پروژه تحت مجوز **[MIT License](./LICENSE)** منتشر شده است.
