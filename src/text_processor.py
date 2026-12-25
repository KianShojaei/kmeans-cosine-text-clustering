"""Bilingual (Persian & English) Text Preprocessing and Pure-NumPy TF-IDF Vectorizer."""

import csv
import io
import math
import re
import unicodedata
from collections import Counter
from typing import Dict, Final, FrozenSet, List, Optional, Tuple
import numpy as np


class TextPreprocessor:
    """Normalizes and cleans Persian & English texts for TF-IDF vectorization."""

    CHAR_MAPPING: Dict[str, str] = {
        "\u064a": "\u06cc",  # ي -> ی
        "\u0649": "\u06cc",  # ى -> ی
        "\u06d2": "\u06cc",  # ے -> ی
        "\u0643": "\u06a9",  # ك -> ک
        "\u06aa": "\u06a9",  # ڪ -> ک
        "\u0629": "\u0647",  # ة -> ه
        "\u06c0": "\u0647",  # ۀ -> ه
    }

    PERSIAN_STOPWORDS: Final[FrozenSet[str]] = frozenset({
        "از", "به", "در", "با", "که", "این", "آن", "برای", "را", "تا", "یک", "بر",
        "نیز", "شد", "است", "بود", "شود", "هم", "می", "دیگر", "وی", "او", "شدند",
        "گفت", "کرد", "پس", "چون", "اگر", "یا", "ولی", "اما", "هر", "چه", "بی",
        "هیچ", "باید", "شاید", "نیست", "بوده", "باشد", "دارند", "دارد", "داشت",
        "کنند", "کند", "کرده", "بین", "روی", "پیش", "میان", "خود", "ما", "شما",
        "آنها", "ایشان", "همه", "برخی", "چند", "حتی", "بلکه", "زیرا", "بسیار",
        "خیلی", "فقط", "تنها", "درباره", "طبق", "مانند", "مثل", "یعنی", "بدون",
        "توسط", "جهت", "تمام", "همین", "همان", "همچنین", "علاوه", "امروز", "فردا",
        "واقعا", "کاملا", "استفاده", "خواهد", "کردند", "می‌شود",
    })

    ENGLISH_STOPWORDS: Final[FrozenSet[str]] = frozenset({
        "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "of", "with",
        "by", "from", "is", "are", "was", "were", "be", "been", "being", "as", "that",
        "this", "these", "those", "it", "its", "into", "can", "will", "have",
        "has", "had", "not", "but", "which", "their", "them", "they", "such", "more",
    })

    URL_REGEX = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
    TOKEN_REGEX = re.compile(r"[a-zA-Z]+|[\u0600-\u06FF]+(?:\u200c[\u0600-\u06FF]+)*")

    def __init__(self, remove_stopwords: bool = True) -> None:
        self.remove_stopwords = remove_stopwords
        self.trans_table = str.maketrans(self.CHAR_MAPPING)
        self.all_stopwords = self.PERSIAN_STOPWORDS | self.ENGLISH_STOPWORDS

    def normalize_and_tokenize(self, text: str) -> List[str]:
        """Normalize Persian/English text, strip diacritics/URLs/punctuation, and tokenize."""
        if not text:
            return []

        cleaned = text.translate(self.trans_table)
        cleaned = "".join(ch for ch in cleaned if unicodedata.category(ch) != "Mn")
        cleaned = self.URL_REGEX.sub(" ", cleaned)
        cleaned = cleaned.lower()

        raw_tokens = self.TOKEN_REGEX.findall(cleaned)
        tokens: List[str] = []
        for tok in raw_tokens:
            tok = tok.strip("\u200c")
            if len(tok) <= 1:
                continue
            if self.remove_stopwords and tok in self.all_stopwords:
                continue
            tokens.append(tok)

        if not tokens and raw_tokens:
            tokens = [t.strip("\u200c") for t in raw_tokens if len(t.strip("\u200c")) > 1]
        return tokens


class PureNumpyTfidfVectorizer:
    """From-scratch TF-IDF Vectorizer with L2 normalization for Cosine K-Means."""

    def __init__(self, remove_stopwords: bool = True) -> None:
        self.preprocessor = TextPreprocessor(remove_stopwords=remove_stopwords)
        self.vocabulary_: Dict[str, int] = {}
        self.vocab_list_: List[str] = []
        self.idf_: Optional[np.ndarray] = None

    def fit_transform(self, documents: List[str]) -> Tuple[np.ndarray, List[List[str]]]:
        """Convert list of texts into L2-normalized float64 TF-IDF matrix of shape (N, V)."""
        n_docs = len(documents)
        tokenized_docs = [self.preprocessor.normalize_and_tokenize(doc) for doc in documents]

        df_counts: Counter = Counter()
        for toks in tokenized_docs:
            for unique_tok in set(toks):
                df_counts[unique_tok] += 1

        self.vocab_list_ = sorted(df_counts.keys())
        self.vocabulary_ = {term: idx for idx, term in enumerate(self.vocab_list_)}
        v_size = len(self.vocab_list_)

        if v_size == 0 or n_docs == 0:
            return np.zeros((n_docs, 1), dtype=np.float64), tokenized_docs

        idf = np.zeros(v_size, dtype=np.float64)
        for term, idx in self.vocabulary_.items():
            idf[idx] = math.log((1.0 + n_docs) / (1.0 + df_counts[term])) + 1.0
        self.idf_ = idf

        tfidf = np.zeros((n_docs, v_size), dtype=np.float64)
        for doc_i, toks in enumerate(tokenized_docs):
            if not toks:
                continue
            tf_counts = Counter(toks)
            for term, cnt in tf_counts.items():
                col_idx = self.vocabulary_[term]
                tfidf[doc_i, col_idx] = (1.0 + math.log(cnt)) * idf[col_idx]

            norm = float(np.linalg.norm(tfidf[doc_i]))
            if norm > 0.0:
                tfidf[doc_i] /= norm

        return tfidf, tokenized_docs


class TextDatasetLoader:
    """Loads arbitrary text documents from raw multiline strings, TXT, or CSV files."""

    @staticmethod
    def parse_raw_texts(raw_text: str) -> Tuple[List[str], List[str]]:
        """Parse multiline user input (each non-empty line = 1 text document).

        Supports optional `Text | Topic` format for NMI evaluation.
        """
        lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
        docs: List[str] = []
        labels: List[str] = []

        for line in lines:
            if "|" in line:
                parts = line.rsplit("|", 1)
                docs.append(parts[0].strip())
                labels.append(parts[1].strip())
            else:
                docs.append(line)

        if len(labels) != len(docs):
            labels = []
        return docs, labels

    @staticmethod
    def parse_csv_texts(csv_text: str) -> Tuple[List[str], List[str]]:
        """Parse CSV text dataset with 1 column (Text) or 2+ columns (Text, Topic)."""
        lines = [line.strip() for line in csv_text.strip().splitlines() if line.strip()]
        if not lines:
            return [], []

        reader = list(csv.reader(io.StringIO("\n".join(lines))))
        if not reader:
            return [], []

        first_lower = [c.strip().lower() for c in reader[0]]
        start_idx = 1 if any(h in first_lower for h in ("text", "doc", "document", "متن")) else 0

        docs: List[str] = []
        labels: List[str] = []

        for row in reader[start_idx:]:
            clean = [c.strip() for c in row if c.strip()]
            if not clean:
                continue
            docs.append(clean[0])
            if len(clean) >= 2:
                labels.append(clean[-1])

        if len(labels) != len(docs):
            labels = []
        return docs, labels
