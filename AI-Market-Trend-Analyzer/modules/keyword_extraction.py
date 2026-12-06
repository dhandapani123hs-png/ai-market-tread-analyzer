"""NLP text preprocessing and TF-IDF trending keyword extraction."""

from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Tuple

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

NLTK_SETUP_INSTRUCTIONS = (
    "To enable full NLTK preprocessing, run:\n"
    "python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 vader_lexicon"
)

# Minimal fallback stopword set used only if NLTK stopwords corpus is unavailable offline.
_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "amid", "after", "ahead", "across", "following",
}


def ensure_nlp_resources(allow_download: bool = True) -> Dict[str, Any]:
    """Check required NLTK corpora/tokenizers and attempt download if permitted."""
    venv_nltk = str(Path(sys.prefix) / "nltk_data")
    if Path(venv_nltk).exists() and venv_nltk not in nltk.data.path:
        nltk.data.path.insert(0, venv_nltk)

    resource_checks = {
        "punkt_tab": ("tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"),
        "punkt": ("tokenizers/punkt", "tokenizers/punkt.zip"),
        "stopwords": ("corpora/stopwords", "corpora/stopwords.zip"),
        "wordnet": ("corpora/wordnet", "corpora/wordnet.zip"),
        "omw-1.4": ("corpora/omw-1.4", "corpora/omw-1.4.zip"),
    }
    missing: List[str] = []

    for pkg_name, path_hints in resource_checks.items():
        found = False
        for path_hint in path_hints:
            try:
                nltk.data.find(path_hint)
                found = True
                break
            except LookupError:
                continue
        if not found:
            if allow_download:
                try:
                    nltk.download(pkg_name, quiet=True)
                    for path_hint in path_hints:
                        try:
                            nltk.data.find(path_hint)
                            found = True
                            break
                        except LookupError:
                            continue
                    if not found:
                        missing.append(pkg_name)
                except Exception:
                    missing.append(pkg_name)
            else:
                missing.append(pkg_name)

    return {
        "all_available": len(missing) == 0,
        "missing_resources": missing,
        "setup_instructions": NLTK_SETUP_INSTRUCTIONS if missing else "",
    }


def preprocess_text(
    text: str,
    stop_words: set[str],
    lemmatizer: WordNetLemmatizer | None = None,
    use_nltk_tokenizer: bool = True,
) -> str:
    """Apply lowercase, special character removal, tokenization, stopword removal, and lemmatization."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    # 1. Lowercase conversion
    cleaned = text.lower()
    # 2. Special character removal (keep letters and spaces)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    if not cleaned:
        return ""

    # 3. Tokenization
    if use_nltk_tokenizer:
        try:
            tokens = word_tokenize(cleaned)
        except LookupError:
            tokens = cleaned.split()
    else:
        tokens = cleaned.split()

    # 4. Stopword removal & short-token filtering
    filtered = [tok for tok in tokens if tok not in stop_words and len(tok) > 1]

    # 5. Word lemmatization
    if lemmatizer is not None:
        try:
            lemmatized = [lemmatizer.lemmatize(tok) for tok in filtered]
        except LookupError:
            lemmatized = filtered
    else:
        lemmatized = filtered

    return " ".join(lemmatized)


def extract_trending_keywords(
    news_df: pd.DataFrame,
    top_n: int = 10,
    allow_download: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Preprocess headlines and extract top keywords ranked by average TF-IDF score.

    Args:
        news_df: Preprocessed news DataFrame with a 'headline' column.
        top_n: Number of top keywords to return.
        allow_download: Whether to attempt auto-downloading missing NLTK resources.

    Returns:
        Tuple of (keyword ranking DataFrame, metadata/status dictionary).
    """
    if news_df is None or news_df.empty:
        raise ValueError("Cannot extract keywords from an empty news dataset.")
    if "headline" not in news_df.columns:
        raise ValueError("News dataset must contain a 'headline' column for keyword extraction.")

    top_n = max(1, int(top_n))
    resource_status = ensure_nlp_resources(allow_download=allow_download)

    try:
        stop_words = set(stopwords.words("english"))
        used_fallback_stopwords = False
    except LookupError:
        stop_words = set(_FALLBACK_STOPWORDS)
        used_fallback_stopwords = True

    use_nltk_tokenizer = (
        "punkt_tab" not in resource_status["missing_resources"]
        or "punkt" not in resource_status["missing_resources"]
    )
    lemmatizer = (
        WordNetLemmatizer()
        if "wordnet" not in resource_status["missing_resources"]
        else None
    )

    processed_docs = [
        preprocess_text(
            headline,
            stop_words=stop_words,
            lemmatizer=lemmatizer,
            use_nltk_tokenizer=use_nltk_tokenizer,
        )
        for headline in news_df["headline"].tolist()
    ]
    non_empty_docs = [doc for doc in processed_docs if doc.strip()]

    if not non_empty_docs:
        raise ValueError(
            "No meaningful keywords remained after text preprocessing and stopword removal."
        )

    vectorizer = TfidfVectorizer(ngram_range=(1, 1), min_df=1)
    try:
        tfidf_matrix = vectorizer.fit_transform(non_empty_docs)
    except ValueError as exc:
        raise ValueError(f"TF-IDF keyword extraction failed: {exc}") from exc

    feature_names = vectorizer.get_feature_names_out()
    avg_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
    doc_freq = np.asarray((tfidf_matrix > 0).sum(axis=0)).ravel()

    keywords_df = pd.DataFrame(
        {
            "keyword": feature_names,
            "avg_tfidf_score": np.round(avg_scores, 4),
            "document_frequency": doc_freq.astype(int),
        }
    )
    keywords_df = (
        keywords_df.sort_values(
            by=["avg_tfidf_score", "document_frequency", "keyword"],
            ascending=[False, False, True],
        )
        .head(top_n)
        .reset_index(drop=True)
    )
    keywords_df.insert(0, "rank", range(1, len(keywords_df) + 1))

    meta = {
        "total_headlines": len(news_df),
        "processed_documents": len(non_empty_docs),
        "vocabulary_size": int(len(feature_names)),
        "top_n_requested": top_n,
        "nltk_status": resource_status,
        "used_fallback_stopwords": used_fallback_stopwords,
        "sample_preprocessed": list(zip(news_df["headline"].head(3), processed_docs[:3])),
    }
    return keywords_df, meta
