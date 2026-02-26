from __future__ import annotations

import base64
import io
import os
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from nltk import download
from nltk.corpus import stopwords
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


matplotlib.use("Agg")

app = Flask(__name__)


def ensure_nltk_resources() -> None:
    """Download NLTK resources required for tokenization, lemmatization and VADER."""

    resources = [
        ("punkt", "tokenizers/punkt"),
        ("punkt_tab", "tokenizers/punkt_tab"),
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("omw-1.4", "corpora/omw-1.4"),
        ("vader_lexicon", "sentiment/vader_lexicon"),
    ]

    for name, _path in resources:
        download(name, quiet=True)


ensure_nltk_resources()

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()
SIA = SentimentIntensityAnalyzer()


def preprocess_text(text: str) -> Tuple[str, List[str]]:
    """Preprocess text using the required academic NLP steps.

    Steps:
    - Lowercasing
    - Remove URLs, mentions, non-letter characters
    - Tokenization
    - Stopword removal
    - Lemmatization

    Returns:
    - cleaned_text: str
    - cleaned_tokens: List[str]
    """

    text = text.strip()
    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"@[A-Za-z0-9_]+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = word_tokenize(text)

    filtered_tokens: List[str] = []
    for token in tokens:
        if token in STOPWORDS:
            continue
        if len(token) <= 2:
            continue
        lemma = LEMMATIZER.lemmatize(token)
        if lemma and lemma not in STOPWORDS:
            filtered_tokens.append(lemma)

    cleaned_text = " ".join(filtered_tokens)
    return cleaned_text, filtered_tokens


def vader_sentiment_label(text: str) -> Dict[str, Any]:
    """Return sentiment label and VADER scores."""

    scores = SIA.polarity_scores(text)
    compound = scores.get("compound", 0.0)

    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "label": label,
        "scores": scores,
    }


def extract_keywords_tf(cleaned_text: str, top_n: int = 10) -> List[Dict[str, Any]]:
    """Extract keywords using term frequency (CountVectorizer).

    Returns a list like: [{"keyword": "quality", "count": 3}, ...]
    """

    if not cleaned_text:
        return []

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform([cleaned_text])
    counts = X.toarray().flatten()
    vocab = vectorizer.get_feature_names_out()

    items = list(zip(vocab, counts))
    items.sort(key=lambda x: x[1], reverse=True)

    keywords = [{"keyword": k, "count": int(c)} for k, c in items[:top_n] if c > 0]
    return keywords


def lda_topics_from_text(cleaned_text: str, n_topics: int = 2, top_words: int = 6) -> List[Dict[str, Any]]:
    """Topic modeling using LDA.

    Academic note:
    - LDA is typically better with a corpus of documents.
    - For a mini-project demo, we split a single feedback into sentence-like chunks.
    """

    if not cleaned_text:
        return []

    # Split into pseudo-documents to let LDA work in a single-input setting.
    chunks = [c.strip() for c in re.split(r"[.;,\n]+", cleaned_text) if c.strip()]
    if len(chunks) < 2:
        chunks = [cleaned_text]

    # When the number of documents is very small (e.g., 1), using a fractional max_df
    # can become invalid due to internal rounding in scikit-learn.
    max_df: float = 0.95
    if len(chunks) < 2:
        max_df = 1.0

    vectorizer = CountVectorizer(max_df=max_df, min_df=1)
    try:
        X = vectorizer.fit_transform(chunks)
    except ValueError:
        # Fallback for edge cases where max_df/min_df constraints still conflict.
        vectorizer = CountVectorizer(min_df=1)
        X = vectorizer.fit_transform(chunks)

    # If vocabulary is too small, return empty.
    if X.shape[1] < 3:
        return []

    n_topics = min(n_topics, max(1, len(chunks)))
    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, learning_method="batch")
    lda.fit(X)

    feature_names = vectorizer.get_feature_names_out()

    topics: List[Dict[str, Any]] = []
    for topic_idx, topic in enumerate(lda.components_):
        top_idx = topic.argsort()[::-1][:top_words]
        words = [feature_names[i] for i in top_idx]
        topics.append({
            "topic": int(topic_idx + 1),
            "top_words": words,
        })

    return topics


ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "Quality": ["quality", "good", "bad", "damage", "durable", "defect", "broken", "excellent"],
    "Delivery": ["delivery", "late", "delay", "shipping", "arrive", "fast", "slow", "courier"],
    "Price": ["price", "cost", "expensive", "cheap", "value", "refund", "discount"],
    "Service": ["service", "support", "staff", "help", "response", "rude", "polite"],
}


def aspect_opinion_mining(original_text: str) -> Dict[str, Any]:
    """Aspect-based opinion mining for the required four aspects.

    Method (viva-friendly):
    - Split feedback into sentences.
    - If a sentence contains aspect keywords, compute VADER sentiment for that sentence.
    - Aggregate sentiment per aspect.
    """

    sentences = [s.strip() for s in re.split(r"[.!?\n]+", original_text) if s.strip()]
    if not sentences:
        sentences = [original_text]

    aspect_details: Dict[str, Dict[str, Any]] = {}

    for aspect, keys in ASPECT_KEYWORDS.items():
        matched_sentences: List[str] = []
        sentiment_scores: List[float] = []

        for s in sentences:
            s_lower = s.lower()
            if any(k in s_lower for k in keys):
                matched_sentences.append(s)
                sentiment_scores.append(SIA.polarity_scores(s).get("compound", 0.0))

        if not matched_sentences:
            aspect_details[aspect] = {
                "mentioned": False,
                "sentiment": "Not Mentioned",
                "evidence": [],
            }
            continue

        avg = sum(sentiment_scores) / max(1, len(sentiment_scores))
        if avg >= 0.05:
            label = "Positive"
        elif avg <= -0.05:
            label = "Negative"
        else:
            label = "Neutral"

        aspect_details[aspect] = {
            "mentioned": True,
            "sentiment": label,
            "evidence": matched_sentences[:3],
        }

    return aspect_details


def build_business_insights(
    sentiment_label: str,
    keywords: List[Dict[str, Any]],
    topics: List[Dict[str, Any]],
    aspects: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate simple, academic-friendly business insights."""

    top_keywords = [k["keyword"] for k in keywords[:5]]
    topic_phrases = [" ".join(t["top_words"]) for t in topics]

    strengths: List[str] = []
    issues: List[str] = []
    actions: List[str] = []

    if sentiment_label == "Positive":
        strengths.append("Overall customer sentiment is positive; maintain current performance.")
    elif sentiment_label == "Negative":
        issues.append("Overall customer sentiment is negative; investigate major pain points urgently.")
    else:
        actions.append("Overall customer sentiment is neutral; improve experience to move sentiment positive.")

    for aspect, data in aspects.items():
        if not data.get("mentioned"):
            continue
        if data.get("sentiment") == "Positive":
            strengths.append(f"{aspect} is perceived positively.")
        elif data.get("sentiment") == "Negative":
            issues.append(f"{aspect} has negative feedback.")

    if any(a.get("sentiment") == "Negative" for a in aspects.values() if isinstance(a, dict)):
        actions.append("Prioritize fixes for negatively mentioned aspects before marketing improvements.")

    if "late" in top_keywords or "delay" in top_keywords:
        actions.append("Improve delivery timelines and proactively inform customers about delays.")

    if "expensive" in top_keywords or "price" in top_keywords:
        actions.append("Review pricing strategy or highlight value propositions and discounts.")

    if "support" in top_keywords or "service" in top_keywords:
        actions.append("Train support team and reduce response time to improve service experience.")

    summary_lines: List[str] = []
    summary_lines.append(f"Sentiment: {sentiment_label}.")
    if top_keywords:
        summary_lines.append("Key terms: " + ", ".join(top_keywords) + ".")
    if topic_phrases:
        summary_lines.append("Topics: " + " | ".join(topic_phrases) + ".")

    return {
        "strengths": strengths,
        "issues": issues,
        "recommended_actions": actions,
        "summary": " ".join(summary_lines),
    }


def sentiment_distribution_plot(sentiment_label: str) -> str:
    """Create a simple sentiment distribution chart for the single input.

    Returns a base64 PNG string.
    """

    labels = ["Positive", "Neutral", "Negative"]
    values = [1 if sentiment_label == "Positive" else 0,
              1 if sentiment_label == "Neutral" else 0,
              1 if sentiment_label == "Negative" else 0]

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(labels, values, color=["#2e7d32", "#1565c0", "#c62828"])
    ax.set_title("Sentiment Distribution")
    ax.set_ylabel("Count")
    ax.set_ylim(0, 1)

    for i, v in enumerate(values):
        ax.text(i, v + 0.02, str(v), ha="center", va="bottom", fontsize=10)

    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    buf.seek(0)

    return base64.b64encode(buf.read()).decode("utf-8")


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


def analyze_impl():
    payload = request.get_json(silent=True) or {}
    feedback = (payload.get("feedback") or "").strip()

    if not feedback:
        return jsonify({"error": "Feedback text is required."}), 400

    cleaned_text, cleaned_tokens = preprocess_text(feedback)

    sentiment = vader_sentiment_label(feedback)
    keywords = extract_keywords_tf(cleaned_text, top_n=10)
    topics = lda_topics_from_text(cleaned_text, n_topics=2, top_words=6)
    aspects = aspect_opinion_mining(feedback)

    business_insights = build_business_insights(
        sentiment_label=sentiment["label"],
        keywords=keywords,
        topics=topics,
        aspects=aspects,
    )

    plot_b64 = sentiment_distribution_plot(sentiment["label"])

    response = {
        "input": feedback,
        "cleaned_text": cleaned_text,
        "sentiment": sentiment,
        "keywords": keywords,
        "topics": topics,
        "aspects": aspects,
        "business_insights": business_insights,
        "sentiment_plot_base64": plot_b64,
    }

    return jsonify(response)


@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    return analyze_impl()


@app.route("/analyze", methods=["POST"])
def analyze_legacy():
    return analyze_impl()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5001"))
    app.run(host="127.0.0.1", port=port, debug=True)
