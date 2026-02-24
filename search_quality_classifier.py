"""
Search Quality Classifier
=========================
A machine learning pipeline to classify search result quality into:
  - GOOD       : Highly relevant, trustworthy, answers the query well
  - BAD        : Irrelevant, low quality, does not answer the query
  - IRRELEVANT : Completely off-topic or spam

Author  : [Your Name] | github.com/[your-username]
Stack   : Python · Scikit-learn · NLTK · spaCy · Pandas · Matplotlib
Dataset : MS MARCO-inspired synthetic dataset (see data/README.md)
License : MIT

Usage:
------
  # Train the model
  python search_quality_classifier.py --mode train

  # Evaluate on test set
  python search_quality_classifier.py --mode evaluate

  # Predict a single query-document pair
  python search_quality_classifier.py --mode predict \\
      --query "best python libraries for data science" \\
      --document "Pandas, NumPy, Scikit-learn, and Matplotlib are essential..."

  # Run full pipeline (train + evaluate + report)
  python search_quality_classifier.py --mode full
"""

import os
import re
import json
import time
import logging
import argparse
import warnings
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import word_tokenize

import spacy
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, roc_auc_score
)
from sklearn.utils.class_weight import compute_class_weight
from scipy.sparse import hstack, csr_matrix

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR / "data"
MODEL_DIR  = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports"
FIG_DIR    = REPORT_DIR / "figures"

for d in [DATA_DIR / "processed", MODEL_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

LABELS        = ["GOOD", "BAD", "IRRELEVANT"]
LABEL_COLORS  = {"GOOD": "#2ecc71", "BAD": "#e74c3c", "IRRELEVANT": "#f39c12"}
RANDOM_STATE  = 42
TEST_SIZE     = 0.20
VAL_SIZE      = 0.10
MODEL_PATH    = MODEL_DIR / "search_quality_classifier.pkl"
REPORT_PATH   = REPORT_DIR / "evaluation_report.json"

# ─────────────────────────────────────────────
#  LOGGING SETUP
# ─────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(BASE_DIR / "classifier.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────
#  NLTK & SPACY BOOTSTRAP
# ─────────────────────────────────────────────
def download_nltk_resources():
    """Download required NLTK data silently."""
    resources = ["punkt", "punkt_tab", "stopwords", "wordnet", "averaged_perceptron_tagger"]
    for r in resources:
        try:
            nltk.download(r, quiet=True)
        except Exception:
            pass

def load_spacy_model():
    """Load spaCy model, installing if absent."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        log.info("Downloading spaCy model 'en_core_web_sm'...")
        os.system("python -m spacy download en_core_web_sm -q")
        try:
            return spacy.load("en_core_web_sm")
        except OSError:
            log.warning("spaCy model unavailable. Falling back to NLTK only.")
            return None


# ─────────────────────────────────────────────
#  DATA GENERATION  (synthetic MS-MARCO style)
# ─────────────────────────────────────────────
class SyntheticDataGenerator:
    """
    Generate a realistic synthetic dataset of (query, document, label) triples.

    Structure mirrors MS MARCO / BEIR benchmark annotation conventions:
      - Query  : a user search query (short, natural language)
      - Document : a passage/snippet from a web result
      - Label  : GOOD | BAD | IRRELEVANT
    """

    GOOD_TEMPLATES = [
        ("{topic} is a {adj} {noun} that {verb} {benefit}. "
         "Experts recommend {topic} because it {reason}. "
         "Studies show {stat} improvement in {outcome}."),
        ("Comprehensive guide to {topic}: {topic} helps users {benefit}. "
         "Key features include {feature1}, {feature2}, and {feature3}. "
         "Learn how to {action} effectively with step-by-step instructions."),
        ("According to recent research, {topic} demonstrates {stat} "
         "effectiveness in {domain}. The methodology involves {method}, "
         "which ensures {outcome}. This authoritative source covers all aspects."),
    ]

    BAD_TEMPLATES = [
        ("Click here to learn more about {random}. "
         "Our website offers amazing deals. Subscribe now for discounts. "
         "Visit our store for all your {random} needs today!"),
        ("{topic} might be related to {random}. Some people think so. "
         "We can't guarantee accuracy. This content was auto-generated. "
         "Please consult a professional for {random} advice."),
        ("Buy {topic} now! Limited offer. {random} available at low prices. "
         "Best quality guaranteed. No refunds. Terms apply. {random}."),
    ]

    IRRELEVANT_TEMPLATES = [
        ("The history of ancient Rome spans centuries of conquest. "
         "Caesar crossed the Rubicon in 49 BC. The Roman Empire fell in 476 AD. "
         "Archaeological findings continue to reveal new insights."),
        ("Recipe for chocolate chip cookies: mix flour, sugar, butter. "
         "Bake at 375°F for 10 minutes. Cool on wire rack. "
         "Optional: add nuts or dried fruit for variation."),
        ("Weather forecast for next week: partly cloudy with chance of rain. "
         "Temperatures will range from 15 to 22 degrees Celsius. "
         "UV index moderate. Wind speeds 10-15 km/h from the northwest."),
    ]

    TOPICS = [
        "machine learning", "deep learning", "neural networks", "data science",
        "Python programming", "SQL databases", "data visualization", "NLP",
        "computer vision", "cloud computing", "API design", "data pipelines",
        "natural language processing", "reinforcement learning", "transformers",
        "search engines", "information retrieval", "recommendation systems",
        "A/B testing", "statistical analysis", "time series forecasting",
        "feature engineering", "model deployment", "MLOps", "data cleaning",
    ]

    QUERIES = [
        "how to implement {topic} from scratch",
        "best practices for {topic}",
        "what is {topic} and how does it work",
        "{topic} tutorial for beginners",
        "advanced {topic} techniques",
        "comparing {topic} frameworks",
        "{topic} interview questions",
        "real world applications of {topic}",
        "pros and cons of {topic}",
        "{topic} performance optimization",
    ]

    def __init__(self, n_samples: int = 1500, seed: int = RANDOM_STATE):
        self.n_samples = n_samples
        self.rng = np.random.default_rng(seed)

    def _fill_template(self, template: str, topic: str) -> str:
        fill = dict(
            topic=topic,
            adj=self.rng.choice(["powerful", "reliable", "scalable", "efficient", "proven"]),
            noun=self.rng.choice(["technique", "framework", "approach", "method", "tool"]),
            verb=self.rng.choice(["improves", "enhances", "accelerates", "simplifies"]),
            benefit=self.rng.choice(["productivity", "accuracy", "performance", "outcomes"]),
            reason=self.rng.choice(["scales well", "is battle-tested", "saves time"]),
            stat=self.rng.choice(["30%", "2x", "significant", "measurable"]),
            outcome=self.rng.choice(["results", "efficiency", "accuracy", "throughput"]),
            feature1=self.rng.choice(["fast training", "easy integration", "low latency"]),
            feature2=self.rng.choice(["high accuracy", "open source", "well documented"]),
            feature3=self.rng.choice(["active community", "enterprise support", "flexible API"]),
            action=self.rng.choice(["implement", "deploy", "optimize", "evaluate"]),
            domain=self.rng.choice(["production systems", "research", "enterprise", "startups"]),
            method=self.rng.choice(["cross-validation", "regularization", "ensemble methods"]),
            random=self.rng.choice(["products", "services", "items", "solutions", "things"]),
        )
        return template.format(**fill)

    def generate(self) -> pd.DataFrame:
        log.info(f"Generating {self.n_samples} synthetic query-document pairs...")
        records = []
        n_each = self.n_samples // 3

        label_map = [
            ("GOOD",       self.GOOD_TEMPLATES,       int(n_each * 1.0)),
            ("BAD",        self.BAD_TEMPLATES,         int(n_each * 0.9)),
            ("IRRELEVANT", self.IRRELEVANT_TEMPLATES,  self.n_samples - 2 * int(n_each * 0.95)),
        ]

        for label, templates, count in label_map:
            for _ in range(count):
                topic    = self.rng.choice(self.TOPICS)
                q_tpl    = self.rng.choice(self.QUERIES).format(topic=topic)
                doc_tpl  = self.rng.choice(templates)
                document = self._fill_template(doc_tpl, topic)
                records.append({
                    "query"    : q_tpl,
                    "document" : document,
                    "label"    : label,
                    "topic"    : topic,
                })

        df = pd.DataFrame(records).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        df["id"] = df.index
        log.info(f"Generated {len(df)} records  |  {df['label'].value_counts().to_dict()}")
        return df


# ─────────────────────────────────────────────
#  TEXT PREPROCESSING
# ─────────────────────────────────────────────
class TextPreprocessor:
    """
    Clean and normalize raw text for feature extraction.

    Steps:
      1. Lowercase
      2. Remove URLs, HTML tags, special characters
      3. Tokenize
      4. Remove stopwords
      5. Stem (PorterStemmer)
    """

    def __init__(self, use_stemming: bool = True):
        download_nltk_resources()
        self.stemmer   = PorterStemmer() if use_stemming else None
        self.stop_words = set(stopwords.words("english"))
        self._url_re   = re.compile(r"https?://\S+|www\.\S+")
        self._html_re  = re.compile(r"<[^>]+>")
        self._char_re  = re.compile(r"[^a-zA-Z0-9\s]")
        self._space_re = re.compile(r"\s+")

    def clean(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        text = text.lower()
        text = self._url_re.sub(" ", text)
        text = self._html_re.sub(" ", text)
        text = self._char_re.sub(" ", text)
        text = self._space_re.sub(" ", text).strip()
        return text

    def tokenize_and_filter(self, text: str) -> list[str]:
        tokens = word_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words and len(t) > 2]
        if self.stemmer:
            tokens = [self.stemmer.stem(t) for t in tokens]
        return tokens

    def process(self, text: str) -> str:
        cleaned = self.clean(text)
        tokens  = self.tokenize_and_filter(cleaned)
        return " ".join(tokens)

    def process_series(self, series: pd.Series) -> pd.Series:
        return series.apply(self.process)


# ─────────────────────────────────────────────
#  FEATURE ENGINEERING
# ─────────────────────────────────────────────
class FeatureEngineer:
    """
    Build a rich feature matrix combining:
      A. TF-IDF features on concatenated query + document text
      B. Handcrafted numeric features (query-document relevance signals)

    Handcrafted features (domain-informed):
      - query_len           : number of words in query
      - doc_len             : number of words in document
      - query_term_overlap  : % of query terms found in document
      - jaccard_similarity  : token-level Jaccard between query and doc
      - doc_avg_word_len    : average word length in document (quality proxy)
      - has_numbers         : document contains numeric data (factual signal)
      - has_url_pattern     : document contains URL-like text (spam signal)
      - doc_unique_ratio    : unique words / total words (diversity signal)
      - query_in_doc_ratio  : how much of query appears verbatim in doc
      - doc_sentence_count  : number of sentences (length/detail signal)
    """

    def __init__(self, max_features: int = 5000, ngram_range: tuple = (1, 2)):
        self.preprocessor = TextPreprocessor()
        self.tfidf = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            sublinear_tf=True,
            min_df=2,
        )
        self._fitted = False

    def _handcrafted(self, df: pd.DataFrame) -> np.ndarray:
        feats = []
        for _, row in df.iterrows():
            q_tokens = set(str(row["query"]).lower().split())
            d_tokens = set(str(row["document"]).lower().split())
            d_words  = str(row["document"]).split()
            q_words  = str(row["query"]).split()

            overlap   = len(q_tokens & d_tokens) / (len(q_tokens) + 1e-9)
            union     = len(q_tokens | d_tokens)
            jaccard   = len(q_tokens & d_tokens) / (union + 1e-9)
            avg_wlen  = np.mean([len(w) for w in d_words]) if d_words else 0
            has_nums  = int(bool(re.search(r"\d+", row["document"])))
            has_url   = int(bool(re.search(r"http|www|\.com|\.org", row["document"])))
            uniq_r    = len(set(d_words)) / (len(d_words) + 1e-9)
            q_in_d    = sum(1 for w in q_words if w.lower() in row["document"].lower())
            q_in_d_r  = q_in_d / (len(q_words) + 1e-9)
            n_sents   = len(re.split(r"[.!?]+", row["document"]))

            feats.append([
                len(q_words),
                len(d_words),
                overlap,
                jaccard,
                avg_wlen,
                has_nums,
                has_url,
                uniq_r,
                q_in_d_r,
                n_sents,
            ])
        return np.array(feats, dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame):
        log.info("Preprocessing text...")
        df = df.copy()
        df["query_clean"] = self.preprocessor.process_series(df["query"])
        df["doc_clean"]   = self.preprocessor.process_series(df["document"])
        df["combined"]    = df["query_clean"] + " " + df["doc_clean"]

        log.info("Building TF-IDF matrix...")
        tfidf_feats = self.tfidf.fit_transform(df["combined"])

        log.info("Engineering handcrafted features...")
        hc_feats    = self._handcrafted(df)
        hc_sparse   = csr_matrix(hc_feats)

        self._fitted = True
        return hstack([tfidf_feats, hc_sparse])

    def transform(self, df: pd.DataFrame):
        if not self._fitted:
            raise RuntimeError("FeatureEngineer must be fit_transform'd before transform.")
        df = df.copy()
        df["query_clean"] = self.preprocessor.process_series(df["query"])
        df["doc_clean"]   = self.preprocessor.process_series(df["document"])
        df["combined"]    = df["query_clean"] + " " + df["doc_clean"]

        tfidf_feats = self.tfidf.transform(df["combined"])
        hc_feats    = self._handcrafted(df)
        hc_sparse   = csr_matrix(hc_feats)
        return hstack([tfidf_feats, hc_sparse])

    def get_feature_names(self) -> list[str]:
        tfidf_names = self.tfidf.get_feature_names_out().tolist()
        hc_names = [
            "query_len", "doc_len", "query_term_overlap", "jaccard_similarity",
            "doc_avg_word_len", "has_numbers", "has_url_pattern",
            "doc_unique_ratio", "query_in_doc_ratio", "doc_sentence_count"
        ]
        return tfidf_names + hc_names


# ─────────────────────────────────────────────
#  MODEL ZOO
# ─────────────────────────────────────────────
def build_models(class_weight: dict) -> dict:
    """Return dictionary of candidate classifiers."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            C=1.0,
            class_weight=class_weight,
            solver="lbfgs",
            multi_class="multinomial",
            random_state=RANDOM_STATE,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            class_weight=class_weight,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            random_state=RANDOM_STATE,
        ),
        "LinearSVC": LinearSVC(
            C=1.0,
            class_weight=class_weight,
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
    }


# ─────────────────────────────────────────────
#  VISUALIZATION
# ─────────────────────────────────────────────
class Visualizer:
    """Generate all evaluation plots and save to reports/figures/."""

    @staticmethod
    def plot_label_distribution(df: pd.DataFrame, split_name: str = "Full Dataset"):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        counts = df["label"].value_counts()
        colors = [LABEL_COLORS[l] for l in counts.index]

        axes[0].bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
        axes[0].set_title(f"Label Distribution — {split_name}", fontsize=13, fontweight="bold")
        axes[0].set_ylabel("Count")
        for i, (label, val) in enumerate(counts.items()):
            axes[0].text(i, val + 5, str(val), ha="center", fontsize=11, fontweight="bold")

        wedges, texts, autotexts = axes[1].pie(
            counts.values, labels=counts.index, colors=colors,
            autopct="%1.1f%%", startangle=140, pctdistance=0.8,
        )
        for at in autotexts:
            at.set_fontsize(11)
        axes[1].set_title("Label Proportion", fontsize=13, fontweight="bold")

        plt.tight_layout()
        path = FIG_DIR / "label_distribution.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"Saved: {path}")

    @staticmethod
    def plot_confusion_matrix(cm: np.ndarray, model_name: str):
        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=LABELS, yticklabels=LABELS,
            linewidths=0.5, ax=ax,
        )
        ax.set_xlabel("Predicted Label", fontsize=12)
        ax.set_ylabel("True Label", fontsize=12)
        ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold")
        plt.tight_layout()
        path = FIG_DIR / f"confusion_matrix_{model_name.lower()}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"Saved: {path}")

    @staticmethod
    def plot_model_comparison(results: dict):
        names    = list(results.keys())
        f1_macro = [results[n]["f1_macro"] for n in names]
        acc      = [results[n]["accuracy"]  for n in names]

        x    = np.arange(len(names))
        w    = 0.35
        fig, ax = plt.subplots(figsize=(10, 5))
        bars1 = ax.bar(x - w/2, f1_macro, w, label="F1 Macro", color="#3498db", alpha=0.85)
        bars2 = ax.bar(x + w/2, acc,      w, label="Accuracy",  color="#2ecc71", alpha=0.85)

        for bar in bars1 + bars2:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=15, ha="right")
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison — F1 Macro vs Accuracy", fontsize=13, fontweight="bold")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        path = FIG_DIR / "model_comparison.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"Saved: {path}")

    @staticmethod
    def plot_feature_lengths(df: pd.DataFrame):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for i, (col, title) in enumerate([("query", "Query Length (words)"),
                                           ("document", "Document Length (words)")]):
            lengths = df[col].str.split().str.len()
            for label in LABELS:
                subset = lengths[df["label"] == label]
                axes[i].hist(subset, bins=30, alpha=0.6, label=label,
                             color=LABEL_COLORS[label], edgecolor="white")
            axes[i].set_title(title, fontsize=12, fontweight="bold")
            axes[i].set_xlabel("Word Count")
            axes[i].set_ylabel("Frequency")
            axes[i].legend()
            axes[i].grid(axis="y", linestyle="--", alpha=0.4)

        plt.suptitle("Text Length Distribution by Label", fontsize=13, fontweight="bold", y=1.02)
        plt.tight_layout()
        path = FIG_DIR / "length_distributions.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"Saved: {path}")

    @staticmethod
    def plot_cross_val_scores(cv_scores: dict):
        fig, ax = plt.subplots(figsize=(10, 5))
        names  = list(cv_scores.keys())
        means  = [cv_scores[n]["mean"] for n in names]
        stds   = [cv_scores[n]["std"]  for n in names]
        colors = ["#3498db", "#e74c3c", "#2ecc71", "#9b59b6"]

        bars = ax.bar(names, means, yerr=stds, capsize=6,
                      color=colors, alpha=0.85, edgecolor="white")
        for bar, mean, std in zip(bars, means, stds):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    mean + std + 0.005,
                    f"{mean:.3f}±{std:.3f}",
                    ha="center", fontsize=9, fontweight="bold")

        ax.set_ylim(0, 1.15)
        ax.set_ylabel("F1 Macro (5-Fold CV)")
        ax.set_title("Cross-Validation Results — All Models", fontsize=13, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        plt.tight_layout()
        path = FIG_DIR / "cross_validation_scores.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        log.info(f"Saved: {path}")


# ─────────────────────────────────────────────
#  MAIN CLASSIFIER CLASS
# ─────────────────────────────────────────────
class SearchQualityClassifier:
    """
    End-to-end search quality classifier.

    Workflow:
      1. Load or generate data
      2. Preprocess & engineer features
      3. Train multiple models + cross-validate
      4. Select best model
      5. Evaluate on held-out test set
      6. Save model + generate full report
    """

    def __init__(self):
        self.feature_engineer = FeatureEngineer(max_features=5000, ngram_range=(1, 2))
        self.label_encoder    = LabelEncoder()
        self.best_model       = None
        self.best_model_name  = None
        self.results          = {}
        self.viz              = Visualizer()

    # ── Data ──────────────────────────────────
    def load_data(self) -> pd.DataFrame:
        processed_path = DATA_DIR / "processed" / "dataset.csv"
        if processed_path.exists():
            log.info(f"Loading existing dataset from {processed_path}")
            return pd.read_csv(processed_path)

        log.info("No existing dataset found. Generating synthetic data...")
        gen = SyntheticDataGenerator(n_samples=1500)
        df  = gen.generate()
        df.to_csv(processed_path, index=False)
        log.info(f"Saved dataset → {processed_path}")
        return df

    # ── Train ──────────────────────────────────
    def train(self):
        log.info("=" * 60)
        log.info("  SEARCH QUALITY CLASSIFIER — TRAINING")
        log.info("=" * 60)

        df = self.load_data()
        self.viz.plot_label_distribution(df)
        self.viz.plot_feature_lengths(df)

        # Encode labels
        y = self.label_encoder.fit_transform(df["label"])

        # Build features
        X = self.feature_engineer.fit_transform(df)
        log.info(f"Feature matrix shape: {X.shape}")

        # Train/test split
        X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
            X, y, df.index, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        # Class weights (handle imbalance)
        classes     = np.unique(y_train)
        class_wts   = compute_class_weight("balanced", classes=classes, y=y_train)
        cw_dict     = dict(zip(classes, class_wts))

        log.info(f"Train: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")
        log.info(f"Class weights: {cw_dict}")

        # Cross-validate all models
        models      = build_models(class_weight=cw_dict)
        cv_scores   = {}
        kf          = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        log.info("\n--- Cross-Validation (5-fold F1 Macro) ---")
        for name, model in models.items():
            t0     = time.time()
            scores = cross_val_score(model, X_train, y_train, cv=kf,
                                     scoring="f1_macro", n_jobs=-1)
            elapsed = time.time() - t0
            cv_scores[name] = {"mean": scores.mean(), "std": scores.std()}
            log.info(f"  {name:<22} F1={scores.mean():.4f} ± {scores.std():.4f}  "
                     f"[{elapsed:.1f}s]")

        self.viz.plot_cross_val_scores(cv_scores)

        # Select best model
        self.best_model_name = max(cv_scores, key=lambda n: cv_scores[n]["mean"])
        log.info(f"\n✓ Best model: {self.best_model_name}")

        # Fit best model on full training set
        self.best_model = models[self.best_model_name]
        self.best_model.fit(X_train, y_train)

        # Evaluate on test set
        y_pred = self.best_model.predict(X_test)
        self._compute_metrics(y_test, y_pred, X_train, X_test,
                              cv_scores, models, y_train)

        # Save model
        self._save_model()
        log.info("\n✓ Training complete! See reports/ for results.")

    # ── Evaluate ──────────────────────────────
    def _compute_metrics(self, y_test, y_pred, X_train, X_test,
                          cv_scores, models, y_train):
        label_names = self.label_encoder.classes_

        acc      = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average="macro")
        f1_weighted = f1_score(y_test, y_pred, average="weighted")
        cm       = confusion_matrix(y_test, y_pred)

        log.info("\n--- Test Set Evaluation ---")
        log.info(f"  Accuracy  : {acc:.4f}")
        log.info(f"  F1 Macro  : {f1_macro:.4f}")
        log.info(f"  F1 Weighted: {f1_weighted:.4f}")
        log.info("\n" + classification_report(y_test, y_pred,
                                               target_names=label_names))

        self.viz.plot_confusion_matrix(cm, self.best_model_name)

        # Compare all models on test set
        test_results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            test_results[name] = {
                "accuracy" : accuracy_score(y_test, preds),
                "f1_macro" : f1_score(y_test, preds, average="macro"),
            }

        self.viz.plot_model_comparison(test_results)

        # Save JSON report
        report = {
            "best_model"     : self.best_model_name,
            "test_accuracy"  : round(acc, 4),
            "test_f1_macro"  : round(f1_macro, 4),
            "test_f1_weighted": round(f1_weighted, 4),
            "cv_scores"      : cv_scores,
            "all_models"     : test_results,
            "labels"         : list(label_names),
            "n_features"     : X_test.shape[1],
        }
        with open(REPORT_PATH, "w") as f:
            json.dump(report, f, indent=2)
        log.info(f"Report saved → {REPORT_PATH}")

    # ── Predict ──────────────────────────────
    def predict(self, query: str, document: str,
                verbose: bool = True) -> dict:
        """
        Predict the quality label for a single (query, document) pair.

        Args:
            query    : The search query string
            document : The document/passage to evaluate
            verbose  : Print a formatted result table

        Returns:
            dict with keys: label, confidence, scores
        """
        if self.best_model is None:
            self.load_model()

        df  = pd.DataFrame([{"query": query, "document": document}])
        X   = self.feature_engineer.transform(df)

        pred_enc = self.best_model.predict(X)[0]
        label    = self.label_encoder.inverse_transform([pred_enc])[0]

        # Confidence scores (if model supports predict_proba)
        scores = {}
        if hasattr(self.best_model, "predict_proba"):
            probs = self.best_model.predict_proba(X)[0]
            scores = dict(zip(self.label_encoder.classes_, probs.round(4)))
            confidence = float(probs.max())
        else:
            confidence = 1.0
            scores = {l: (1.0 if l == label else 0.0) for l in LABELS}

        result = {"label": label, "confidence": round(confidence, 4), "scores": scores}

        if verbose:
            bar = "─" * 55
            print(f"\n{bar}")
            print("  SEARCH QUALITY PREDICTION")
            print(bar)
            print(f"  Query    : {query[:60]}{'...' if len(query)>60 else ''}")
            print(f"  Document : {document[:80]}{'...' if len(document)>80 else ''}")
            print(bar)
            emoji_map = {"GOOD": "✅", "BAD": "❌", "IRRELEVANT": "⚠️"}
            print(f"  Result   : {emoji_map.get(label, '')} {label}  "
                  f"(confidence: {confidence:.1%})")
            if scores:
                print("\n  Class Probabilities:")
                for lbl, prob in sorted(scores.items(), key=lambda x: -x[1]):
                    bar_w = int(prob * 30)
                    print(f"    {lbl:<12} {'█' * bar_w:<30} {prob:.4f}")
            print(bar)

        return result

    # ── Persistence ───────────────────────────
    def _save_model(self):
        artifact = {
            "model"          : self.best_model,
            "feature_engineer": self.feature_engineer,
            "label_encoder"  : self.label_encoder,
            "model_name"     : self.best_model_name,
        }
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(artifact, f)
        log.info(f"Model saved → {MODEL_PATH}")

    def load_model(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"No trained model found at {MODEL_PATH}. Run --mode train first."
            )
        with open(MODEL_PATH, "rb") as f:
            artifact = pickle.load(f)
        self.best_model      = artifact["model"]
        self.feature_engineer = artifact["feature_engineer"]
        self.label_encoder   = artifact["label_encoder"]
        self.best_model_name = artifact["model_name"]
        log.info(f"Model loaded: {self.best_model_name}")

    # ── Batch Evaluate ────────────────────────
    def evaluate_file(self, filepath: str):
        """Evaluate a CSV file with columns: query, document, label (optional)."""
        df = pd.read_csv(filepath)
        required = ["query", "document"]
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"CSV missing required columns: {missing}")

        if self.best_model is None:
            self.load_model()

        X      = self.feature_engineer.transform(df)
        preds  = self.best_model.predict(X)
        labels = self.label_encoder.inverse_transform(preds)
        df["predicted_label"] = labels

        if "label" in df.columns:
            y_true = self.label_encoder.transform(df["label"])
            log.info("\n" + classification_report(y_true, preds,
                                                   target_names=self.label_encoder.classes_))

        out_path = Path(filepath).with_suffix("_predictions.csv")
        df.to_csv(out_path, index=False)
        log.info(f"Predictions saved → {out_path}")
        return df


# ─────────────────────────────────────────────
#  CLI ENTRY POINT
# ─────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(
        description="Search Quality Classifier — train, evaluate, or predict",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode", choices=["train", "evaluate", "predict", "full"],
        default="full",
        help="Operation mode (default: full)"
    )
    parser.add_argument("--query",    type=str, help="Query string for predict mode")
    parser.add_argument("--document", type=str, help="Document string for predict mode")
    parser.add_argument("--input",    type=str, help="CSV file path for batch evaluation")
    return parser.parse_args()


def demo_predictions(clf: SearchQualityClassifier):
    """Run a handful of showcase predictions."""
    examples = [
        {
            "query": "how to learn machine learning fast",
            "document": (
                "A comprehensive roadmap for learning machine learning: start with Python "
                "and NumPy, then master Pandas for data manipulation. Progress to Scikit-learn "
                "for classical algorithms, then explore deep learning with PyTorch or TensorFlow. "
                "Practice on Kaggle competitions and build 3-5 portfolio projects."
            ),
        },
        {
            "query": "best data visualization tools 2024",
            "document": (
                "BUY NOW! Amazing deals on kitchen appliances. Discount up to 70%. "
                "Free shipping on orders over $50. Click here for exclusive offers. "
                "Subscribe to our newsletter for more deals!"
            ),
        },
        {
            "query": "python pandas tutorial",
            "document": (
                "The Great Wall of China stretches over 13,000 miles and was built during "
                "multiple Chinese dynasties starting from the 7th century BC. It served as "
                "a defensive fortification against nomadic invasions from the north."
            ),
        },
    ]

    print("\n" + "═" * 60)
    print("  DEMO PREDICTIONS")
    print("═" * 60)
    for ex in examples:
        clf.predict(ex["query"], ex["document"], verbose=True)


def main():
    args = parse_args()
    clf  = SearchQualityClassifier()

    if args.mode == "train":
        clf.train()

    elif args.mode == "evaluate":
        if args.input:
            clf.evaluate_file(args.input)
        else:
            log.info("No --input provided. Running demo predictions...")
            clf.load_model()
            demo_predictions(clf)

    elif args.mode == "predict":
        if not args.query or not args.document:
            log.error("--predict mode requires --query and --document arguments.")
            return
        clf.load_model()
        clf.predict(args.query, args.document)

    elif args.mode == "full":
        clf.train()
        demo_predictions(clf)

    log.info("\nDone. Check reports/figures/ for all visualizations.")


if __name__ == "__main__":
    main()
