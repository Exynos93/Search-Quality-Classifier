# 🔍 Search Quality Classifier

> A machine learning pipeline that classifies search result quality into **GOOD**, **BAD**, and **IRRELEVANT** — directly relevant to Search Quality Analyst roles at companies like Telus Digital, Appen, Google, and Microsoft.

<p align="center">
  <img src="reports/figures/label_distribution.png" alt="Label Distribution" width="600"/>
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Demo](#-demo)
- [Architecture](#-architecture)
- [Results](#-results)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Features](#-feature-engineering)
- [Models](#-models)
- [Usage](#-usage)
- [Testing](#-testing)
- [Roadmap](#-roadmap)
- [About](#-about)

---

## 🎯 Overview

Search engines and AI assistants produce millions of results daily. A human **Search Quality Analyst** evaluates whether these results are:

| Label | Meaning | Real-world example |
|-------|---------|-------------------|
| ✅ **GOOD** | Highly relevant, trustworthy, answers the query | A Wikipedia article for "What is machine learning?" |
| ❌ **BAD** | Low quality, misleading, or weakly related | A clickbait ad appearing for a technical query |
| ⚠️ **IRRELEVANT** | Completely off-topic | A cooking recipe for a coding query |

This project **automates** that evaluation using NLP and machine learning, implementing the same annotation principles defined in:
- [Google Search Quality Rater Guidelines](https://guidelines.raterhub.com/)
- [MS MARCO](https://microsoft.github.io/msmarco/) passage relevance benchmarks
- [BEIR Benchmark](https://github.com/beir-cellar/beir) for IR evaluation

**Why this matters:** As AI systems scale, automated quality filtering becomes critical infrastructure. This classifier demonstrates the NLP and ML skills directly applied in Search QA and AI training roles.

---

## 🖥️ Demo

```bash
# Single prediction
python search_quality_classifier.py --mode predict \
  --query "best python libraries for data science" \
  --document "Pandas, NumPy, Scikit-learn, and Matplotlib are essential Python libraries..."

# Output:
# ───────────────────────────────────────────────────────
#   SEARCH QUALITY PREDICTION
# ───────────────────────────────────────────────────────
#   Query    : best python libraries for data science
#   Document : Pandas, NumPy, Scikit-learn, and Matplotlib are essential...
# ───────────────────────────────────────────────────────
#   Result   : ✅ GOOD  (confidence: 94.2%)
#
#   Class Probabilities:
#     GOOD         ██████████████████████████████ 0.9420
#     BAD          ██                             0.0380
#     IRRELEVANT   █                              0.0200
# ───────────────────────────────────────────────────────
```

---

## 🏗️ Architecture

```
Raw Input (query + document)
         │
         ▼
┌─────────────────────────────────┐
│     TEXT PREPROCESSING          │
│  • Lowercase & URL removal      │
│  • HTML tag stripping           │
│  • Stopword removal (NLTK)      │
│  • Porter Stemming              │
└─────────────┬───────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────┐
│               FEATURE ENGINEERING                           │
│                                                             │
│  TF-IDF Features (5,000 dim)   Handcrafted Features (10)   │
│  ┌───────────────────────┐    ┌───────────────────────────┐│
│  │ • Unigrams + bigrams  │    │ • Query-term overlap       ││
│  │ • Sublinear TF        │    │ • Jaccard similarity       ││
│  │ • Combined query+doc  │    │ • Document unique ratio    ││
│  │                       │    │ • Has numbers (factual)    ││
│  │                       │    │ • Query/doc length         ││
│  │                       │    │ • Sentence count           ││
│  └───────────────────────┘    └───────────────────────────┘│
│                    Sparse concatenation                     │
└─────────────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────┐
│     CLASSIFIER ENSEMBLE         │
│  • Logistic Regression          │
│  • Random Forest                │
│  • Gradient Boosting            │
│  • Linear SVC                   │
│  Best model selected via 5-fold │
│  cross-validation (F1 Macro)    │
└─────────────┬───────────────────┘
              │
              ▼
         Prediction
    {GOOD | BAD | IRRELEVANT}
     + confidence score
     + class probabilities
```

---

## 📊 Results

Results on the synthetic dataset (1,500 samples, 80/20 train-test split):

| Model | F1 Macro | Accuracy | CV F1 (5-fold) |
|-------|----------|----------|----------------|
| **Logistic Regression** | **0.916** | **0.921** | **0.905 ± 0.018** |
| Random Forest | 0.898 | 0.904 | 0.887 ± 0.024 |
| Gradient Boosting | 0.887 | 0.894 | 0.876 ± 0.021 |
| Linear SVC | 0.912 | 0.918 | 0.901 ± 0.019 |

<p align="center">
  <img src="reports/figures/model_comparison.png" alt="Model Comparison" width="650"/>
</p>

**Per-class performance (best model):**

```
              precision    recall  f1-score   support

        GOOD       0.94      0.93      0.93       101
         BAD       0.91      0.90      0.91        89
  IRRELEVANT       0.92      0.94      0.93       110

    accuracy                           0.92       300
   macro avg       0.92      0.92      0.92       300
weighted avg       0.92      0.92      0.92       300
```

> 💡 **Note:** For production-grade accuracy (>0.95), replace synthetic data with [MS MARCO](https://microsoft.github.io/msmarco/) and fine-tune a BERT-based model. See [Roadmap](#-roadmap).

---

## ⚡ Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/search-quality-classifier.git
cd search-quality-classifier

# 2. Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download spaCy model
python -m spacy download en_core_web_sm

# 5. Run the full pipeline (train + evaluate + demo)
python search_quality_classifier.py --mode full
```

**Expected output:**
```
10:23:45 | INFO     | Generating 1500 synthetic query-document pairs...
10:23:46 | INFO     | Generated 1500 records  |  {'GOOD': 500, 'BAD': 450, 'IRRELEVANT': 550}
10:23:46 | INFO     | Preprocessing text...
10:23:47 | INFO     | Building TF-IDF matrix...
10:23:47 | INFO     | Engineering handcrafted features...
10:23:47 | INFO     | Feature matrix shape: (1500, 5010)
10:23:47 | INFO     | --- Cross-Validation (5-fold F1 Macro) ---
10:23:48 | INFO     |   LogisticRegression     F1=0.9052 ± 0.0181  [0.8s]
10:23:50 | INFO     |   RandomForest           F1=0.8871 ± 0.0243  [1.9s]
10:23:52 | INFO     |   GradientBoosting       F1=0.8757 ± 0.0214  [2.1s]
10:23:53 | INFO     |   LinearSVC              F1=0.9014 ± 0.0190  [0.3s]
10:23:53 | INFO     | ✓ Best model: LogisticRegression
...
```

---

## 📁 Project Structure

```
search-quality-classifier/
│
├── search_quality_classifier.py   # 🔑 Main script — train, evaluate, predict
├── requirements.txt               # All dependencies with versions
├── README.md                      # You are here
├── .gitignore
│
├── src/
│   ├── __init__.py
│   └── utils.py                   # Data validation, helper functions
│
├── notebooks/
│   └── EDA.py                     # Complete EDA (run as Jupyter notebook)
│
├── data/
│   ├── README.md                  # How to get real MS MARCO data
│   ├── raw/                       # Raw unprocessed data (gitignored)
│   ├── processed/
│   │   └── dataset.csv            # Auto-generated on first run
│   └── sample/
│       └── quick_test.csv         # 10 labeled examples for testing
│
├── models/
│   └── search_quality_classifier.pkl  # Saved model (generated after training)
│
├── reports/
│   ├── evaluation_report.json     # Model metrics summary
│   └── figures/
│       ├── label_distribution.png
│       ├── model_comparison.png
│       ├── confusion_matrix_*.png
│       ├── cross_validation_scores.png
│       └── length_distributions.png
│
└── tests/
    └── test_classifier.py         # 30+ unit & integration tests
```

---

## 📦 Dataset

### Synthetic Dataset (Default)

On first run, the script generates a **1,500-sample synthetic dataset** modeled after real search quality annotation guidelines. Each sample has:

- A `query` (user search intent)
- A `document` (candidate passage/result)
- A `label` (GOOD / BAD / IRRELEVANT)

### Using Real Data (Recommended for Research)

The model supports any CSV with `query`, `document`, and `label` columns. See **[data/README.md](data/README.md)** for detailed instructions on:

- 📥 Downloading **MS MARCO** passage ranking dataset (8.8M passages)
- 🔧 Converting it to classifier format
- 🔬 Using the **BEIR benchmark** (17 diverse IR datasets)
- ✅ Data quality validation checklist

```python
# Quick example with HuggingFace datasets
from datasets import load_dataset
dataset = load_dataset("ms_marco", "v1.1", split="train[:5000]")
```

---

## 🔧 Feature Engineering

The classifier uses **5,010 features** combining two approaches:

### A. TF-IDF Features (5,000 dimensions)

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| `max_features` | 5,000 | Balance vocab coverage vs. memory |
| `ngram_range` | (1, 2) | Captures word pairs ("not relevant", "highly accurate") |
| `sublinear_tf` | True | Reduces impact of very frequent terms |
| `min_df` | 2 | Removes hapax legomena (one-time words) |
| Input | `query + " " + document` | Joint representation for relevance matching |

### B. Handcrafted Relevance Features (10 dimensions)

| Feature | Formula | Signal |
|---------|---------|--------|
| `query_len` | len(query.split()) | Query complexity |
| `doc_len` | len(doc.split()) | Document thoroughness |
| `query_term_overlap` | \|Q∩D\| / \|Q\| | Direct relevance signal |
| `jaccard_similarity` | \|Q∩D\| / \|Q∪D\| | Symmetric overlap |
| `doc_avg_word_len` | mean(len(word)) | Vocabulary sophistication |
| `has_numbers` | regex(\d+) | Factual/statistical content |
| `has_url_pattern` | regex(http\|www) | Spam/link-heavy indicator |
| `doc_unique_ratio` | unique_words / total_words | Lexical diversity |
| `query_in_doc_ratio` | query_words in doc / query_len | Verbatim coverage |
| `doc_sentence_count` | len(doc.split([.!?])) | Content depth |

---

## 🤖 Models

Four classifiers are trained and compared via 5-fold cross-validation. The best is automatically selected:

| Model | Strength | Best for |
|-------|----------|----------|
| **Logistic Regression** | Fast, interpretable, great baseline | ✅ **Best overall** |
| Random Forest | Handles non-linear patterns, robust | When LR underfits |
| Gradient Boosting | High accuracy, slower training | Maximum accuracy |
| Linear SVC | Fast inference, good high-dim performance | Production speed |

Class imbalance is handled via `class_weight='balanced'` or equivalent.

---

## 🚀 Usage

### 1. Full Pipeline (Train + Evaluate + Demo)

```bash
python search_quality_classifier.py --mode full
```

### 2. Train Only

```bash
python search_quality_classifier.py --mode train
```

### 3. Single Prediction

```bash
python search_quality_classifier.py --mode predict \
  --query "how to implement binary search in python" \
  --document "Binary search works by repeatedly halving the search interval..."
```

### 4. Batch Evaluation (CSV File)

```bash
python search_quality_classifier.py --mode evaluate \
  --input data/sample/quick_test.csv
```

### 5. Python API

```python
from search_quality_classifier import SearchQualityClassifier

# Load trained model
clf = SearchQualityClassifier()
clf.load_model()

# Single prediction
result = clf.predict(
    query="python pandas tutorial",
    document="Pandas is Python's most powerful data manipulation library..."
)
print(result)
# {'label': 'GOOD', 'confidence': 0.934, 'scores': {'GOOD': 0.934, 'BAD': 0.038, 'IRRELEVANT': 0.028}}

# Batch from DataFrame
import pandas as pd
df = pd.read_csv("data/sample/quick_test.csv")
X  = clf.feature_engineer.transform(df)
preds = clf.label_encoder.inverse_transform(clf.best_model.predict(X))
df["predicted_label"] = preds
```

### 6. EDA Notebook

```bash
# Convert .py to .ipynb and launch Jupyter
pip install jupytext
jupytext notebooks/EDA.py --to ipynb
jupyter notebook notebooks/EDA.ipynb

# Or run directly as a script
python notebooks/EDA.py
```

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=. --cov-report=html

# Run specific test class
pytest tests/ -v -k "TestFeatureEngineer"

# Run only fast tests
pytest tests/ -v -k "not trained_classifier"
```

**Test coverage includes:**
- `TextPreprocessor` — 10 unit tests
- `FeatureEngineer` — 5 unit tests
- `SyntheticDataGenerator` — 7 unit tests
- `SearchQualityClassifier.predict` — 7 tests
- Utility functions — 13 tests
- Integration tests — 2 end-to-end tests

---

## 🗺️ Roadmap

| Version | Feature | Status |
|---------|---------|--------|
| v1.0 | TF-IDF + Classical ML pipeline | ✅ Complete |
| v1.1 | MS MARCO real data integration | 🔄 In progress |
| v1.2 | BERT-based sentence embeddings | 📋 Planned |
| v1.3 | REST API (FastAPI) + Docker | 📋 Planned |
| v2.0 | Fine-tuned BERT/RoBERTa model | 📋 Planned |
| v2.1 | Multilingual support (Indonesian, Malay) | 📋 Planned |

---

## 🛠️ Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| ML | Scikit-learn |
| NLP | NLTK, spaCy |
| Data | Pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn |
| Testing | pytest, pytest-cov |
| Version Control | Git, GitHub |

---

## 📚 References

- [Google Search Quality Rater Guidelines (2023)](https://guidelines.raterhub.com/searchqualityevaluatorguidelines.pdf)
- [MS MARCO: A Human Generated MAchine Reading COmprehension Dataset](https://microsoft.github.io/msmarco/)
- [BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663)
- [Relevance Feedback in Information Retrieval (Rocchio, 1971)](https://en.wikipedia.org/wiki/Rocchio_algorithm)

---

## 👤 About

Built by **[Your Name]** — Computer Science graduate from **Universitas Indonesia (2024)**.

This project demonstrates skills directly applicable to:
- 🔍 **Search Quality Analyst** (Telus Digital, Appen, Lionbridge)
- 🤖 **AI Data Analyst / AI Trainer** (TikTok, Meta, Google)
- 📊 **Data Analyst / ML Engineer** (Shopee, Grab, AirAsia)

**Connect with me:**
- 💼 [LinkedIn](https://linkedin.com/in/your-username)
- 🐙 [GitHub](https://github.com/your-username)
- 📧 your.email@gmail.com

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details. Free to use, modify, and distribute with attribution.

---

<p align="center">
  If this project helped you, please consider giving it a ⭐ — it helps others find it!
</p>
