# Data Directory

This folder contains all datasets used by the Search Quality Classifier.

---

## Directory Structure

```
data/
├── raw/              # Original, unprocessed data (do NOT edit)
├── processed/        # Cleaned, ready-to-use CSV files
│   └── dataset.csv   # Auto-generated on first run
└── sample/           # Small samples for quick testing
    └── quick_test.csv
```

---

## Dataset Schema

All CSV files must follow this schema:

| Column     | Type   | Description                                    | Example                              |
|------------|--------|------------------------------------------------|--------------------------------------|
| `query`    | string | The user's search query                        | `"best python libraries for data science"` |
| `document` | string | The candidate document / search result snippet | `"Pandas and NumPy are the most used..."` |
| `label`    | string | Quality label: `GOOD`, `BAD`, or `IRRELEVANT`  | `"GOOD"`                             |
| `id`       | int    | Unique row identifier (auto-assigned)          | `42`                                 |
| `topic`    | string | Topic category (optional, for analysis)        | `"machine learning"`                 |

---

## Label Definitions

| Label        | Meaning                                                                        |
|--------------|--------------------------------------------------------------------------------|
| `GOOD`       | The document is **highly relevant** and directly answers the query. Authoritative, accurate, and useful. |
| `BAD`        | The document is **low quality** — spam, misleading, poorly written, or tangentially related. |
| `IRRELEVANT` | The document is **completely off-topic**. Zero relation to the query intent.   |

---

## Auto-Generated Synthetic Dataset

On first run, `search_quality_classifier.py` automatically generates a **synthetic dataset** of 1,500 query-document pairs and saves it to `data/processed/dataset.csv`.

The synthetic data is modeled after real annotation guidelines from:
- **MS MARCO** (Microsoft MAchine Reading COmprehension)
- **TREC Web Track** relevance annotation standards
- **Google Search Quality Rater Guidelines** (public document)

---

## Using Real MS MARCO Data

For best model performance, replace the synthetic data with the real **MS MARCO Passage Ranking** dataset:

### Step 1 — Download

```bash
# Official download (requires wget or curl)
wget https://msmarco.blob.core.windows.net/msmarcoranking/collectionandqueries.tar.gz
tar -xzf collectionandqueries.tar.gz -C data/raw/

# Or use the Hugging Face datasets library (recommended)
pip install datasets
```

### Step 2 — Load with Hugging Face

```python
from datasets import load_dataset

# Load MS MARCO
dataset = load_dataset("ms_marco", "v1.1", split="train[:5000]")
df = dataset.to_pandas()

# The dataset has columns: query, passages (dict with is_selected, passage_text)
# Map is_selected -> GOOD, others -> BAD
```

### Step 3 — Convert to Classifier Format

```python
import pandas as pd

records = []
for _, row in df.iterrows():
    query = row["query"]
    passages = row["passages"]
    for text, selected in zip(passages["passage_text"], passages["is_selected"]):
        label = "GOOD" if selected == 1 else "BAD"
        records.append({"query": query, "document": text, "label": label})

ms_marco_df = pd.DataFrame(records)
ms_marco_df.to_csv("data/processed/dataset.csv", index=False)
print(f"Saved {len(ms_marco_df)} records")
```

### Step 4 — Add IRRELEVANT Examples

MS MARCO only has GOOD/BAD. To add IRRELEVANT examples:

```python
# Pair queries with random passages from different topics
import random

queries = ms_marco_df["query"].tolist()
docs    = ms_marco_df["document"].tolist()

irrelevant_records = []
for q in random.sample(queries, k=1000):
    # Pair with a passage from a completely different random query
    random_doc = random.choice(docs)
    irrelevant_records.append({"query": q, "document": random_doc, "label": "IRRELEVANT"})

irrelevant_df = pd.DataFrame(irrelevant_records)
final_df = pd.concat([ms_marco_df, irrelevant_df]).sample(frac=1).reset_index(drop=True)
final_df.to_csv("data/processed/dataset.csv", index=False)
```

---

## Alternative Datasets (BEIR Benchmark)

The **BEIR** (Benchmarking IR) collection contains multiple IR datasets in a unified format:

```python
from beir import util
from beir.datasets.data_loader import GenericDataLoader

# Example: Download TREC-COVID dataset
dataset = "trec-covid"
url = f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip"
util.download_and_unzip(url, "data/raw/")

corpus, queries, qrels = GenericDataLoader("data/raw/trec-covid").load(split="test")
# qrels maps query_id -> doc_id -> relevance_score (0=IRRELEVANT, 1=BAD, 2=GOOD)
```

Available BEIR datasets: `msmarco`, `trec-covid`, `nfcorpus`, `nq`, `hotpotqa`, `fiqa`, `arguana`, `webis-touche2020`, `dbpedia-entity`, `scidocs`, `fever`, `climate-fever`, `scifact`

---

## Data Quality Guidelines

Before training, ensure your dataset meets these standards:

- [ ] No null values in `query`, `document`, or `label` columns
- [ ] Labels are exactly `GOOD`, `BAD`, or `IRRELEVANT` (case-sensitive)
- [ ] Query length: 3–20 words (typical)
- [ ] Document length: 20–300 words (typical passage length)
- [ ] Balanced labels (target ratio: GOOD ~40%, BAD ~35%, IRRELEVANT ~25%)
- [ ] No duplicate (query, document) pairs
- [ ] Text encoding: UTF-8

Run validation before training:
```python
from src.utils import load_csv_safe
df = load_csv_safe("data/processed/dataset.csv")
```

---

## .gitignore Note

Large data files (`data/raw/`, `data/processed/*.csv`) are excluded from git tracking.
Only the `data/sample/` folder is committed. Download or generate your own dataset locally.
