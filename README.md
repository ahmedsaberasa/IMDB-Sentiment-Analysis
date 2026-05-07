# 🎬 IMDB Sentiment Analysis
### A Comprehensive Benchmark of 10 Machine Learning Algorithms

A full NLP pipeline that classifies movie reviews as **positive** or **negative** using the IMDB 50,000 reviews dataset. The project benchmarks 10 supervised learning algorithms across two feature extraction methods (TF-IDF and Bag of Words), with a bonus Word2Vec semantic embeddings section.

---

## 📊 Results

![Benchmark Results Table](imdb_sentiment_analysis/images/results_table.png)

![Accuracy Chart](imdb_sentiment_analysis/images/accuracy_chart.png)

---

## 📁 Project Structure

```
├── IMDB_Sentiment_Analysis.ipynb   # Main notebook
├── IMDB Dataset.csv                # Dataset (download link below)
├── images/
│   ├── results_table.png
│   ├── accuracy_chart.png
│   ├── confusion_matrix.png
│   └── feature_comparison.png
└── README.md
```

---

## 🗂️ Dataset

**IMDB 50K Movie Reviews** — Binary sentiment classification dataset.

- 50,000 reviews (25K positive / 25K negative) — perfectly balanced
- Download from Kaggle: [IMDB Dataset of 50K Movie Reviews](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
- Place the downloaded `IMDB Dataset.csv` in the same folder as the notebook

---

## ⚙️ Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk gensim
```

Also make sure NLTK data is downloaded — the first cell handles this automatically.

---

## 🔧 Pipeline Overview

### 1. Text Preprocessing
Each review goes through a 6-step cleaning pipeline:

| Step | Method | Purpose |
|------|--------|---------|
| HTML Removal | `re.sub` | Strip `<br>` and other HTML tags |
| Lowercasing | `.lower()` | Normalize case |
| Alpha Filter | `re.sub` | Keep letters only |
| Tokenization | `str.split()` | Split into words |
| Stopword Removal | NLTK stopwords | Remove common words |
| Stemming | SnowballStemmer | Reduce words to root form |

> Preprocessing runs in **parallel across all CPU cores** for speed (~30–60s instead of 10+ minutes).

### 2. Feature Extraction
Two vectorization methods are tested side by side:
- **TF-IDF** — weights rare, informative words higher
- **Bag of Words (BoW)** — simple word count presence (binary)

Both use a vocabulary of **10,000 features**.

### 3. Train/Test Split
**70% training / 30% testing**, stratified to preserve class balance.

---

## 🤖 Models

10 classifiers are benchmarked, all trained on TF-IDF features:

| Model | Notes |
|-------|-------|
| Logistic Regression | Strong linear baseline for text |
| Complement Naive Bayes | Designed for text classification |
| SVM (Linear Kernel) | Excellent on sparse high-dim data |
| Passive Aggressive | Online learning, fast convergence |
| Decision Tree | Interpretable, prone to overfit |
| Random Forest | Ensemble of 100 trees |
| Extra Trees | Faster than Random Forest |
| AdaBoost | Boosting on weak learners |
| K-Nearest Neighbors | Cosine similarity on sparse vectors |
| MLP Classifier | 1 hidden layer (200 neurons) |

---

## 📈 Evaluation

Models are evaluated on 4 metrics:

- **Accuracy** — overall correct predictions
- **Precision** — of predicted positives, how many are correct
- **Recall** — of actual positives, how many were caught
- **F1-Score** — harmonic mean of precision and recall

### Confusion Matrices (Best vs Worst Model)

![Confusion Matrices](imdb_sentiment_analysis/images/confusion_matrix.png)

---

## 🧪 Bonus: Feature Extraction Comparison

Logistic Regression is re-evaluated using all three feature methods to compare their effectiveness:

![Feature Comparison](imdb_sentiment_analysis/images/feature_comparison.png)

| Method | Description |
|--------|-------------|
| Bag of Words | Binary word presence |
| TF-IDF | Weighted word importance |
| Word2Vec (Skip-gram) | 200-dim semantic embeddings |

---

## 🚀 How to Run

1. Clone or download this repository
2. Download `IMDB Dataset.csv` from Kaggle and place it in the project folder
3. Open `IMDB_Sentiment_Analysis.ipynb` in Jupyter
4. Run all cells top to bottom — each cell prints progress so you can track it

> **Note:** The SVM and tree ensemble cells take the longest (~1–3 min each). The notebook prints `[X/10] Training...` so you know it's still running.


