# 📡 Social Media Sentiment Analysis — Brand Monitoring

A complete **Data Analytics + ML project** for tracking and analyzing brand sentiment across social media platforms.

---

## 🗂️ Project Structure

```
sentiment_analysis_project/
│
├── 01_data_collection.ipynb       # Data collection (simulated + Twitter/Reddit API)
├── 02_eda_visualization.ipynb     # EDA, charts, word clouds, trends
├── 03_ml_model.ipynb              # NLP preprocessing, ML training, evaluation
│
├── dashboard/
│   └── app.py                     # Streamlit interactive dashboard
│
├── data/
│   └── raw_social_data.csv        # Auto-generated after running notebook 01
│
├── models/
│   ├── best_model.pkl             # Saved model (after running notebook 03)
│   ├── tfidf_vectorizer.pkl       # TF-IDF feature extractor
│   └── label_encoder.pkl          # Label encoder
│
├── outputs/
│   ├── sentiment_distribution.png
│   ├── sentiment_by_brand.html
│   ├── platform_heatmap.png
│   ├── sentiment_trend.html
│   ├── engagement_distribution.png
│   ├── wordclouds.png
│   ├── brand_score.html
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Notebooks in Order
```
Jupyter Notebook → Run 01 → 02 → 03
```

### 3. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 📚 Module Details

### Module 1 — Data Collection (`01_data_collection.ipynb`)
| Feature | Details |
|---|---|
| Simulated Dataset | 2,000 brand mentions (Nike, Apple, Tesla, Amazon, Zomato) |
| Platforms | Twitter, Reddit, Instagram, LinkedIn |
| Fields | text, brand, platform, sentiment, likes, retweets, timestamp, username, followers |
| Twitter API | Optional Tweepy v2 integration (just add Bearer Token) |
| Reddit API | Optional PRAW integration |

### Module 2 — EDA (`02_eda_visualization.ipynb`)
- Sentiment distribution (bar + pie)
- Sentiment by brand (grouped bar)
- Platform × Sentiment heatmap
- Daily sentiment trend (interactive Plotly)
- Engagement analysis (likes/retweets histogram)
- Word clouds per sentiment
- Brand sentiment score KPI

### Module 3 — ML Model (`03_ml_model.ipynb`)

**Text Preprocessing Pipeline:**
1. Lowercasing + URL/handle removal
2. Punctuation removal
3. Stopword removal
4. WordNet Lemmatization

**Feature Engineering:**
- TF-IDF (8,000 features, unigrams + bigrams)
- VADER sentiment scores (pos, neg, neu, compound)
- Combined sparse matrix

**Models Trained:**
| Model | Notes |
|---|---|
| Logistic Regression | Fast, strong baseline |
| Linear SVM | Best for high-dimensional text |
| Random Forest | Ensemble, handles non-linearity |

**Evaluation:** Accuracy, F1 (weighted), confusion matrix, 5-fold cross-validation

### Module 4 — Dashboard (`dashboard/app.py`)
Two modes:
- **📊 Dashboard** — Filter by brand/platform/sentiment, view KPIs, charts, trend, heatmap
- **🔍 Live Predictor** — Single text OR batch CSV upload → sentiment prediction with VADER score breakdown

---

## 🛠️ Customization

### Add Your Own Brand
In `01_data_collection.ipynb`:
```python
BRANDS = ['Nike', 'Apple', 'Tesla', 'Amazon', 'Zomato', 'YourBrand']
```

### Use Real Twitter Data
```python
BEARER_TOKEN = 'your_token_here'
# Uncomment Section 1B in notebook 01
```

### Improve the Model
Try in notebook 03:
```python
from sklearn.ensemble import GradientBoostingClassifier
from xgboost import XGBClassifier
```

---

## 📊 Sample Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | ~0.87 | ~0.86 |
| Linear SVM | ~0.89 | ~0.88 |
| Random Forest | ~0.85 | ~0.84 |

> Results vary with dataset size and class balance.

---

## 🎯 Key Learnings

- End-to-end NLP pipeline (collect → clean → feature engineer → model → deploy)
- Text feature engineering with TF-IDF + lexicon-based VADER
- Multi-class sentiment classification
- Interactive dashboards with Streamlit + Plotly
- Model persistence with joblib

---

## 📝 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| NLP | NLTK, VADER, scikit-learn TF-IDF |
| ML | scikit-learn (LR, SVM, RF) |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Data | Pandas, NumPy |
| Optional APIs | Tweepy (Twitter), PRAW (Reddit) |

---

## 🔮 Future Improvements

- [ ] Fine-tune BERT / RoBERTa for higher accuracy
- [ ] Real-time streaming with Kafka or Tweepy Streaming API
- [ ] Aspect-based sentiment (not just overall polarity)
- [ ] Competitor comparison module
- [ ] Alert system (email/Slack) for negative sentiment spikes
- [ ] Deploy dashboard on Streamlit Cloud or Heroku

---

*Built for learning Data Analytics + ML — feel free to extend and customize!*
