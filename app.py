"""
📡 Brand Sentiment Monitor — Streamlit Dashboard
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib, re, os
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from scipy.sparse import hstack, csr_matrix
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Brand Sentiment Monitor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
  .metric-card {
    background: linear-gradient(135deg, #1e3a5f, #2980b9);
    border-radius: 12px; padding: 16px; color: white;
    text-align: center; margin-bottom: 10px;
  }
  .metric-value { font-size: 2rem; font-weight: 700; }
  .metric-label { font-size: 0.85rem; opacity: 0.8; }
</style>
""", unsafe_allow_html=True)

# ── NLP helpers ───────────────────────────────────────────────────────────────
nltk.download('stopwords', quiet=True)
nltk.download('wordnet',   quiet=True)
nltk.download('omw-1.4',   quiet=True)

LEMMATIZER = WordNetLemmatizer()
STOP_WORDS  = set(stopwords.words('english'))
VADER       = SentimentIntensityAnalyzer()

def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens
              if t not in STOP_WORDS and len(t) > 2]
    return ' '.join(tokens)

# ── Paths (always relative to this file) ─────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_PATH  = os.path.join(BASE_DIR, 'data', 'raw_social_data.csv')
MODEL_DIR  = os.path.join(BASE_DIR, 'models')

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = joblib.load(os.path.join(MODEL_DIR, 'best_model.pkl'))
        tfidf = joblib.load(os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
        le    = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
        return model, tfidf, le
    except Exception as e:
        return None, None, None

model, tfidf, le = load_model()

def predict_sentiment_ml(texts):
    if model is None:
        return ['(model not trained)'] * len(texts)
    cleaned     = [clean_text(t) for t in texts]
    tfidf_feats = tfidf.transform(cleaned)
    vader_feats = np.array([[VADER.polarity_scores(t)['pos'],
                              VADER.polarity_scores(t)['neg'],
                              VADER.polarity_scores(t)['neu'],
                              VADER.polarity_scores(t)['compound']] for t in texts])
    X      = hstack([tfidf_feats, csr_matrix(vader_feats)])
    preds  = model.predict(X)
    return list(le.inverse_transform(preds))

def vader_label(text):
    score = VADER.polarity_scores(text)['compound']
    if score >= 0.05:  return 'positive'
    if score <= -0.05: return 'negative'
    return 'neutral'

# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv(DATA_PATH, parse_dates=['timestamp'])
        df['date'] = df['timestamp'].dt.date
        return df
    except Exception as e:
        return pd.DataFrame()

df = load_data()

COLORS = {'positive': '#2ecc71', 'negative': '#e74c3c', 'neutral': '#95a5a6'}

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📡 Brand Monitor")
    st.markdown("---")
    mode = st.radio("Mode", ["📊 Dashboard", "🔍 Live Predictor"], index=0)

    if not df.empty:
        st.markdown("### Filters")
        brands     = st.multiselect("Brand",     sorted(df['brand'].unique()),     default=list(df['brand'].unique()))
        platforms  = st.multiselect("Platform",  sorted(df['platform'].unique()),  default=list(df['platform'].unique()))
        sentiments = st.multiselect("Sentiment", ['positive','neutral','negative'], default=['positive','neutral','negative'])
        filtered   = df[
            df['brand'].isin(brands) &
            df['platform'].isin(platforms) &
            df['sentiment'].isin(sentiments)
        ]
    else:
        filtered = df

    st.markdown("---")
    st.caption("Run notebooks 01→03 first to generate data & model.")

# ── DASHBOARD ─────────────────────────────────────────────────────────────────
if mode == "📊 Dashboard":
    st.title("📡 Brand Sentiment Monitor")
    st.markdown("Real-time brand health monitoring across social media platforms.")

    if filtered.empty:
        st.warning("No data loaded. Run **01_data_collection.ipynb** first.")
    else:
        total    = len(filtered)
        pos_pct  = (filtered['sentiment'] == 'positive').mean() * 100
        neg_pct  = (filtered['sentiment'] == 'negative').mean() * 100
        neu_pct  = (filtered['sentiment'] == 'neutral').mean()  * 100
        score_map = {'positive': 1, 'neutral': 0, 'negative': -1}
        brand_score = filtered['sentiment'].map(score_map).mean()

        c1, c2, c3, c4, c5 = st.columns(5)
        for col, val, label, color in [
            (c1, f"{total:,}",        "Total Mentions", "#2980b9"),
            (c2, f"{pos_pct:.1f}%",   "Positive",       "#2ecc71"),
            (c3, f"{neg_pct:.1f}%",   "Negative",       "#e74c3c"),
            (c4, f"{neu_pct:.1f}%",   "Neutral",        "#95a5a6"),
            (c5, f"{brand_score:+.2f}", "Sentiment Score","#f39c12"),
        ]:
            col.markdown(f"""
            <div class="metric-card" style="background:linear-gradient(135deg,{color}cc,{color});">
              <div class="metric-value">{val}</div>
              <div class="metric-label">{label}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Sentiment by Brand")
            brand_sent = (filtered.groupby(['brand','sentiment'])
                          .size().unstack(fill_value=0)
                          .apply(lambda r: r/r.sum()*100, axis=1)
                          .reset_index().melt(id_vars='brand'))
            fig = px.bar(brand_sent, x='brand', y='value', color='sentiment',
                         color_discrete_map=COLORS, barmode='group',
                         labels={'value':'%','brand':'Brand'}, height=350)
            fig.update_layout(margin=dict(t=10,b=10), legend_title='')
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Platform Distribution")
            plat = filtered.groupby(['platform','sentiment']).size().reset_index(name='count')
            fig2 = px.bar(plat, x='platform', y='count', color='sentiment',
                          color_discrete_map=COLORS, barmode='stack',
                          labels={'count':'Mentions','platform':'Platform'}, height=350)
            fig2.update_layout(margin=dict(t=10,b=10), legend_title='')
            st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Sentiment Trend Over Time")
        daily = filtered.groupby(['date','sentiment']).size().reset_index(name='count')
        daily['date'] = pd.to_datetime(daily['date'])
        fig3 = px.line(daily, x='date', y='count', color='sentiment',
                       color_discrete_map=COLORS, height=320,
                       labels={'count':'Mentions','date':'Date'})
        fig3.update_traces(line_width=2)
        fig3.update_layout(margin=dict(t=10,b=10), legend_title='')
        st.plotly_chart(fig3, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Brand Sentiment Score")
            bs = (filtered.copy()
                  .assign(score=filtered['sentiment'].map(score_map))
                  .groupby('brand')['score'].mean()
                  .sort_values(ascending=False).reset_index())
            fig4 = px.bar(bs, x='brand', y='score',
                          color='score', color_continuous_scale=['#e74c3c','#95a5a6','#2ecc71'],
                          height=300, text='score',
                          labels={'score':'Score','brand':'Brand'})
            fig4.update_traces(texttemplate='%{text:.2f}', textposition='outside')
            fig4.update_layout(margin=dict(t=10,b=10), showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)

        with col4:
            st.subheader("Avg Likes Heatmap")
            heat = filtered.pivot_table(index='platform', columns='sentiment',
                                        values='likes', aggfunc='mean').fillna(0)
            fig5 = go.Figure(go.Heatmap(
                z=heat.values, x=heat.columns.tolist(), y=heat.index.tolist(),
                colorscale='RdYlGn', text=heat.values.round(0),
                texttemplate='%{text:.0f}'
            ))
            fig5.update_layout(height=300, margin=dict(t=10,b=10))
            st.plotly_chart(fig5, use_container_width=True)

        with st.expander("📋 View Raw Data"):
            st.dataframe(
                filtered[['text','brand','platform','sentiment','likes','retweets','timestamp']]
                .sort_values('timestamp', ascending=False).head(100),
                use_container_width=True
            )

# ── LIVE PREDICTOR ────────────────────────────────────────────────────────────
else:
    st.title("🔍 Live Sentiment Predictor")
    st.markdown("Paste any social media text to predict its sentiment in real-time.")

    tab1, tab2 = st.tabs(["Single Text", "Batch CSV Upload"])

    with tab1:
        user_text = st.text_area("Enter text:", height=120,
                                  placeholder="e.g. Nike's new shoe collection is absolutely stunning!")
        use_ml = st.toggle("Use ML Model", value=(model is not None), disabled=(model is None))

        if st.button("🔮 Predict", use_container_width=True):
            if user_text.strip():
                if use_ml and model is not None:
                    label  = predict_sentiment_ml([user_text])[0]
                    method = "ML Model"
                else:
                    label  = vader_label(user_text)
                    method = "VADER"

                vader_scores = VADER.polarity_scores(user_text)
                color = COLORS[label]
                emoji = '😊' if label=='positive' else '😠' if label=='negative' else '😐'

                st.markdown(f"""
                <div style="background:{color}22;border-left:4px solid {color};
                            border-radius:8px;padding:16px;margin-top:16px;">
                  <h3 style="color:{color};margin:0">{emoji} {label.upper()}
                  <small style="font-size:0.6em;color:#888">({method})</small></h3>
                </div>""", unsafe_allow_html=True)

                st.markdown("##### VADER Score Breakdown")
                c1, c2, c3, c4 = st.columns(4)
                for col, k, lbl in [(c1,'pos','Positive'),(c2,'neg','Negative'),
                                     (c3,'neu','Neutral'),(c4,'compound','Compound')]:
                    col.metric(lbl, f"{vader_scores[k]:.3f}")
            else:
                st.warning("Please enter some text.")

    with tab2:
        uploaded = st.file_uploader("Upload CSV (must have a 'text' column)", type='csv')
        if uploaded:
            batch_df = pd.read_csv(uploaded)
            if 'text' not in batch_df.columns:
                st.error("CSV must contain a 'text' column.")
            else:
                with st.spinner("Predicting..."):
                    if model is not None:
                        batch_df['predicted_sentiment'] = predict_sentiment_ml(batch_df['text'].tolist())
                    else:
                        batch_df['predicted_sentiment'] = batch_df['text'].apply(vader_label)

                st.success(f"✅ Predicted {len(batch_df)} records!")
                st.dataframe(batch_df[['text','predicted_sentiment']].head(50))

                csv_out = batch_df.to_csv(index=False).encode()
                st.download_button("⬇️ Download Results", csv_out,
                                   file_name='sentiment_predictions.csv', mime='text/csv')

                pie = batch_df['predicted_sentiment'].value_counts().reset_index()
                pie.columns = ['sentiment','count']
                fig = px.pie(pie, names='sentiment', values='count',
                             color='sentiment', color_discrete_map=COLORS,
                             title='Batch Prediction Distribution')
                st.plotly_chart(fig, use_container_width=True)
