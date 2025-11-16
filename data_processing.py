# data_processing.py
import pandas as pd
import numpy as np
import re
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.pipeline import FeatureUnion

# optional: semantic embeddings
try:
    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer('all-MiniLM-L6-v2')
except Exception:
    sbert = None

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
STOPWORDS = set(stopwords.words('english'))
WL = WordNetLemmatizer()

def clean_text(t):
    if pd.isna(t): return ""
    t = str(t)
    t = t.lower()
    t = re.sub(r"http\S+", " ", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    tokens = [WL.lemmatize(w) for w in t.split() if w not in STOPWORDS and len(w) > 1]
    return " ".join(tokens)

def load_data(path='data/travel_destinations.csv'):
    df = pd.read_csv(path)
    # Ensure expected cols
    if 'City' not in df.columns:
        raise ValueError("Dataset must contain 'City' column")
    # pick descriptive column - check common names
    desc_col = None
    for c in ['Description','Short_Description','Overview','Processed Text','Details','Text']:
        if c in df.columns:
            desc_col = c; break
    if desc_col is None:
        # fallback: combine other text columns
        text_cols = [c for c in df.columns if df[c].dtype == 'object' and c.lower() not in ['city','state','tags']]
        if not text_cols:
            df['Description'] = df['City']
            desc_col = 'Description'
        else:
            df['Description'] = df[text_cols].fillna('').agg(' '.join, axis=1)
            desc_col = 'Description'
    df['clean_desc'] = df[desc_col].fillna('').astype(str).apply(clean_text)
    df = df.reset_index(drop=True)
    return df

def build_text_embeddings(df, tfidf_max_features=2000, use_sbert=True):
    # TF-IDF (fast) + optional SBERT (dense semantic)
    tfidf = TfidfVectorizer(max_features=tfidf_max_features, ngram_range=(1,2))
    tfidf_matrix = tfidf.fit_transform(df['clean_desc'].values)
    emb = None
    if use_sbert and sbert is not None:
        sentences = df['clean_desc'].tolist()
        emb = sbert.encode(sentences, show_progress_bar=False)
    # Save vectorizers
    os.makedirs('models', exist_ok=True)
    joblib.dump(tfidf, 'models/tfidf.pkl')
    if emb is not None:
        joblib.dump(emb, 'models/sbert_embeddings.npy')  # not a model, array saved
    return tfidf_matrix, emb

def build_metadata_matrix(df, metadata_columns=[]):
    # metadata_columns is a list of column names that contain categorical or semi-colon separated items
    if not metadata_columns:
        return None
    mlb = MultiLabelBinarizer()
    lists = []
    for col in metadata_columns:
        if col in df.columns:
            # normalize: split by comma/semicolon if string
            def to_list(x):
                if pd.isna(x): return []
                if isinstance(x, str):
                    return [item.strip().lower() for item in re.split(r'[;,/|]', x) if item.strip()]
                return []
            lists.append(df[col].apply(to_list))
    # combine lists from multiple columns
    combined = []
    for i in range(len(df)):
        items = []
        for col_lists in lists:
            items.extend(col_lists.iloc[i])
        combined.append(list(set(items)))
    mat = mlb.fit_transform(combined)
    joblib.dump(mlb, 'models/mlb.pkl')
    return mat

if __name__ == "__main__":
    df = load_data()
    tfidf_matrix, sbert_emb = build_text_embeddings(df)
    print("Saved models in ./models. TF-IDF shape:", tfidf_matrix.shape)
