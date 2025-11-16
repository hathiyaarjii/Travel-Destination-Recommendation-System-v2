# recommender.py
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import vstack
import joblib
import os

from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

# Load resources
def load_resources():
    tfidf = joblib.load('models/tfidf.pkl')
    mlb = None
    if os.path.exists('models/mlb.pkl'):
        mlb = joblib.load('models/mlb.pkl')
    sbert_emb = None
    if os.path.exists('models/sbert_embeddings.npy'):
        sbert_emb = joblib.load('models/sbert_embeddings.npy')
    return tfidf, mlb, sbert_emb

def content_similar_by_tfidf(tfidf_matrix, idx, topk=10):
    sim = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    top_idx = np.argsort(sim)[::-1]
    recommended = [(i, sim[i]) for i in top_idx if i != idx][:topk]
    return recommended

def content_similar_by_sbert(embeddings, idx, topk=10):
    sim = cosine_similarity(embeddings[idx:idx+1], embeddings).flatten()
    top_idx = np.argsort(sim)[::-1]
    recommended = [(i, sim[i]) for i in top_idx if i != idx][:topk]
    return recommended

# Collaborative: from ratings CSV (user_id, city, rating)
def train_collaborative(ratings_df, df_places, n_components=50):
    # Build user-item matrix
    # Map cities to item index using df_places['City']
    city_to_idx = {c: i for i,c in enumerate(df_places['City'].values)}
    users = ratings_df['user_id'].unique().tolist()
    user_to_idx = {u:i for i,u in enumerate(users)}
    R = np.zeros((len(users), len(df_places)))
    for _, row in ratings_df.iterrows():
        u = user_to_idx[row['user_id']]
        city = row['city']
        if city in city_to_idx:
            R[u, city_to_idx[city]] = row['rating']
    # SVD (matrix factorization)
    svd = TruncatedSVD(n_components=min(n_components, min(R.shape)-1), random_state=42)
    user_factors = svd.fit_transform(R)  # users x k
    item_factors = svd.components_.T     # items x k
    # Save
    joblib.dump({'svd': svd, 'user_factors': user_factors, 'item_factors': item_factors,
                 'user_to_idx': user_to_idx, 'city_to_idx': city_to_idx}, 'models/collab_svd.pkl')
    return item_factors, user_factors

def recommend_collaborative_for_user(user_id, model_data, df_places, topk=10):
    # model_data is loaded from models/collab_svd.pkl
    if user_id not in model_data['user_to_idx']:
        return []
    uidx = model_data['user_to_idx'][user_id]
    user_vec = model_data['user_factors'][uidx]  # k-dim
    scores = model_data['item_factors'].dot(user_vec)
    top_idx = np.argsort(scores)[::-1][:topk]
    return [(i, scores[i]) for i in top_idx]

# User profiling: build profile vector as weighted average of visited item vectors
def build_user_profile_from_visited(visited_cities, df_places, tfidf_matrix=None, sbert_emb=None, city_to_idx=None):
    idxs = []
    city_to_idx = city_to_idx if city_to_idx else {c: i for i,c in enumerate(df_places['City'].values)}
    for c in visited_cities:
        if c in city_to_idx:
            idxs.append(city_to_idx[c])
    if not idxs:
        return None
    # combine tfidf or sbert
    if sbert_emb is not None:
        profile = np.mean(sbert_emb[idxs], axis=0)
        return ('sbert', profile)
    elif tfidf_matrix is not None:
        vecs = tfidf_matrix[idxs].toarray()
        profile = np.mean(vecs, axis=0)
        return ('tfidf', profile)
    else:
        return None

def recommend_by_profile(profile_tuple, df_places, tfidf_matrix=None, sbert_emb=None, topk=10):
    if profile_tuple is None:
        return []
    method, profile = profile_tuple
    if method == 'sbert' and sbert_emb is not None:
        sim = cosine_similarity(profile.reshape(1,-1), sbert_emb).flatten()
        top_idx = np.argsort(sim)[::-1][:topk]
        return [(i, sim[i]) for i in top_idx]
    elif method == 'tfidf' and tfidf_matrix is not None:
        sim = cosine_similarity(profile.reshape(1,-1), tfidf_matrix.toarray()).flatten()
        top_idx = np.argsort(sim)[::-1][:topk]
        return [(i, sim[i]) for i in top_idx]
    else:
        return []

# Hybrid: weighted combination
def hybrid_recommend(content_scores, collab_scores, alpha=0.6):
    # content_scores: dict idx->score, collab_scores: dict idx->score
    all_idx = set(content_scores.keys()) | set(collab_scores.keys())
    combined = {}
    for i in all_idx:
        c = content_scores.get(i, 0.0)
        r = collab_scores.get(i, 0.0)
        combined[i] = alpha * c + (1-alpha) * r
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
    return ranked

if __name__ == "__main__":
    print("Recommender module loaded")
