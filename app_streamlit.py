# app_streamlit.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from data_processing import load_data, build_text_embeddings, build_metadata_matrix
from recommender import load_resources, content_similar_by_tfidf, content_similar_by_sbert, build_user_profile_from_visited, recommend_by_profile, train_collaborative, recommend_collaborative_for_user, hybrid_recommend
from db_models import init_db, Session, Rating, User

st.set_page_config(page_title="TDRS", layout='wide')

@st.cache_data
def load_place_df():
    return load_data('data/travel_destinations.csv')

@st.cache_resource
def prepare_models():
    tfidf, mlb, sbert_emb = load_resources()
    return tfidf, mlb, sbert_emb

df_places = load_place_df()
tfidf, mlb, sbert_emb = prepare_models()

st.title("Travel Destination Recommendation System (TDRS) — Demo")

menu = st.sidebar.selectbox("Menu", ["Explore Destinations","Get Recommendations","Admin: Train CF"])

if menu == "Explore Destinations":
    st.subheader("All Destinations")
    st.dataframe(df_places[['City','clean_desc']].head(200))

if menu == "Get Recommendations":
    st.subheader("Personalized Recommendations")
    visited = st.multiselect("Select destinations you have visited", df_places['City'].tolist(), max_selections=10)
    free_text = st.text_input("Or describe what you want (e.g., 'beach, nightlife, seafood')")

    use_sbert = sbert_emb is not None
    topk = st.slider("Number of recommendations", 5, 20, 10)

    # Build profile
    profile = build_user_profile_from_visited(visited, df_places, tfidf_matrix=joblib.load('models/tfidf.pkl').transform(df_places['clean_desc']), sbert_emb=joblib.load('models/sbert_embeddings.npy') if sbert_emb is not None else None, city_to_idx={c:i for i,c in enumerate(df_places['City'])})
    content_results = []
    if profile:
        content_results = recommend_by_profile(profile, df_places, tfidf_matrix=joblib.load('models/tfidf.pkl').transform(df_places['clean_desc']), sbert_emb=joblib.load('models/sbert_embeddings.npy') if sbert_emb is not None else None, topk=topk)
    # If free_text provided, also compute similarity of free_text to items
    if free_text:
        # clean and embed using TFIDF or SBERT
        from data_processing import clean_text
        q = clean_text(free_text)
        tfidf_obj = joblib.load('models/tfidf.pkl')
        q_vec = tfidf_obj.transform([q])
        tfidf_mat = tfidf_obj.transform(df_places['clean_desc'])
        sim = cosine_similarity(q_vec, tfidf_mat).flatten()
        q_scores = {i: sim[i] for i in range(len(sim))}
    else:
        q_scores = {}

    # collaborative results (if trained)
    collab_path = 'models/collab_svd.pkl'
    collab_scores = {}
    if os.path.exists(collab_path):
        collab_data = joblib.load(collab_path)
        # if user has account, use user id - for demo use a pseudo-user created from visited list
        # We won't try to map to trained users here; show collab for user if exists
    # Merge content & query scores
    content_dict = {i: score for i, score in content_results}
    # combine with q_scores
    for i,s in q_scores.items():
        content_dict[i] = content_dict.get(i,0.0) + s

    # As collab is optional, for demo we use content-only if collab not present
    combined_sorted = sorted(content_dict.items(), key=lambda x: x[1], reverse=True)
    st.write("Top recommendations:")
    for idx,score in combined_sorted[:topk]:
        st.markdown(f"**{df_places.loc[idx,'City']}** — score: {score:.4f}")
        st.write(df_places.loc[idx,'clean_desc'][:400])

if menu == "Admin: Train CF":
    st.subheader("Train Collaborative Model from ratings.csv (optional)")
    uploaded = st.file_uploader("Upload ratings.csv (columns: user_id,city,rating)", type=['csv'])
    if uploaded is not None:
        ratings_df = pd.read_csv(uploaded)
        df = df_places
        from recommender import train_collaborative
        item_factors, user_factors = train_collaborative(ratings_df, df_places)
        st.success("Collaborative model trained and saved.")
