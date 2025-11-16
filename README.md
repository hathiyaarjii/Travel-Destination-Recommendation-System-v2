1. Create virtualenv and install:
   pip install -r requirements.txt

2. Place your dataset:
   data/travel_destinations.csv

3. Precompute models:
   python data_processing.py

   This will create ./models/tfidf.pkl and (optionally) models/sbert_embeddings.npy

4. Run Streamlit UI:
   streamlit run app_streamlit.py

Optional:
- If you have ratings.csv (user_id, city, rating), upload via Admin panel to train collaborative SVD.
- To init DB: python -c "from db_models import init_db; init_db()"
