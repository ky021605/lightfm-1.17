import os
import time
import pickle
import requests
import pandas as pd
import numpy as np
from dotenv import load_dotenv
from lightfm.data import Dataset
from lightfm import LightFM
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# ==========================================
# PHASE 1: LIVE API EXTRACTION (IN-MEMORY)
# ==========================================
print("--- PHASE 1: FETCHING LIVE API DATA ---")
load_dotenv()
ACCESS_TOKEN = os.getenv("TMDB_ACCESS_TOKEN")

if not ACCESS_TOKEN:
    raise ValueError("CRITICAL ERROR: Could not find TMDB_ACCESS_TOKEN in .env file.")

BASE_URL = "https://api.themoviedb.org/3"
HEADERS = {"Authorization": f"Bearer {ACCESS_TOKEN}", "accept": "application/json"}
SESSION = requests.Session()
SESSION.headers.update(HEADERS)

def fetch_pipeline_data(pages=500):
    genre_res = SESSION.get(f"{BASE_URL}/genre/movie/list?language=en")
    genre_map = {g["id"]: g["name"] for g in genre_res.json().get("genres", [])} if genre_res.status_code == 200 else {}
    
    buffer = []
    print(f"-> Fetching 10000 movies from TMDB into memory...")
    
    for page in range(1, pages + 1):
        url = f"{BASE_URL}/trending/movie/week?language=en-US&page={page}&include_adult=false"
        res = SESSION.get(url)
        
        if res.status_code == 200:
            for movie in res.json().get("results", []):
                m_id = movie["id"]
                cred_res = SESSION.get(f"{BASE_URL}/movie/{m_id}/credits?language=en-US")
                director = "Unknown"
                actors = []
                if cred_res.status_code == 200:
                    c_data = cred_res.json()
                    director = next((c["name"] for c in c_data.get("crew", []) if c["job"] == "Director"), "Unknown")
                    actors = [a["name"] for a in c_data.get("cast", [])[:5]]
                
                readable_genres = [genre_map.get(g, "Unknown") for g in movie.get("genre_ids", [])]
                
                buffer.append({
                    "movie_id": m_id,
                    "title": movie.get("title"),
                    "overview": movie.get("overview", ""),           # Needed for VADER
                    "vote_average": movie.get("vote_average", 0.0),  # Needed for Ratings
                    "poster_path": movie.get("poster_path", ""),     # Needed for your final UI
                    "genres": "|".join(readable_genres),
                    "director": director,
                    "actors": "|".join(actors)
                })
                time.sleep(0.1) 
        time.sleep(0.2)
        
    return pd.DataFrame(buffer)

# Execute Phase 1
df_live = fetch_pipeline_data(pages=50) 
print(f"-> Successfully loaded {len(df_live)} movies directly into RAM.")

# ==========================================
# --- NEW: CALCULATE NLP VIBES IMMEDIATELY ---
# ==========================================
print("-> Processing VADER Sentiment for new movies...")


nltk.download('vader_lexicon', quiet=True)
sia = SentimentIntensityAnalyzer()

# Apply the math to the live data before saving
df_live['vader_sentiment'] = df_live['overview'].fillna("").apply(
    lambda text: sia.polarity_scores(str(text))['compound'] if str(text).strip() != "" else 0.0
)
print("-> VADER Sentiment applied successfully.")
# ==========================================

# ADD THESE TWO LINES TO KEEP YOUR CSV IN SYNC
os.makedirs("data", exist_ok=True)
df_live.to_csv("data/tmdb_movies_production.csv", index=False)

# ==========================================
# PHASE 2: LIGHTFM FEATURE ENGINEERING
# ==========================================
print("\n--- PHASE 2: PROCESSING HYBRID FEATURES ---")
print("-> Cleaning empty data values...")
df_live.fillna("", inplace=True)

def extract_features(row):
    features = []
    if row.get('genres'):
        features.extend([f"genre:{g.strip()}" for g in str(row['genres']).split('|') if g.strip()])
    if row.get('director') and str(row['director']) != "Unknown":
        features.append(f"director:{str(row['director']).strip()}")
    if row.get('actors'):
        features.extend([f"actor:{a.strip()}" for a in str(row['actors']).split('|') if a.strip()])
    return features

print("-> Tagging genres, actors, and directors for the AI...")
df_live['item_features_list'] = df_live.apply(extract_features, axis=1)
all_unique_features = set(feature for feature_list in df_live['item_features_list'] for feature in feature_list)

print("-> Building LightFM Dataset Vocabularies...")
dataset = Dataset()
simulated_user_ids = np.arange(1, 1001)
movie_ids = df_live['movie_id'].unique()

dataset.fit(users=simulated_user_ids, items=movie_ids, item_features=all_unique_features)

print("-> Constructing Sparse Matrices (This takes a moment)...")
item_features_iterable = zip(df_live['movie_id'], df_live['item_features_list'])
item_features_matrix = dataset.build_item_features(item_features_iterable)

# ==========================================
# PHASE 3: MODEL TRAINING & EXPORT
# ==========================================
print("\n--- PHASE 3: TRAINING LIGHTFM ---")
print("-> Simulating 10,000 user interactions...")
synthetic_interactions = []
for user in simulated_user_ids:
    num_watched = np.random.randint(5, 16)
    watched_movies = np.random.choice(movie_ids, size=num_watched, replace=False)
    for movie in watched_movies:
        synthetic_interactions.append((user, movie, 1.0))

# --- NEW: INJECT REAL HUMAN CLICKS ---
print("-> Checking for real human interactions from the web app...")
try:
    real_df = pd.read_csv("data/real_likes.csv", names=["user_id", "movie_id", "weight"])
    real_count = 0
    for _, row in real_df.iterrows():
        # Ensure the movie actually exists in our current dataset
        if row["movie_id"] in movie_ids: 
            synthetic_interactions.append((int(row["user_id"]), int(row["movie_id"]), 1.0))
            real_count += 1
    print(f"🌟 SUCCESS: Injected {real_count} real human clicks into the AI Matrix!")
except FileNotFoundError:
    print("-> No real human interactions found yet. Relying strictly on synthetic baseline.")
# -------------------------------------

(interactions_matrix, weights_matrix) = dataset.build_interactions(synthetic_interactions)

print("-> Starting Model Fitting (20 Epochs)...")
model = LightFM(loss='logistic', no_components=30, learning_rate=0.05, random_state=42)

# CHANGE num_threads FROM 2 TO 1 TO MATCH YOUR COMPILATION
model.fit(
    interactions=interactions_matrix, 
    item_features=item_features_matrix, 
    epochs=20, 
    num_threads=1, 
    verbose=True
)

print("\n--- PHASE 4: SAVING MODEL FILES ---")
print("-> Exporting matrix blueprints to /models directory...")
os.makedirs("models", exist_ok=True)
with open('models/hybrid_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('models/dataset_mapping.pkl', 'wb') as f:
    pickle.dump(dataset, f)
    
print("\n==========================================")
print("SUCCESS! Model is trained and ready for the web app.")
print("==========================================")