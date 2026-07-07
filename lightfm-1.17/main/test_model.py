import pickle
import numpy as np
import pandas as pd

print("Waking up the AI model...")

# 1. Load the trained model and dataset mappings
with open('models/hybrid_model.pkl', 'rb') as f:
    model = pickle.load(f)
    
with open('models/dataset_mapping.pkl', 'rb') as f:
    dataset = pickle.load(f)

# 2. Load your CSV just so we can see the actual Movie Titles (instead of just ID numbers)
df_movies = pd.read_csv("data/tmdb_movies_production.csv")
title_map = dict(zip(df_movies['movie_id'], df_movies['title']))

# 3. Get the internal AI mappings
user_id_map, _, item_id_map, _ = dataset.mapping()
inverse_item_map = {internal_id: tmdb_id for tmdb_id, internal_id in item_id_map.items()}

def get_recommendations(user_id, top_n=5):
    # Check if the user exists in our simulated data
    if user_id not in user_id_map:
        return f"User {user_id} not found."
        
    internal_user_id = user_id_map[user_id]
    
    # Get the total number of items the AI knows about
    n_users, n_items = dataset.interactions_shape()
    all_item_ids = np.arange(n_items)
    
    # THE PREDICTION: Have the model score every single movie for this user
    scores = model.predict(user_ids=internal_user_id, item_ids=all_item_ids)
    
    # Sort the scores from highest to lowest
    top_internal_ids = all_item_ids[np.argsort(-scores)]
    
    print(f"\n🎯 Top {top_n} Movie Recommendations for User {user_id}:")
    print("-" * 40)
    
    for i, internal_id in enumerate(top_internal_ids[:top_n]):
        tmdb_id = inverse_item_map[internal_id]
        movie_title = title_map.get(tmdb_id, "Unknown Title")
        print(f"{i+1}. {movie_title} (TMDB ID: {tmdb_id})")

if __name__ == "__main__":
    # Let's ask the AI to generate recommendations for User 42
    get_recommendations(user_id=10, top_n=5)