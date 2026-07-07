import pandas as pd
import numpy as np
import pickle
import os
import time
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sentence_transformers import SentenceTransformer

print("--- PHASE 1: INITIALIZING NLP MODELS ---")
# 1. Load VADER for emotional sentiment
vader_analyzer = SentimentIntensityAnalyzer()

# 2. Load a fast, lightweight BERT model for semantic meaning
# 'all-MiniLM-L6-v2' is the industry standard for fast, high-quality sentence embeddings
print("Loading BERT Model (This may take a few seconds to download the first time)...")
bert_model = SentenceTransformer('all-MiniLM-L6-v2')

print("\n--- PHASE 2: PROCESSING MOVIE TEXT ---")
# 3. Load the data you fetched earlier
df_movies = pd.read_csv("data/tmdb_movies_production.csv").fillna("")

# Ensure we have overviews to process
if 'overview' not in df_movies.columns:
    raise ValueError("CRITICAL: 'overview' column not found in CSV. Did you update the fetch script earlier?")

sentiments = []
overviews = df_movies['overview'].tolist()

print(f"Analyzing emotion for {len(overviews)} movies using VADER...")
for text in overviews:
    # If the movie has no plot, give it a neutral score
    if not text.strip():
        sentiments.append(0.0) 
    else:
        # VADER compound score ranges from -1 (Extremely Negative) to +1 (Extremely Positive)
        score = vader_analyzer.polarity_scores(text)
        sentiments.append(score['compound'])

df_movies['vader_sentiment'] = sentiments

print(f"Generating semantic embeddings for {len(overviews)} movies using BERT...")
print("⏱️ Grab a coffee! This involves heavy matrix math and will take 1-2 minutes...")
start_time = time.time()

# 4. Generate the embeddings
# This turns every movie plot into a 384-dimensional mathematical array
embeddings = bert_model.encode(overviews, show_progress_bar=True)

elapsed_time = time.time() - start_time
print(f"-> BERT processing complete in {elapsed_time:.1f} seconds.")

print("\n--- PHASE 3: SAVING THE NLP BRAIN ---")
# 5. Save the processed data for the Flask Web App
os.makedirs("models", exist_ok=True)

# Save the updated dataframe with the VADER scores
df_movies.to_csv("data/tmdb_movies_production.csv", index=False)

# Save the BERT embeddings as a numpy dictionary mapping Movie ID -> Embedding
embedding_dict = {row['movie_id']: embeddings[idx] for idx, row in df_movies.iterrows()}

with open('models/nlp_embeddings.pkl', 'rb' if os.path.exists('models/nlp_embeddings.pkl') else 'wb') as f:
    pass # Just making sure directory exists
    
with open('models/nlp_embeddings.pkl', 'wb') as f:
    pickle.dump(embedding_dict, f)

print("✅ SUCCESS: NLP Pipeline complete! Models safely saved to the 'models/' folder.")