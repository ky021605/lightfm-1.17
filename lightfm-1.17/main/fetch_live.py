import time
import requests

def fetch_movies_from_tmdb(pages=50):
    """
    Fetches popular movies, credits, and reviews from TMDB. 
    Implements rate-limiting to prevent HTTP 429 blocks.
    """
    # Initialize a session for performance (connection pooling)
    session = requests.Session()
    session.headers.update({"accept": "application/json"})
    
    all_movie_data = []
    
    # It is highly recommended to load this from an .env file
    TMDB_API_KEY = "c706e88f612c3817ffdf319077867247" 
    
    print(f"Initiating extraction: {pages * 20} target movies.")
    
    for page in range(1, pages + 1):
        url = f"https://api.themoviedb.org/3/movie/popular?api_key={TMDB_API_KEY}&language=en-US&page={page}"
        
        try:
            response = session.get(url)
            if response.status_code != 200:
                print(f"Warning: Page {page} failed with status {response.status_code}. Skipping.")
                continue
                
            page_data = response.json().get('results', [])
            
            for item in page_data:
                movie_id = item['id']
                
                # Request 1: Details & Credits via append_to_response
                details_url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&append_to_response=credits"
                details_resp = session.get(details_url)
                
                # Request 2: Reviews
                reviews_url = f"https://api.themoviedb.org/3/movie/{movie_id}/reviews?api_key={TMDB_API_KEY}&language=en-US&page=1"
                reviews_resp = session.get(reviews_url)
                
                # Validate both sub-requests before processing
                if details_resp.status_code == 200 and reviews_resp.status_code == 200:
                    movie_details = details_resp.json()
                    reviews_data = reviews_resp.json()
                    
                    movie_reviews = reviews_data.get('results', [])[:5]
                    
                    movie_node = {
                        "id": movie_details.get("id"),
                        "title": movie_details.get("title"),
                        "overview": movie_details.get("overview", ""),
                        "vote_average": movie_details.get("vote_average", 0.0),
                        "poster_path": movie_details.get("poster_path") or "" 
                    }
                    
                    genres = movie_details.get("genres", [])
                    cast = movie_details.get("credits", {}).get("cast", [])[:10] 
                    crew = movie_details.get("credits", {}).get("crew", [])
                    directors = [member for member in crew if member.get("job") == "Director"]
                    
                    all_movie_data.append({
                        "movie": movie_node,
                        "genres": genres,
                        "cast": cast,
                        "directors": directors,
                        "reviews": movie_reviews 
                    })
                    print(f"Extracted metadata & reviews: {movie_node['title']}")
                
                # Mandatory pacing to comply with API limits
                time.sleep(0.1) 
                
        except Exception as e:
            print(f"Network exception encountered on page {page}: {str(e)}")
            
        # Additional pacing between page iterations
        time.sleep(0.2)
            
    return all_movie_data

if __name__ == "__main__":
    # Test execution with a small sample
    dataset = fetch_movies_from_tmdb(pages=50)
    print(f"\nExtraction complete. Total distinct movies retrieved: {len(dataset)}")