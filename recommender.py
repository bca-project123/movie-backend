import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os
import json

# Global variables to store data
movies_df = None
tfidf_matrix = None
cosine_sim = None
indices = None

def load_data():
    global movies_df, tfidf_matrix, cosine_sim, indices
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "movies_dataset.csv")
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return

    movies_df = pd.read_csv(csv_path)
    
    # Preprocessing
    # Combine genres and overview for content-based filtering
    # Fill NA with empty string
    movies_df['overview'] = movies_df['overview'].fillna('')
    movies_df['genres'] = movies_df['genres'].fillna('')
    movies_df['type'] = movies_df['type'].fillna('movie')
    movies_df['poster_url'] = movies_df['poster_url'].fillna('')
    movies_df['release_date'] = movies_df['release_date'].fillna('N/A')
    movies_df['director'] = movies_df['director'].fillna('Unknown')
    movies_df['cast_str'] = movies_df['cast'].fillna('[]')
    
    def parse_cast(c):
        if not c or c == '[]' or not isinstance(c, str): return []
        try:
            import ast
            return ast.literal_eval(c)
        except: return []

    movies_df['cast'] = movies_df['cast_str'].apply(parse_cast)
    
    # Create a soup of features
    movies_df['genres_list'] = movies_df['genres'].apply(lambda x: str(x).split('|') if x else [])
    movies_df['genres_str'] = movies_df['genres'].apply(lambda x: str(x).replace('|', ' '))
    movies_df['combined_features'] = movies_df['overview'] + " " + movies_df['genres_str']
    
    # --- Calculate RareScore ---
    def calculate_rare_score(row):
        rating = float(row['rating']) if pd.notnull(row['rating']) else 0.0
        popularity = float(row['popularity_score']) if pd.notnull(row['popularity_score']) else 0.0
        
        # Cap popularity at 100 for normalization
        pop_capped = min(popularity, 100.0)
        
        # Rarity Factor: Invert scale (0 pop -> 10 score, 100 pop -> 0 score)
        rarity_factor = (100.0 - pop_capped) / 10.0
        
        # Weighted Average: 60% Rating, 40% Rarity
        # This rewards high rated movies that are obscure.
        rare_score = (0.6 * rating) + (0.4 * rarity_factor)
        
        return round(rare_score, 1)

    movies_df['rare_score'] = movies_df.apply(calculate_rare_score, axis=1)
    # ---------------------------

    # TF-IDF Vectorizer
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies_df['combined_features'])
    
    # Compute Cosine Similarity Matrix
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    # Map movie titles to indices
    # We'll use movie_id for lookup in the app, but internal index for similarity
    indices = pd.Series(movies_df.index, index=movies_df['movie_id']).drop_duplicates()
    
    print("Dataset loaded and Similarity Matrix computed.")

# Initial load
load_data()

def get_recommendations_by_movie(movie_id, top_n=10):
    """
    Get recommendations based on a single movie ID.
    Used internally or if we implement 'Similar to this' feature.
    """
    if indices is None or movie_id not in indices:
        return []

    idx = indices[movie_id]
    
    # Get pairwise similarity scores
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort by similarity
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get top N (excluding itself)
    sim_scores = sim_scores[1:top_n+1]
    
    movie_indices = [i[0] for i in sim_scores]
    
    # Return list of movie dictionaries
    return movies_df.iloc[movie_indices].to_dict('records')

def recommend_for_user(user_preferences, top_n=10):
    """
    Hybrid/Content recommendation based on user preferred genres/languages.
    user_preferences: dict { 'genres': ['Action', 'Drama'], 'language': 'en' }
    """
    if movies_df is None:
        return []
        
    preferred_genres = user_preferences.get('genres', [])
    preferred_languages = user_preferences.get('language', [])
    
    # Ensure preferred_languages is a list
    if isinstance(preferred_languages, str):
        preferred_languages = [preferred_languages]
    
    # 1. Filter by Language if specified and not empty
    filtered_df = movies_df.copy()
    if preferred_languages and "All" not in preferred_languages:
        # Filter where 'language' is in the preferred list
        filtered_df = filtered_df[filtered_df['language'].isin(preferred_languages)]
        
    # If filtering removed everything, revert to full dataset (fallback)
    if filtered_df.empty:
        filtered_df = movies_df.copy()
    
    # 2. Score movies based on Genre overlap
    # We can't easily use the pre-computed cosine_sim matrix here because we are filtering 
    # and we don't have a "source movie". 
    # Instead, we construct a "User Profile" vector or simple scoring.
    
    # Simple Scoring Approach for Academic Project stability:
    # Score = (Number of matching genres) + (Rating * weight) - (Popularity * weight)
    # Since we want Underrated, we penalties high popularity or reward low popularity.
    
    def calculate_score(row):
        score = 0
        movie_genres = row['genres'].split('|')
        
        # Genre Match
        matches = 0
        for g in preferred_genres:
            if g in movie_genres:
                matches += 1
        score += matches * 2  # Weight for genre match
        
        # Rating Weight
        score += row['rating'] * 0.5
        
        # Underrated Boost: Lower popularity = Higher score
        # Assuming popularity is 0-100 roughly. 
        # We add (100 - popularity) * 0.05
        # If popularity is low (e.g. 5), we add 95 * 0.05 = 4.75
        # If popularity is high (e.g. 80), we add 20 * 0.05 = 1
        score += (100 - row['popularity_score']) * 0.05
        
        return score

    filtered_df['final_score'] = filtered_df.apply(calculate_score, axis=1)
    
    # Sort by Final Score
    recommendations = filtered_df.sort_values(by='final_score', ascending=False).head(top_n)
    
    return recommendations.to_dict('records')

def get_movie_details(movie_id):
    if movies_df is None:
        return None
    
    movie = movies_df[movies_df['movie_id'] == int(movie_id)]
    if not movie.empty:
        data = movie.iloc[0].to_dict()
        # Add User Ratings
        avg, count = get_movie_rating_stats(movie_id)
        data['user_rating_avg'] = avg
        data['user_rating_count'] = count
        return data
    return None

# --- Helper to add explanation ---
def add_explanation(record, reason_type, extra=None):
    if reason_type == 'underrated':
        score = record.get('rare_score', 0)
        record['explanation'] = f"Hidden Gem (RareScore: {score})"
    elif reason_type == 'recommended':
         record['explanation'] = "Recommended for you"
    elif reason_type == 'regional':
        lang = record.get('language', 'Unknown').upper()
        record['explanation'] = f"Top rated {lang} movie"
    elif reason_type == 'genre':
        genre = extra if extra else "this genre"
        record['explanation'] = f"Top Pick in {genre}"
    elif reason_type == 'search':
        # specific logic for search? maybe just "Match"
        # Or leave empty if no specific reason other than match
        pass
    return record

def get_home_feed(user_preferences, top_n=10):
    """
    Generates 4 distinct lists for the Netflix-style home screen.
    Returns: {
        "recommended": [],
        "underrated": [],
        "regional": [],
        "genre_favorites": []
    }
    """
    if movies_df is None:
        return {}

    feed = {
        "recommended": [],
        "underrated": [],
        "underrated_series": [],
        "regional": [],
        "genre_favorites": []
    }

    # Helper to filter movies only for standard sections
    movies_only = movies_df[movies_df['type'] == 'movie']

    # 1. Recommended (Existing Hybrid Logic)
    # limit recommendations to movies for now?
    # recommend_for_user currently scans whole DF. Let's pass a filtered DF?
    # Or just filter results. 
    # For now, let's allow recommend_for_user to return mostly movies if we filter inputs there, 
    # but since recommend_for_user uses global movies_df, let's filter the output.
    rec_list = recommend_for_user(user_preferences, top_n=20)
    rec_list = [m for m in rec_list if m.get('type', 'movie') == 'movie'][:8]
    
    # Customize explanation for these
    for r in rec_list:
        r['explanation'] = "Based on your preferences"
    feed['recommended'] = rec_list

    # 2. Underrated Gems (Movies)
    # Criteria: Rating > 7.0 AND Popularity < 20 (Adjust thresholds based on dataset)
    underrated_df = movies_only[
        (movies_only['rating'] >= 7.0) & 
        (movies_only['popularity_score'] < 20)
    ].sort_values(by='rating', ascending=False).head(15)
    
    underrated_records = underrated_df.to_dict('records')
    for r in underrated_records:
        add_explanation(r, 'underrated')
    feed['underrated'] = underrated_records

    # 3. Underrated Series
    # Criteria: TV, Rating > 7.0, Popularity < 30
    tv_df = movies_df[movies_df['type'] == 'tv']
    series_df = tv_df[
        (tv_df['rating'] >= 7.0) &
        (tv_df['popularity_score'] < 30)
    ].sort_values(by='rating', ascending=False).head(15)
    
    series_records = series_df.to_dict('records')
    for r in series_records:
        r['explanation'] = "Binge-worthy Series"
    feed['underrated_series'] = series_records

    # 4. Rare Regional (Movies)
    # Movies that are NOT 'en' (English)
    regional_df = movies_only[movies_only['language'] != 'en'].sort_values(by='rating', ascending=False).head(15)
    regional_records = regional_df.to_dict('records')
    for r in regional_records:
        add_explanation(r, 'regional')
    feed['regional'] = regional_records

    # 5. Genre Favorites (Movies)
    genres = user_preferences.get('genres', [])
    target_genre = genres[0] if genres else 'Drama'
    
    genre_df = movies_only[movies_only['genres'].str.contains(target_genre, case=False, na=False)]
    genre_records = genre_df.sort_values(by='rating', ascending=False).head(15).to_dict('records')
    for r in genre_records:
        add_explanation(r, 'genre', target_genre)
    feed['genre_favorites'] = genre_records

    # 6. Specific Genre Sections (Movies)
    target_genres = ['Action', 'Comedy', 'Thriller', 'Romance']
    for genre in target_genres:
        g_df = movies_only[movies_only['genres'].str.contains(genre, case=False, na=False)]
        records = g_df.sort_values(by='rating', ascending=False).head(15).to_dict('records')
        for r in records:
            add_explanation(r, 'genre', genre)
        feed[genre.lower()] = records
    
    return feed

def search_movies(query, genre=None, language=None, top_n=20):
    """
    Search movies by title (case-insensitive partial match).
    Optional: Filter by genre and language.
    """
    if movies_df is None:
        return []
        
    # Start with full dataset or filter first?
    filtered = movies_df.copy()
    
    # Filter by Language
    if language and language != "All":
        filtered = filtered[filtered['language'].str.lower() == language.lower()]

    # Filter by Genre or Type
    if genre and genre != "All":
        if genre == "TV Series":
            filtered = filtered[filtered['type'] == 'tv']
        else:
            filtered = filtered[filtered['genres'].str.contains(genre, case=False, na=False)]
            # Option: If searching by specific genre, do we want both movies and TV?
            # Let's keep both for now, or default to movies? 
            # Given the UI separates "Underrated Series", maybe search should be mixed?
            # Let's keep mixed for specific genres.


    if not query:
        # If no query but filters exist, return top popular in that filter
        results = filtered.sort_values(by='popularity_score', ascending=False).head(top_n)
    else:
        # Search by title
        results = filtered[filtered['title'].str.contains(query, case=False, na=False)]
        # Sort by popularity or rating to give better hits first
        results = results.sort_values(by='popularity_score', ascending=False).head(top_n)
    
    records = results.to_dict('records')
    for r in records:
        # For search, we might not have a specific "reason" other than it matched.
        # But we can still label high rare score ones.
        if r.get('rare_score', 0) > 6.0: # Arbitrary threshold for "gem" in search
             add_explanation(r, 'underrated')
    
    return records

def add_movie(movie_data):
    """
    Appends a new movie to the dataset and reloads.
    movie_data: dict with keys matching CSV columns
    """
    global movies_df
    
    if movies_df is None:
        return False, "Dataset not loaded"

    # 1. Generate new ID
    new_id = int(movies_df['movie_id'].max() + 1)
    
    # 2. Prepare row (Matching CSV header)
    # movie_id,title,overview,genres,language,rating,popularity_score,type,poster_url,release_date
    new_row = {
        'movie_id': new_id,
        'title': movie_data.get('title'),
        'overview': movie_data.get('overview', ''),
        'genres': movie_data.get('genres', ''),
        'language': movie_data.get('language', 'en'),
        'rating': float(movie_data.get('rating', 0.0)),
        'popularity_score': float(movie_data.get('popularity', 0.0)),
        'type': movie_data.get('type', 'movie'),
        'poster_url': movie_data.get('poster_url', ''),
        'release_date': movie_data.get('release_date', 'N/A'),
        'director': movie_data.get('director', 'Unknown'),
        'cast': str(movie_data.get('cast', []))
    }
    
    # 3. Append to CSV
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "movies_dataset.csv")
    
    try:
        # Create DataFrame with exact column order
        cols = ['movie_id', 'title', 'overview', 'genres', 'language', 'rating', 'popularity_score', 'type', 'poster_url', 'release_date', 'director', 'cast']
        df = pd.DataFrame([new_row], columns=cols)
        
        # Append without header
        df.to_csv(csv_path, mode='a', header=False, index=False)
        
        # 4. Reload Data
        load_data()
        return True, "Movie added successfully"
    except Exception as e:
        return False, str(e)

def edit_movie(movie_id, updated_data):
    """
    Updates an existing movie by ID.
    updated_data: dict with keys to update
    """
    global movies_df
    
    if movies_df is None:
        return False, "Dataset not loaded"
        
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "movies_dataset.csv")
    
    try:
        # Re-read CSV to ensure structure
        df = pd.read_csv(csv_path)
        
        # Ensure ID exists
        if movie_id not in df['movie_id'].values:
            return False, "Movie ID not found"
            
        # Get index
        idx = df[df['movie_id'] == int(movie_id)].index[0]
        
        # Update fields present in updated_data
        # Map frontend 'popularity' to 'popularity_score'
        if 'popularity' in updated_data:
            updated_data['popularity_score'] = updated_data.pop('popularity')
            
        # Allowed columns to update
        cols = ['title', 'overview', 'genres', 'language', 'rating', 'popularity_score', 'type', 'poster_url', 'release_date', 'director', 'cast']
        for col in cols:
            if col in updated_data:
                val = updated_data[col]
                if col == 'rating' or col == 'popularity_score':
                    df.at[idx, col] = float(val)
                elif col == 'cast' and isinstance(val, list):
                    df.at[idx, col] = str(val)
                else:
                    df.at[idx, col] = val
                    
        # Save back to CSV
        df.to_csv(csv_path, index=False)
        
        # Reload
        load_data()
        return True, "Movie updated successfully"
    except Exception as e:
        return False, str(e)

def delete_movie(movie_id):
    """
    Deletes a movie by ID.
    """
    global movies_df
    
    if movies_df is None:
        return False, "Dataset not loaded"
        
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "movies_dataset.csv")
    
    try:
        # Check if exists
        if movie_id not in movies_df['movie_id'].values:
            return False, "Movie ID not found"
            
        # Remove from DF (in memory first to verify)
        # Re-read CSV, drop and save is safer to preserve structure
        df = pd.read_csv(csv_path)
        df = df[df['movie_id'] != movie_id]
        
        df.to_csv(csv_path, index=False)
        
        # Reload
        load_data()
        return True, "Movie deleted successfully"
    except Exception as e:
        return False, str(e)

def get_reviews(movie_id):
    """
    Returns list of reviews for a movie.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "reviews.csv")
    
    if not os.path.exists(csv_path):
        return []
        
    try:
        df = pd.read_csv(csv_path)
        # Ensure correct types
        df['movie_id'] = df['movie_id'].astype(int)
        
        movie_reviews = df[df['movie_id'] == int(movie_id)]
        
        # Sort by timestamp desc
        if not movie_reviews.empty and 'timestamp' in movie_reviews.columns:
             movie_reviews = movie_reviews.sort_values(by='timestamp', ascending=False)
             
        return movie_reviews.to_dict('records')
    except Exception as e:
        print(f"Error reading reviews: {e}")
        return []

def add_review(movie_id, user_email, review_text):
    """
    Adds a review to reviews.csv
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "reviews.csv")
    
    import time
    
    new_review = {
        'review_id': int(time.time() * 1000), # Simple unique ID
        'movie_id': int(movie_id),
        'user_email': user_email,
        'review_text': review_text,
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    try:
        # Check if file exists to determine header
        header = not os.path.exists(csv_path)
        
        df = pd.DataFrame([new_review])
        df.to_csv(csv_path, mode='a', header=header, index=False)
        return True, "Review added"
    except Exception as e:
        return False, str(e)

def delete_review(review_id):
    """
    Deletes a review by review_id.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "reviews.csv")
    
    if not os.path.exists(csv_path):
        return False, "Reviews file not found"
        
    try:
        df = pd.read_csv(csv_path)
        
        # Check if exists
        if int(review_id) not in df['review_id'].values:
            return False, "Review ID not found"
            
        # Remove
        df = df[df['review_id'] != int(review_id)]
        
        df.to_csv(csv_path, index=False)
        return True, "Review deleted successfully"
    except Exception as e:
        return False, str(e)

def get_user_ratings(movie_id):
    """
    Returns list of user ratings for a movie.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "ratings.csv")
    
    if not os.path.exists(csv_path):
        return []
        
    try:
        df = pd.read_csv(csv_path)
        # Ensure correct types
        df['movie_id'] = df['movie_id'].astype(int)
        
        movie_ratings = df[df['movie_id'] == int(movie_id)]
        
        # Sort by timestamp desc
        if not movie_ratings.empty and 'timestamp' in movie_ratings.columns:
             movie_ratings = movie_ratings.sort_values(by='timestamp', ascending=False)
             
        return movie_ratings.to_dict('records')
    except Exception as e:
        print(f"Error reading ratings: {e}")
        return []

def add_user_rating(movie_id, user_email, rating):
    """
    Adds a user rating to ratings.csv
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "ratings.csv")
    
    import time
    
    try:
        new_row = {
            'rating_id': int(time.time() * 1000),
            'movie_id': int(movie_id),
            'user_email': user_email,
            'rating': float(rating),
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        header = not os.path.exists(csv_path)
        
        # Simple append
        df = pd.DataFrame([new_row])
        df.to_csv(csv_path, mode='a', header=header, index=False)
        return True, "Rating added"
    except Exception as e:
        return False, str(e)

def get_movie_rating_stats(movie_id):
    """
    Calculates average user rating and count.
    """
    ratings = get_user_ratings(movie_id)
    if not ratings:
        return 0.0, 0
        
    total = sum([r['rating'] for r in ratings])
    count = len(ratings)
    return round(total / count, 1), count

def get_user_activity(user_email):
    """
    Returns a unified list of user's ratings and reviews.
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    activity = []
    
    # Load TMDB Cache for Fallback
    cache_path = os.path.join(base_dir, "tmdb_cache_v2.json")
    tmdb_db_ids = {}
    if os.path.exists(cache_path):
        try:
             with open(cache_path, 'r') as f:
                 cache_data = json.load(f)
                 # Map TMDB ID -> Title
                 for title, data in cache_data.items():
                     if 'tmdb_id' in data:
                         tmdb_db_ids[data['tmdb_id']] = title
        except: pass
    
    # 1. Get Ratings
    ratings_path = os.path.join(base_dir, "ratings.csv")
    if os.path.exists(ratings_path):
        try:
            df_r = pd.read_csv(ratings_path)
            user_ratings = df_r[df_r['user_email'] == user_email].to_dict('records')
            for r in user_ratings:
                r['type'] = 'rating'
                # Enrich with movie title
                movie_id = int(r['movie_id'])
                if movies_df is not None:
                     movie = movies_df[movies_df['movie_id'] == movie_id]
                     if not movie.empty:
                         r['movie_title'] = movie.iloc[0]['title']
                
                # Fallback to TMDB Cache
                if 'movie_title' not in r and movie_id in tmdb_db_ids:
                    r['movie_title'] = tmdb_db_ids[movie_id]

                if 'movie_title' not in r:
                    r['movie_title'] = f"Unknown Movie (ID: {movie_id})"
                    
                activity.append(r)
        except Exception as e:
            print(f"Error fetching user ratings: {e}")

    # 2. Get Reviews
    reviews_path = os.path.join(base_dir, "reviews.csv")
    if os.path.exists(reviews_path):
        try:
            df_rv = pd.read_csv(reviews_path)
            user_reviews = df_rv[df_rv['user_email'] == user_email].to_dict('records')
            for r in user_reviews:
                r['type'] = 'review'
                movie_id = int(r['movie_id'])
                if movies_df is not None:
                     movie = movies_df[movies_df['movie_id'] == movie_id]
                     if not movie.empty:
                         r['movie_title'] = movie.iloc[0]['title']

                # Fallback to TMDB Cache
                if 'movie_title' not in r and movie_id in tmdb_db_ids:
                    r['movie_title'] = tmdb_db_ids[movie_id]

                if 'movie_title' not in r:
                     r['movie_title'] = f"Unknown Movie (ID: {movie_id})"
                     
                activity.append(r)
        except Exception as e:
             print(f"Error fetching user reviews: {e}")
             
    # Sort by timestamp
    # Timestamps are strings, so simple sort works for ISO format
    activity.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
    
    return activity
