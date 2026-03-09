from flask import Flask, request, jsonify
from flask_cors import CORS
import firebase_config
import recommender
import os
import requests
import json
import concurrent.futures
import time

# --- Circuit Breaker: Skip TMDB if it's down ---
consecutive_failures = 0
MAX_FAILURES = 5

app = Flask(__name__)
CORS(app) # Enable CORS for all routes

TMDB_API_KEY = "70f5fffb2aef48aa659b3e98f386e0c0" 
TMDB_BASE_URL = "https://api.themoviedb.org/3"
TMDB_IMAGE_BASE = "https://image.tmdb.org/t/p/w500"

CACHE_FILE = "tmdb_cache_v2.json"
tmdb_cache = {}

def load_cache():
    global tmdb_cache
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, 'r') as f:
                tmdb_cache = json.load(f)
            print(f"Loaded {len(tmdb_cache)} movies from cache.")
        except Exception as e:
            print(f"Error loading cache: {e}")

def save_cache():
    try:
        with open(CACHE_FILE, 'w') as f:
            json.dump(tmdb_cache, f, indent=4)
    except Exception as e:
        print(f"Error saving cache: {e}")

load_cache()

def log_debug(msg):
    try:
        with open("backend_debug.log", "a", encoding="utf-8") as f:
            f.write(str(msg) + "\n")
    except: pass

def fetch_tmdb_details(title):
    global consecutive_failures
    
    # 1. Check Cache First
    if title in tmdb_cache:
        return tmdb_cache[title]

    # circuit breaker
    if consecutive_failures >= MAX_FAILURES:
        return default_data

    default_data = {
        "poster_url": "https://placehold.co/600x900?text=No+Poster", # Fallback image
        "release_date": "N/A",
        "overview": "", # Ensure overview exists to avoid KeyError
        "cast": []
    }

    # Cache Check
    if title in tmdb_cache:
        cached_data = tmdb_cache[title]
        # Check if we have the new fields (trailer_url). If not, re-fetch.
        if 'trailer_url' in cached_data:
             return cached_data
        else:
             print(f"Refetching {title} to get trailer/providers...")
             # Fall through to fetch logic
             pass
    
    log_debug(f"--- Fetching {title} ---")
    
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

        # 2. Search API with RETRY
        search_url = f"{TMDB_BASE_URL}/search/movie"
        params = {"api_key": TMDB_API_KEY, "query": title}
        log_debug(f"Searching: {search_url}")
        
        response = None
        for attempt in range(2): # Reduce to 2 attempts
            try:
                # Shorter timeout for search
                response = requests.get(search_url, params=params, headers=headers, verify=False, timeout=3)
                if response.status_code == 200:
                    break
                else:
                    log_debug(f"Search Attempt {attempt+1} code: {response.status_code}")
            except Exception as e:
                log_debug(f"Search Attempt {attempt+1} failed/timed out")
        
        if not response or response.status_code != 200:
             log_debug("All search attempts failed.")
             return default_data
             
        results = response.json().get('results', [])
        if results:
            best_match = results[0]
            movie_id = best_match['id']
            
            # 3. Get Details + Credits + Videos + Watch Providers with RETRY
            details_url = f"{TMDB_BASE_URL}/movie/{movie_id}"
            details_params = {
                "api_key": TMDB_API_KEY,
                "append_to_response": "credits,videos,watch/providers"
            }
            
            details_resp = None
            for attempt in range(2): # Reduce to 2 attempts
                try:
                    # Shorter timeout for details
                    details_resp = requests.get(details_url, params=details_params, headers=headers, verify=False, timeout=3)
                    if details_resp.status_code == 200:
                        break
                    else:
                         log_debug(f"Details Attempt {attempt+1} code: {details_resp.status_code}")
                except Exception as e:
                    log_debug(f"Details Attempt {attempt+1} failed/timed out")

            if details_resp and details_resp.status_code == 200:
                data = details_resp.json()
                
                poster_path = data.get('poster_path')
                log_debug(f"Poster Path: {poster_path}")
                
                if poster_path:
                    default_data["poster_url"] = f"{TMDB_IMAGE_BASE}{poster_path}"
                else:
                    log_debug(f"DEBUG: No poster_path for {title}.")

                default_data["release_date"] = data.get('release_date', 'N/A')
                default_data["overview"] = data.get('overview')
                
                credits = data.get('credits', {})
                crew = credits.get('crew', [])
                cast = credits.get('cast', [])
                
                director = next((m['name'] for m in crew if m['job'] == 'Director'), "Unknown")
                if director == "Unknown" and crew:
                        director = crew[0]['name']
                        
                top_cast = [m['name'] for m in cast[:5]]
                
                # --- New: Videos (Trailer) ---
                videos = data.get('videos', {}).get('results', [])
                trailer_key = None
                # Prefer Official Trailer on YouTube
                for v in videos:
                    if v.get('site') == 'YouTube' and v.get('type') == 'Trailer' and v.get('official') == True:
                         trailer_key = v.get('key')
                         break
                # Fallback to any Trailer
                if not trailer_key:
                    for v in videos:
                        if v.get('site') == 'YouTube' and v.get('type') == 'Trailer':
                             trailer_key = v.get('key')
                             break
                # Fallback to any YouTube video
                if not trailer_key:
                     for v in videos:
                        if v.get('site') == 'YouTube':
                             trailer_key = v.get('key')
                             break
                             
                if trailer_key:
                    default_data["trailer_url"] = f"https://www.youtube.com/watch?v={trailer_key}"
                else:
                    default_data["trailer_url"] = None

                # --- New: Watch Providers ---
                # Prioritize IN (India) then US (United States)
                providers = data.get('watch/providers', {}).get('results', {})
                flatrate_providers = []
                
                region_code = 'IN' # Default to India for this user base? Or make dynamic.
                # Let's check IN first, if empty, check US.
                
                provider_data = providers.get('IN', {})
                if not provider_data:
                     provider_data = providers.get('US', {})
                     
                if 'flatrate' in provider_data:
                    flatrate_providers = [p['provider_name'] for p in provider_data['flatrate']]
                
                # If still empty, check 'buy' or 'rent' just in case? Or just leave empty.
                # Prompt asks for "streaming platforms such as Netflix...", implies flatrate.
                
                default_data["watch_providers"] = flatrate_providers

                default_data["director"] = director
                default_data["cast"] = top_cast
                default_data["tmdb_id"] = movie_id # Save TMDB ID for later
                
                # 4. Save to Cache
                tmdb_cache[title] = default_data
                save_cache()
                
                consecutive_failures = 0 # Reset on success
                return default_data
        else:
            log_debug("No results found.")

    except Exception as e:
        log_debug(f"Exception: {e}")
        consecutive_failures += 1 # Increment failure on exception
    
    return default_data

# --- Helper: Unified Enrichment Logic ---
def apply_tmdb_details(movie, details):
    """Safely applies TMDB details to a movie dictionary."""
    placeholder_poster = "https://placehold.co/600x900?text=No+Poster"
    
    # Update poster_url if details has a real one, or if movie currently has a placeholder/nothing
    new_poster = details.get('poster_url')
    curr_poster = movie.get('poster_url', '')
    if new_poster and new_poster != placeholder_poster:
        movie['poster_url'] = new_poster
    elif not curr_poster or curr_poster == placeholder_poster:
        movie['poster_url'] = new_poster or placeholder_poster

    # Update release_date
    new_release = details.get('release_date')
    curr_release = movie.get('release_date', 'N/A')
    if new_release and new_release != 'N/A':
        movie['release_date'] = new_release
    elif curr_release == 'N/A':
        movie['release_date'] = new_release or 'N/A'
        
    # Only update overview if it's missing or if details has a better one
    if details.get('overview'):
        movie['overview'] = details['overview']
    elif 'overview' not in movie:
        movie['overview'] = ""
        
    # Only update director if it's currently Unknown and details has a real one
    new_director = details.get('director')
    curr_director = movie.get('director', 'Unknown')
    if new_director and new_director != 'Unknown':
        if curr_director == 'Unknown':
            movie['director'] = new_director
            
    # Only update cast if current is empty or placeholder and details has more
    new_cast = details.get('cast', [])
    curr_cast = movie.get('cast', [])
    if isinstance(curr_cast, str):
        try: curr_cast = eval(curr_cast)
        except: curr_cast = []
        
    if new_cast and len(new_cast) > 0:
        if not curr_cast or len(curr_cast) == 0:
            movie['cast'] = new_cast
            
    movie['trailer_url'] = details.get('trailer_url', movie.get('trailer_url'))
    movie['watch_providers'] = details.get('watch_providers', movie.get('watch_providers', []))
    return movie


@app.route('/')
def home():
    return "Underrated Movie Recommender API is Running!"

@app.route('/recommend', methods=['POST'])
def recommend():
    data = request.json
    preferences = data.get('preferences', {})
    
    recommendations = recommender.recommend_for_user(preferences)
    print(f"DEBUG: Starting Enrichment for {len(recommendations)} movies...")
    
    def enrich_movie(movie):
        try:
            details = fetch_tmdb_details(movie['title'])
            apply_tmdb_details(movie, details)
        except Exception as e:
            print(f"Error enriching movie {movie.get('title')}: {e}")
            # Fallback for essentials
            if 'poster_url' not in movie: movie['poster_url'] = "https://placehold.co/600x900?text=No+Poster"
            if 'release_date' not in movie: movie['release_date'] = "N/A"
        return movie

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
        recommendations = list(executor.map(enrich_movie, recommendations))
            
    return jsonify(recommendations)



def fetch_underrated_from_tmdb(language, count=10, min_vote_count=50):
    """
    Fetches underrated movies from TMDB Discover API.
    Criteria: High Rating (>7.0), Low Popularity (<25), Specific Language.
    """
    try:
        url = f"{TMDB_BASE_URL}/discover/movie"
        params = {
            "api_key": TMDB_API_KEY,
            "sort_by": "popularity.asc",
            "vote_count.gte": 0, # Temporarily 0
            "vote_average.gte": 6.0, # Temporarily 6.0
            "popularity.lte": 20, # Significantly lowered to avoid overrated movies
            "with_original_language": language,
            "page": 1
        }
        
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        }

        response = None
        for attempt in range(2): # Reduce to 2 attempts
            try:
                # Shorter timeout: 2 seconds is enough for a discovery API
                response = requests.get(url, params=params, headers=headers, verify=False, timeout=2)
                if response.status_code == 200:
                    break
                else:
                    print(f"Underrated Fetch Attempt {attempt+1} code: {response.status_code}")
            except Exception as e:
                print(f"Underrated Fetch Attempt {attempt+1} timed out/failed for {language}") # Log shorter error
                # No sleep needed for discovery errors, just move on

        if response and response.status_code == 200:
            results = response.json().get('results', [])
            movies = []
            
            for item in results[:count]:
                # Map TMDB item to our Movie model
                movie = {
                    'movie_id': item['id'], # Use TMDB ID directly
                    'title': item['title'],
                    'overview': item['overview'],
                    'genres': "Drama", # Placeholder or map from genre_ids if available
                    'language': item['original_language'],
                    'rating': item['vote_average'],
                    'popularity_score': item['popularity'],
                    'poster_url': f"{TMDB_IMAGE_BASE}{item['poster_path']}" if item.get('poster_path') else "https://placehold.co/600x900?text=No+Poster",
                    'release_date': item.get('release_date', 'N/A'),
                    'director': "Unknown", # Need details fetch for this
                    'cast': [],
                    'user_rating_avg': 0.0,
                    'user_rating_count': 0
                }
                movies.append(movie)
            return movies
    except Exception as e:
        print(f"Error fetching underrated for {language}: {e}")
    return []

@app.route('/home', methods=['POST'])
def home_feed():
    try:
        data = request.json
        preferences = data.get('preferences', {})
        
        # 1. Get categorized raw data
        feed = recommender.get_home_feed(preferences)
        
        # 2. OVERWRITE Underrated Section with TMDB Data (Parallel Fetch)
        print("Fetching Underrated Movies from TMDB (Parallel)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
            future_en = executor.submit(fetch_underrated_from_tmdb, 'en', 10, 50)
            future_ml = executor.submit(fetch_underrated_from_tmdb, 'ml', 10, 5)
            
            underrated_en = future_en.result()
            underrated_ml = future_ml.result()
            
        feed['underrated'] = (underrated_en or []) + (underrated_ml or [])
        
        # 3. Extract all unique movies to batch enrich them efficiently
        all_movies = []
        for category in feed.values():
            all_movies.extend(category)
            
        # Deduplicate by title to avoid fetching same movie multiple times
        unique_movies = {m['title']: m for m in all_movies}.values()
        
        print(f"DEBUG: Enchanting {len(unique_movies)} unique movies for Home Screen...")

        # 4. Enrich in Parallel
        def enrich_movie(movie):
            try:
                details = fetch_tmdb_details(movie['title'])
                apply_tmdb_details(movie, details)
            except Exception as e:
                print(f"Error enriching {movie.get('title')}: {e}")
                # Ensure basic fields exist even on error
                if 'poster_url' not in movie: movie['poster_url'] = "https://placehold.co/600x900?text=No+Poster"
                if 'release_date' not in movie: movie['release_date'] = "N/A"
                if 'overview' not in movie: movie['overview'] = ""
            return movie

        # Use ThreadPool but maybe limit if we have too many
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            enriched_list = list(executor.map(enrich_movie, unique_movies))
            
        # 5. Re-distribute back to categories
        enriched_map = {m['title']: m for m in enriched_list}
        
        final_feed = {}
        for category_name, raw_list in feed.items():
            final_feed[category_name] = []
            for raw_movie in raw_list:
                if raw_movie['title'] in enriched_map:
                    final_feed[category_name].append(enriched_map[raw_movie['title']])
                    
        return jsonify(final_feed)

    except Exception as e:
        print(f"Home Feed Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/search', methods=['GET'])
def search():
    try:
        query = request.args.get('q', '')
        genre = request.args.get('genre')
        language = request.args.get('language')
        
        # Allow empty query if filters are present
        if len(query) < 2 and not genre and not language:
            return jsonify([])
            
        results = recommender.search_movies(query, genre=genre, language=language)
        
        # 2. Enrich in Parallel
        def enrich_movie(movie):
            try:
                # Lightweight enrichment (check cache first)
                if movie['title'] in tmdb_cache:
                    cached = tmdb_cache[movie['title']]
                    apply_tmdb_details(movie, cached)
                else:
                    details = fetch_tmdb_details(movie['title'])
                    apply_tmdb_details(movie, details)
            except Exception as e:
                print(f"Error enriching search result {movie.get('title')}: {e}")
                if 'poster_url' not in movie: movie['poster_url'] = "https://placehold.co/600x900?text=No+Poster"
                if 'release_date' not in movie: movie['release_date'] = "N/A"
            return movie

        # Use ThreadPool to speed up enrichment
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            enriched_results = list(executor.map(enrich_movie, results))
            
        return jsonify(enriched_results)
    except Exception as e:
        print(f"Search Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/movie/<int:movie_id>', methods=['GET'])
def movie_details(movie_id):
    movie = recommender.get_movie_details(movie_id)
    if movie:
        details = fetch_tmdb_details(movie['title'])
        apply_tmdb_details(movie, details)
        return jsonify(movie)
    return jsonify({"error": "Movie not found"}), 404

@app.route('/user/preferences', methods=['POST'])
def save_preferences():
    data = request.json
    user_id = data.get('user_id')
    prefs = data.get('preferences')
    
    if not user_id or not prefs:
        return jsonify({"error": "Missing data"}), 400
        
    if firebase_config.db:
        try:
            users_ref = firebase_config.db.collection('users')
            users_ref.document(user_id).set({
                'preferences': prefs
            }, merge=True)
            return jsonify({"status": "success", "message": "Preferences saved"})
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    else:
        return jsonify({"error": "Database not connected"}), 503

@app.route('/user/<user_id>', methods=['GET'])
def get_user_profile(user_id):
    if not firebase_config.db:
        return jsonify({"error": "Database not connected"}), 503
        
    try:
        users_ref = firebase_config.db.collection('users')
        doc = users_ref.document(user_id).get()
        if doc.exists:
            return jsonify(doc.to_dict())
        else:
            return jsonify({}), 200 # Return empty if user doc doesn't exist yet
    except Exception as e:
        print(f"Get User Profile Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/user/profile', methods=['POST'])
def update_user_profile():
    try:
        data = request.json
        user_id = data.get('user_id')
        username = data.get('username')
        
        if not user_id:
            return jsonify({"error": "Missing user_id"}), 400
            
        if not firebase_config.db:
            return jsonify({"error": "Database not connected"}), 503
            
        try:
            users_ref = firebase_config.db.collection('users')
            users_ref.document(user_id).set({
                'username': username
            }, merge=True)
            return jsonify({"status": "success", "message": "Profile updated"})
        except Exception as e:
            print(f"Update User Profile Error: {e}")
            return jsonify({"error": str(e)}), 500
    except Exception as e:
         # Log outer error but return 500
        print(f"Server Error in /user/profile: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/add_movie', methods=['POST'])
def admin_add_movie():
    try:
        data = request.json
        # Validation
        required_fields = ['title', 'genres', 'language', 'rating']
        for field in required_fields:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400
                
        success, message = recommender.add_movie(data)
        
        if success:
             # Optionally clear cache for this title if it exists to force refresh
             if data['title'] in tmdb_cache:
                 del tmdb_cache[data['title']]
                 save_cache()
                 
             return jsonify({"status": "success", "message": message})
        else:
             return jsonify({"error": message}), 500
             
    except Exception as e:
        print(f"Admin Add Movie Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/edit_movie/<int:movie_id>', methods=['POST'])
def admin_edit_movie(movie_id):
    try:
        data = request.json
        success, message = recommender.edit_movie(movie_id, data)
        
        if success:
             # Optionally clear cache for this title if title was updated
             title = data.get('title')
             if title and title in tmdb_cache:
                 del tmdb_cache[title]
                 save_cache()
                 
             return jsonify({"status": "success", "message": message})
        else:
             return jsonify({"error": message}), 500
             
    except Exception as e:
        print(f"Admin Edit Movie Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/delete_movie/<int:movie_id>', methods=['DELETE'])
def admin_delete_movie(movie_id):
    try:
        success, message = recommender.delete_movie(movie_id)
        if success:
             return jsonify({"status": "success", "message": message})
        else:
             return jsonify({"error": message}), 500
    except Exception as e:
        print(f"Admin Delete Movie Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/delete_user/<user_id>', methods=['DELETE'])
def admin_delete_user(user_id):
    try:
        # 1. Delete from Firebase Auth
        try:
            firebase_config.auth.delete_user(user_id)
        except Exception as auth_err:
            print(f"Auth Delete Error (User might not exist in Auth): {auth_err}")
            # Continue to delete from Firestore even if auth delete fails
            
        # 2. Delete from Firestore
        users_ref = firebase_config.db.collection('users')
        users_ref.document(user_id).delete()
        
        return jsonify({"status": "success", "message": "User deleted successfully"})
        
    except Exception as e:
        print(f"Admin Delete User Error: {e}")
        return jsonify({"error": str(e)}), 500
def admin_delete_review(review_id):
    try:
        success, message = recommender.delete_review(review_id)
        if success:
             return jsonify({"status": "success", "message": message})
        else:
             return jsonify({"error": message}), 500
    except Exception as e:
        print(f"Admin Delete Review Error: {e}")
        return jsonify({"error": str(e)}), 500

def fetch_tmdb_reviews(tmdb_id):
    if not tmdb_id: return []
    try:
        url = f"{TMDB_BASE_URL}/movie/{tmdb_id}/reviews"
        params = {"api_key": TMDB_API_KEY}
        response = requests.get(url, params=params, verify=False, timeout=5)
        if response.status_code == 200:
            data = response.json()
            reviews = []
            for item in data.get('results', []):
                reviews.append({
                    'review_id': f"tmdb_{item['id']}",
                    'user_email': item.get('author_details', {}).get('username', item['author']),
                    'review_text': item['content'],
                    'timestamp': item.get('created_at', ''),
                    'source': 'TMDB'
                })
            return reviews
    except Exception as e:
        print(f"TMDB Reviews Error: {e}")
    return []

def resolve_tmdb_id(title):
    """
    Finds TMDB ID for a title. 
    If in cache with ID, returns it.
    If in cache without ID, fetches ID, updates cache, returns it.
    If not in cache, fetches details (which saves ID) and returns ID.
    """
    # 1. Check Cache
    if title in tmdb_cache:
        data = tmdb_cache[title]
        if 'tmdb_id' in data:
            return data['tmdb_id']
            
    # 2. Not in cache or missing ID: Perform Search
    try:
        search_url = f"{TMDB_BASE_URL}/search/movie"
        params = {"api_key": TMDB_API_KEY, "query": title}
        response = requests.get(search_url, params=params, verify=False, timeout=5)
        
        if response.status_code == 200:
            results = response.json().get('results', [])
            if results:
                best_match = results[0]
                tmdb_id = best_match['id']
                
                # Update Cache if exists
                if title in tmdb_cache:
                    tmdb_cache[title]['tmdb_id'] = tmdb_id
                    save_cache()
                
                return tmdb_id
    except Exception as e:
        print(f"Error resolving TMDB ID for {title}: {e}")
        
    return None

@app.route('/reviews/<int:movie_id>', methods=['GET'])
def get_movie_reviews(movie_id):
    # 1. Get Local Reviews
    local_reviews = recommender.get_reviews(movie_id)
    for r in local_reviews:
        r['source'] = 'RareFlix User'
        
    # 2. Get TMDB Reviews
    tmdb_reviews = []
    try:
        # Resolve title -> TMDB ID
        movie = recommender.get_movie_details(movie_id)
        if movie:
            title = movie['title']
            tmdb_id = resolve_tmdb_id(title)
            
            if tmdb_id:
                tmdb_reviews = fetch_tmdb_reviews(tmdb_id)
    except Exception as e:
        print(f"Error fetching external reviews: {e}")
        
    # 3. Combine
    combined = local_reviews + tmdb_reviews
    return jsonify(combined)

@app.route('/reviews', methods=['POST'])
def add_movie_review():
    data = request.json
    movie_id = data.get('movie_id')
    user_email = data.get('user_email')
    review_text = data.get('review_text')
    
    if not all([movie_id, user_email, review_text]):
        return jsonify({"success": False, "message": "Missing data"}), 400
        
    success, message = recommender.add_review(movie_id, user_email, review_text)
    if success:
        return jsonify({"success": True, "message": message})
        return jsonify({"success": False, "message": message}), 500

@app.route('/ratings/<int:movie_id>', methods=['GET'])
def get_movie_ratings(movie_id):
    try:
        ratings = recommender.get_user_ratings(movie_id)
        
        # Enrich with User Names from Firebase
        if firebase_config.db:
            try:
                # Fetch all users to create a mapping (Optimized for small user base)
                # In production, you might want to cache this or look up individual users
                page = firebase_config.auth.list_users()
                user_map = {u.email: u.display_name for u in page.users if u.email}
                
                for r in ratings:
                    email = r.get('user_email')
                    if email in user_map and user_map[email]:
                         r['user_name'] = user_map[email]
                    else:
                         # Fallback to email prefix
                         r['user_name'] = email.split('@')[0] if email else "Anonymous"
            except Exception as fb_error:
                print(f"Firebase User Fetch Error: {fb_error}")
                # Fallback loop
                for r in ratings:
                    email = r.get('user_email')
                    r['user_name'] = email.split('@')[0] if email else "Anonymous"
        else:
             for r in ratings:
                email = r.get('user_email')
                r['user_name'] = email.split('@')[0] if email else "Anonymous"

        return jsonify(ratings)
    except Exception as e:
        print(f"Get Ratings Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/ratings', methods=['POST'])
def add_rating():
    try:
        data = request.json
        movie_id = data.get('movie_id')
        user_email = data.get('user_email')
        rating = data.get('rating')
        
        if not all([movie_id, user_email, rating]):
            return jsonify({"success": False, "message": "Missing data"}), 400
            
        success, message = recommender.add_user_rating(movie_id, user_email, rating)
        if success:
            return jsonify({"success": True, "message": message})
        else:
             return jsonify({"success": False, "message": message}), 500
    except Exception as e:
        print(f"Add Rating Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/users', methods=['GET'])
def admin_users():
    try:
        # Check if Firebase is initialized
        if not firebase_config.db:
             return jsonify({"error": "Firebase not initialized"}), 503
             
        # Use Firebase Admin SDK to list users
        page = firebase_config.auth.list_users()
        users = []

        # Fetch all user docs from Firestore to get status
        users_ref = firebase_config.db.collection('users')
        docs = users_ref.stream()
        user_status_map = {doc.id: doc.to_dict() for doc in docs}

        for user in page.users:
            status = user_status_map.get(user.uid, {})
            users.append({
                'uid': user.uid,
                'email': user.email,
                'display_name': user.display_name,
                'photo_url': user.photo_url,
                'last_sign_in': user.user_metadata.last_sign_in_timestamp,
                'is_blocked': status.get('is_blocked', False),
                'warnings': status.get('warnings', 0)
            })
            
        return jsonify(users)
    except Exception as e:
        print(f"Admin Users Error: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/admin/user/<user_email>/activity', methods=['GET'])
def get_user_activity_route(user_email):
    try:
        activity = recommender.get_user_activity(user_email)
        return jsonify(activity)
    except Exception as e:
         print(f"User Activity Error: {e}")
         return jsonify({"error": str(e)}), 500

@app.route('/admin/user/<user_id>/status', methods=['POST'])
def update_user_status(user_id):
    try:
        data = request.json
        action = data.get('action') # 'block', 'unblock', 'warn'
        
        if not firebase_config.db:
             return jsonify({"error": "Firebase not initialized"}), 503
             
        users_ref = firebase_config.db.collection('users')
        doc_ref = users_ref.document(user_id)
        
        if action == 'block':
            doc_ref.set({'is_blocked': True}, merge=True)
            # Optionally disable in Auth as well
            try:
                firebase_config.auth.update_user(user_id, disabled=True)
            except: pass
        elif action == 'unblock':
            doc_ref.set({'is_blocked': False}, merge=True)
            try:
                firebase_config.auth.update_user(user_id, disabled=False)
            except: pass
        elif action == 'warn':
            # Simple increment for warnings
            doc = doc_ref.get()
            current_warnings = 0
            if doc.exists:
                current_warnings = doc.to_dict().get('warnings', 0)
            doc_ref.set({'warnings': current_warnings + 1}, merge=True)
            
        return jsonify({"status": "success", "action": action})
    except Exception as e:
        print(f"Update User Status Error: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5001))
    app.run(host='0.0.0.0', port=port, debug=True)
