import pandas as pd

def recommend_movie(movie_title, df, top_n=5):
    """Recommend similar movies from the same DBSCAN cluster"""
    if movie_title not in df['title'].values:
        return ["Movie not found in dataset."]
    
    cluster_id = df.loc[df['title'] == movie_title, 'cluster'].values[0]
    cluster_movies = df[df['cluster'] == cluster_id]['title'].tolist()
    
    recommendations = [m for m in cluster_movies if m != movie_title][:top_n]
    return recommendations

if __name__ == "__main__":
    df = pd.read_csv("data/processed/clustered_movies.csv")
    df['title'] = pd.read_csv("data/raw/netflix_titles.csv")['title']  # join titles back

    movie = "Inception"
    recs = recommend_movie(movie, df)
    print(f"🎬 Because you watched {movie}, you may also like:")
    for r in recs:
        print(f"- {r}")
