import os
import pandas as pd
from scripts import (
    exploration,
    feature_engineering,
    dbscan_clustering,
    recommender_demo
)

DATA_RAW = "data/raw/netflix_titles.csv"
DATA_PROCESSED = "data/processed/"

def main():
    os.makedirs(DATA_PROCESSED, exist_ok=True)

    # 1. Data Cleaning
    print("🔹 Step 1: Cleaning data...")
    df = exploration.load_data(DATA_RAW)
    df_clean = exploration.clean_data(df)
    df_clean.to_csv(os.path.join(DATA_PROCESSED, "cleaned_data.csv"), index=False)

    # 2. Feature Engineering
    print("🔹 Step 2: Feature engineering...")
    X, mlb = feature_engineering.feature_engineering(df_clean)
    X.to_csv(os.path.join(DATA_PROCESSED, "features.csv"), index=False)

    # 3. DBSCAN Clustering
    print("🔹 Step 3: Running DBSCAN...")
    clusters = dbscan_clustering.run_dbscan(X, eps=1.2, min_samples=10)
    df_clean['cluster'] = clusters
    df_clean.to_csv(os.path.join(DATA_PROCESSED, "clustered_movies.csv"), index=False)

    # 4. Demo Recommendation
    print("🔹 Step 4: Running recommendation demo...")
    movie = "Inception"  # example
    recs = recommender_demo.recommend_movie(movie, df_clean)
    print(f"\n🎬 Because you watched {movie}, you may also like:")
    for r in recs:
        print(f"- {r}")

if __name__ == "__main__":
    main()
