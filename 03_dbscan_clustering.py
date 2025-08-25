import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

def run_dbscan(X, eps=0.5, min_samples=5):
    """Apply DBSCAN clustering"""
    db = DBSCAN(eps=eps, min_samples=min_samples)
    clusters = db.fit_predict(X)
    return clusters

if __name__ == "__main__":
    X = pd.read_csv("data/processed/features.csv")
    clusters = run_dbscan(X, eps=1.2, min_samples=10)
    X['cluster'] = clusters
    X.to_csv("data/processed/clustered_movies.csv", index=False)

    score = silhouette_score(X.drop(columns=['cluster']), X['cluster'])
    print(f"✅ DBSCAN completed. Silhouette Score = {score:.2f}")
