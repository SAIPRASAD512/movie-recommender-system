import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Encode genres and scale features for clustering"""
    df['genre_list'] = df['genre'].apply(lambda x: x.split(","))
    mlb = MultiLabelBinarizer()
    genre_encoded = mlb.fit_transform(df['genre_list'])
    genre_df = pd.DataFrame(genre_encoded, columns=mlb.classes_)
    
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(genre_df)
    
    return pd.DataFrame(scaled_features, columns=mlb.classes_), mlb

if __name__ == "__main__":
    df = pd.read_csv("data/processed/cleaned_data.csv")
    X, mlb = feature_engineering(df)
    X.to_csv("data/processed/features.csv", index=False)
    print("✅ Features engineered and saved")
