import pandas as pd

def load_data(file_path: str) -> pd.DataFrame:
    """Load raw OTT dataset"""
    return pd.read_csv(file_path)

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Basic cleaning: drop nulls, standardize text"""
    df = df.dropna(subset=['title', 'genre'])
    df['genre'] = df['genre'].str.lower().str.strip()
    df['country'] = df['country'].fillna("Unknown")
    return df

if __name__ == "__main__":
    df = load_data("data/raw/netflix_titles.csv")
    df_clean = clean_data(df)
    df_clean.to_csv("data/processed/cleaned_data.csv", index=False)
    print("✅ Data cleaned and saved to processed folder")
