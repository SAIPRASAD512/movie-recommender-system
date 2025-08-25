# 🎬 Movie Recommendation System (DBSCAN + Business Use Case)

This project builds a **content-based movie recommendation system** using the **Netflix dataset**.  
We apply **data cleaning, feature engineering, clustering (DBSCAN)**, and a **recommendation function** to suggest similar movies.  

---

## 📂 Project Structure

```
.
├── data/
│   ├── raw/
│   │   └── netflix_titles.csv         # Original dataset
│   ├── processed/                     # Cleaned & processed data outputs
│
├── scripts/
│   ├── exploration.py                 # Data exploration & cleaning
│   ├── feature_engineering.py         # Feature encoding & scaling
│   ├── dbscan_clustering.py           # DBSCAN clustering model
│   ├── recommender_demo.py            # Recommender function
│
├── run_pipeline.py                    # End-to-end pipeline runner
├── requirements.txt                   # Dependencies
└── README.md                          # Project documentation
```

---

## 📊 Dataset

We use the **[Netflix Movies and TV Shows dataset](https://www.kaggle.com/shivamb/netflix-shows)** from Kaggle.  

**Columns include:**  
- `title` – Name of the show/movie  
- `director` – Director(s)  
- `cast` – Main actors  
- `country` – Country of production  
- `date_added` – Date Netflix added it  
- `release_year` – Year of release  
- `rating` – Age rating (e.g., PG, R)  
- `listed_in` – Genres/categories  
- `description` – Short description  

---

## 🚀 Workflow

1. **Exploration & Cleaning** (`exploration.py`)  
   - Handle missing values  
   - Normalize text (genres, countries)  

2. **Feature Engineering** (`feature_engineering.py`)  
   - Multi-label binarization of genres & countries  
   - Scaling for DBSCAN input  

3. **Clustering** (`dbscan_clustering.py`)  
   - Apply **DBSCAN** for unsupervised clustering  
   - Label noise and meaningful clusters  

4. **Recommendation Demo** (`recommender_demo.py`)  
   - Find the cluster of a given movie  
   - Recommend similar titles from the same cluster  

5. **End-to-End Run** (`run_pipeline.py`)  
   - Executes the full pipeline (clean → features → cluster → recommend)  

---

## ⚡ How to Run

### 1. Clone the repo
```bash
git clone https://github.com/SAIPRASAD512/movie-recommender-system.git
cd movie-recommender-dbscan
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add dataset
- Download `netflix_titles.csv` from [Kaggle](https://www.kaggle.com/shivamb/netflix-shows)  
- Place it in `data/raw/`

### 4. Run pipeline
```bash
python run_pipeline.py
```

### 5. Example Output
```
🎬 Because you watched Inception, you may also like:
- Shutter Island
- Interstellar
- The Prestige
```

---

## 🛠️ Tech Stack

- **Python** (pandas, numpy, scikit-learn)  
- **DBSCAN** (clustering)  
- **Content-based recommendations**  

---

## 📈 Business Use Case

This project demonstrates how **streaming platforms** like Netflix or Prime Video can:  
- Cluster movies into **hidden groups** (genres, styles, themes)  
- Provide **personalized recommendations** for users  
- Detect **niche clusters** (e.g., regional or genre-specific content)  
