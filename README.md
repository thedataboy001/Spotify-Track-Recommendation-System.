
# Spotify Track Recommendation System

**Overview:**
- **Purpose:** This project builds a content-based recommendation system that suggests tracks similar to a user-selected track.
- **How it works:** I engineer per-track feature vectors (audio & metadata features, one-hot genre encoding, and hashed artist features) and compute cosine similarity between the track and all other tracks to produce ranked recommendations.

**Dataset:**
- The dataset used for exploration is the Spotify tracks dataset from [Hugging Face](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (preprocessed and saved as a CSV under `data/spotify_tracks.csv`). The exploratory notebook is `EDA.ipynb` which demonstrates feature engineering and building the item feature matrix.

**Quick Features Summary:**
- **Numerical audio features:** normalized values (tempo, loudness, danceability, energy, etc.).
- **Genre encoding:** one-hot encoded genre columns.
- **Artist hashing:** FeatureHasher used to bucket multi-artist strings to a compact numeric representation.
- **Similarity metric:** cosine similarity on the combined feature vectors.

**Setup:**
- **Install dependencies:**

	```bash
	pip install -r requirements.txt
	```

- **Data:** Place or generate `data/spotify_tracks.csv` (the notebook shows how to pull and preprocess the dataset).

**Usage:**
- Run the exploratory notebook to prepare artifacts and inspect results: open and run [EDA.ipynb](EDA.ipynb).
- The notebook creates an item feature matrix (`item_features`) and a metadata lookup (`metadata_lookup`). Use the provided functions to get recommendations:

	- `get_next_songs(seed_track_id, feature_matrix, metadata, n_recs=5)` — returns top `n_recs` similar tracks (metadata rows).
	- `test_recommender(seed_idx, feature_matrix, metadata_df, n=5)` — an index-based helper that prints the seed and returns a DataFrame of recommended items with similarity scores.

Example (from the notebook):

```python
next_song_01 = get_next_songs('4pR4oQJULf7FDB54TleMyH', item_features, metadata_lookup, n_recs=5)
print(next_song_01[['track_name','artists','track_genre']])
```

**Project structure:**
- **`EDA.ipynb`**: Notebook containing data loading, preprocessing, feature engineering, and recommender testing.
- **`app.py`**: (optional) place to add a small API or CLI to serve recommendations.
- **`data/`**: Raw or saved CSVs like `spotify_tracks.csv`.
- **`model/`**: Suggested folder to store serialized artifacts (e.g., `feature_matrix.pkl`, `metadata.pkl`).