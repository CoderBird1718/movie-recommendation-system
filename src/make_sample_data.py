"""Create a tiny synthetic MovieLens-style dataset for testing without internet.

For the real project use src/download_data.py (MovieLens). Usage: python src/make_sample_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(0)
DATA = Path(__file__).resolve().parent.parent / "data"
DATA.mkdir(exist_ok=True)

genres = ["Action", "Comedy", "Drama", "Romance", "Sci-Fi", "Thriller", "Animation"]
n_movies, n_users = 400, 300
movies = pd.DataFrame({
    "movieId": range(1, n_movies + 1),
    "title": [f"Movie {i} ({1990 + i % 30})" for i in range(1, n_movies + 1)],
    "genres": ["|".join(rng.choice(genres, rng.integers(1, 4), replace=False)) for _ in range(n_movies)],
})
taste = rng.normal(size=(n_users, len(genres)))
rows = []
for u in range(1, n_users + 1):
    for m in rng.choice(n_movies, rng.integers(20, 80), replace=False):
        g = movies.loc[m, "genres"].split("|")
        score = np.mean([taste[u - 1, genres.index(x)] for x in g]) + rng.normal(0, 0.5)
        rows.append((u, m + 1, float(np.clip(round((3 + score) * 2) / 2, 0.5, 5)), 0))
pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(DATA / "ratings.csv", index=False)
movies.to_csv(DATA / "movies.csv", index=False)
print("Synthetic data saved to", DATA)
