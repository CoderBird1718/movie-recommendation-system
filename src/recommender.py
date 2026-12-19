"""Movie recommender: content-based, item-item collaborative filtering, and SVD."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA = Path(__file__).resolve().parent.parent / "data"


def load_data(data_dir: Path = DATA):
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")
    return movies, ratings


class Recommender:
    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame, n_factors: int = 50):
        self.movies = movies.reset_index(drop=True)
        self.ratings = ratings
        self.n_factors = n_factors
        self._fit()

    def _fit(self):
        m = self.movies
        self.movie_ids = m["movieId"].to_numpy()
        self.title_to_idx = {t: i for i, t in enumerate(m["title"])}
        self.mid_to_idx = {mid: i for i, mid in enumerate(self.movie_ids)}

        # Content-based: TF-IDF on genres
        genres = m["genres"].str.replace("|", " ", regex=False).str.replace("-", "", regex=False)
        tfidf = TfidfVectorizer(token_pattern=r"[A-Za-z]+")
        self.content_sim = cosine_similarity(tfidf.fit_transform(genres))

        # User-item matrix
        self.user_ids = np.sort(self.ratings["userId"].unique())
        self.uid_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        rows = self.ratings["userId"].map(self.uid_to_idx)
        cols = self.ratings["movieId"].map(self.mid_to_idx)
        ok = cols.notna()
        self.R = csr_matrix(
            (self.ratings.loc[ok, "rating"], (rows[ok], cols[ok].astype(int))),
            shape=(len(self.user_ids), len(self.movie_ids)))

        # Item-item collaborative filtering on mean-centered ratings
        user_means = np.asarray(self.R.sum(1)).ravel() / np.maximum(np.diff(self.R.indptr), 1)
        self.user_means = user_means
        centered = self.R.copy().astype(float)
        centered.data = centered.data - np.repeat(user_means, np.diff(centered.indptr))
        self.item_sim = cosine_similarity(centered.T.tocsr(), dense_output=True)
        np.fill_diagonal(self.item_sim, 0)

        # SVD matrix factorisation on the same centered matrix
        k = min(self.n_factors, min(centered.shape) - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=42)
        self.user_factors = self.svd.fit_transform(centered)
        self.item_factors = self.svd.components_
        self.centered = centered

    # ---------- scoring helpers ----------
    def svd_scores(self, user_idx: int) -> np.ndarray:
        return self.user_means[user_idx] + self.user_factors[user_idx] @ self.item_factors

    def seen(self, user_idx: int) -> np.ndarray:
        return self.R[user_idx].indices

    # ---------- public API ----------
    def similar_movies(self, title: str, n: int = 10, alpha: float = 0.5) -> pd.DataFrame:
        """Hybrid of item-item CF similarity and genre similarity (alpha = CF weight)."""
        i = self.title_to_idx[title]
        cf = self.item_sim[i]
        cf = (cf - cf.min()) / (cf.max() - cf.min() + 1e-9)
        score = alpha * cf + (1 - alpha) * self.content_sim[i]
        score[i] = -1
        top = np.argsort(-score)[:n]
        out = self.movies.iloc[top][["title", "genres"]].copy()
        out["score"] = score[top].round(3)
        return out.reset_index(drop=True)

    def recommend_for_user(self, user_id: int, n: int = 10) -> pd.DataFrame:
        u = self.uid_to_idx[user_id]
        scores = self.svd_scores(u)
        scores[self.seen(u)] = -np.inf
        top = np.argsort(-scores)[:n]
        out = self.movies.iloc[top][["title", "genres"]].copy()
        out["predicted_rating"] = np.clip(scores[top], 0.5, 5).round(2)
        return out.reset_index(drop=True)

    def user_history(self, user_id: int, n: int = 10) -> pd.DataFrame:
        r = self.ratings[self.ratings["userId"] == user_id].sort_values("rating", ascending=False).head(n)
        return r.merge(self.movies, on="movieId")[["title", "genres", "rating"]]
