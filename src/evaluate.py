"""Offline evaluation: RMSE for rating prediction and Precision@K for ranking.

Usage: python src/evaluate.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from recommender import Recommender, load_data

K = 10
LIKE_THRESHOLD = 4.0


def main():
    movies, ratings = load_data()
    train, test = train_test_split(ratings, test_size=0.2, random_state=42)
    rec = Recommender(movies, train)

    # RMSE on held-out ratings
    pred, true, base = [], [], []
    global_mean = train["rating"].mean()
    for row in test.itertuples():
        u, m = rec.uid_to_idx.get(row.userId), rec.mid_to_idx.get(row.movieId)
        if u is None or m is None:
            continue
        p = rec.user_means[u] + rec.user_factors[u] @ rec.item_factors[:, m]
        pred.append(np.clip(p, 0.5, 5))
        true.append(row.rating)
        base.append(global_mean)
    rmse = float(np.sqrt(np.mean((np.array(pred) - np.array(true)) ** 2)))
    rmse_base = float(np.sqrt(np.mean((np.array(base) - np.array(true)) ** 2)))

    # Precision@K: of the top-K unseen recommendations, how many did the user later rate >= 4?
    liked = test[test["rating"] >= LIKE_THRESHOLD].groupby("userId")["movieId"].apply(set)
    precisions = []
    for uid, liked_movies in liked.items():
        u = rec.uid_to_idx.get(uid)
        if u is None:
            continue
        scores = rec.svd_scores(u)
        scores[rec.seen(u)] = -np.inf
        top = rec.movie_ids[np.argsort(-scores)[:K]]
        precisions.append(len(set(top) & liked_movies) / K)
    p_at_k = float(np.mean(precisions))

    print(f"Baseline (global mean) RMSE : {rmse_base:.4f}")
    print(f"SVD RMSE                    : {rmse:.4f}")
    print(f"SVD Precision@{K}            : {p_at_k:.4f}")
    pd.DataFrame([{"baseline_rmse": rmse_base, "svd_rmse": rmse, f"precision_at_{K}": p_at_k}]) \
        .round(4).to_csv("reports/metrics.csv", index=False)


if __name__ == "__main__":
    import os
    os.makedirs("reports", exist_ok=True)
    main()
