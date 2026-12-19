# Movie Recommendation System

A hybrid movie recommender built on the MovieLens dataset with a Streamlit app.

## What it does
- **Movies like this**: blends item-item collaborative filtering (cosine similarity on mean-centered ratings) with content-based genre similarity (TF-IDF). A slider controls the mix.
- **Recommend for a user**: matrix factorisation (truncated SVD) predicts ratings for movies the user has not seen and returns the top N.

## Dataset
[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) (about 100k ratings, 9k movies, 600 users). Downloaded by `src/download_data.py`.

## Evaluation
Random 80/20 split of ratings from MovieLens Latest Small, evaluated on the held-out 20%.

| Metric | Value |
|---|---|
| RMSE, global-mean baseline | 1.0488 |
| RMSE, SVD | 0.9320 |
| Precision@10 (liked = rating >= 4) | 0.1215 |

SVD cuts the rating error by about 11% compared with always predicting the average rating (1.0488 to 0.9320). Precision@10 of 0.12 means about 1 in 8 recommended movies is one the user later rated 4 or higher. This is normal for a top-10 list over about 9,000 movies, where most of the catalogue is unseen by each user.

![Movies like this](Screenshot/movies_like_this.png)

![User recommendations](Screenshot/user_recs.png)

(Fill in after running on the real data.)

## Run it
```bash
pip install -r requirements.txt
python src/download_data.py
python src/evaluate.py
streamlit run app.py
```
No internet? `python src/make_sample_data.py` creates a synthetic stand-in for testing only.

## Project structure
```
app.py                  Streamlit app
src/recommender.py      content-based, item-item CF, SVD
src/evaluate.py         RMSE and Precision@K
src/download_data.py    fetches MovieLens
reports/                metrics
data/                   dataset (not committed)
```

## Possible improvements
- Time-based train/test split, cold-start handling for new users and movies.
- Add tags/year features to the content model.
- Tune the number of SVD factors and the CF/content blend.

## Tech
Python, pandas, NumPy, SciPy, scikit-learn, Streamlit.
