"""Streamlit app: similar movies and personalised recommendations.

Run: streamlit run app.py   (after python src/download_data.py)
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from recommender import Recommender, load_data  # noqa: E402

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")
st.title("🎬 Movie Recommendation System")


@st.cache_resource
def get_model():
    movies, ratings = load_data()
    return Recommender(movies, ratings)


try:
    rec = get_model()
except FileNotFoundError:
    st.error("Data not found. Run `python src/download_data.py` first.")
    st.stop()

tab1, tab2 = st.tabs(["Movies like this", "Recommend for a user"])

with tab1:
    title = st.selectbox("Pick a movie", sorted(rec.title_to_idx))
    alpha = st.slider("Weight: collaborative filtering vs genre similarity", 0.0, 1.0, 0.5)
    n = st.slider("How many results", 5, 20, 10, key="n1")
    st.dataframe(rec.similar_movies(title, n, alpha), use_container_width=True, hide_index=True)

with tab2:
    user_id = st.selectbox("Pick a user ID", rec.user_ids.tolist())
    n2 = st.slider("How many results", 5, 20, 10, key="n2")
    c1, c2 = st.columns(2)
    c1.subheader("Top rated by this user")
    c1.dataframe(rec.user_history(user_id), use_container_width=True, hide_index=True)
    c2.subheader("Recommended for them")
    c2.dataframe(rec.recommend_for_user(user_id, n2), use_container_width=True, hide_index=True)
