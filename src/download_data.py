"""Download the MovieLens small dataset (100k ratings) into data/.

Usage: python src/download_data.py
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
DATA = Path(__file__).resolve().parent.parent / "data"

DATA.mkdir(exist_ok=True)
print("Downloading", URL)
with urllib.request.urlopen(URL, timeout=60) as r:
    payload = r.read()
with zipfile.ZipFile(io.BytesIO(payload)) as z:
    for name in ("movies.csv", "ratings.csv"):
        member = f"ml-latest-small/{name}"
        (DATA / name).write_bytes(z.read(member))
print("Saved movies.csv and ratings.csv to", DATA)
