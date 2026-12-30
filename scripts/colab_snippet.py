"""Load the Aesthetics recsys dataset from Google Drive in Colab.

After mounting, files appear under:
  /content/drive/MyDrive/Aesthetics recsys/dataset/

Kion tables are in dataset/kion/. Built Kinopoisk outputs of the first
batch are in dataset/kinopoisk/. To resume the collectors on a local
machine, download the folder and run scripts/restore_caches.py --full
instead of this snippet.
"""
from google.colab import drive
import pandas as pd

drive.mount("/content/drive")

ROOT = "/content/drive/MyDrive/Aesthetics recsys/dataset"

interactions = pd.read_parquet(f"{ROOT}/kion/interactions.parquet")
items = pd.read_parquet(f"{ROOT}/kion/items.parquet")
users = pd.read_parquet(f"{ROOT}/kion/users.parquet")
item_matching_key = pd.read_parquet(f"{ROOT}/kion/item_matching_key.parquet")
worklist = pd.read_csv(f"{ROOT}/kion/worklist.csv")

reviews_full = pd.read_parquet(f"{ROOT}/kinopoisk/reviews_full.parquet")
matches = pd.read_parquet(f"{ROOT}/kinopoisk/matches.parquet")
texts_sample = pd.read_parquet(f"{ROOT}/kinopoisk/texts_sample.parquet")
author_pairs = pd.read_parquet(f"{ROOT}/kinopoisk/author_pairs.parquet")
