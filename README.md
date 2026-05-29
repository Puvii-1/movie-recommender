# CineMatch — Hybrid Movie Recommendation Engine

A hybrid recommendation system combining collaborative filtering
and content-based filtering on the MovieLens 100K dataset.

## Features

- Content-based filtering using genre cosine similarity
- User-based collaborative filtering using rating patterns
- Hybrid mode with tunable CF/CB weight slider
- Interactive Streamlit dashboard with Plotly charts

## Dataset

Download MovieLens 100K from https://grouplens.org/datasets/movielens/100k/
Unzip and place the `ml-100k` folder in the project root.

## How to run

1. Clone this repo
2. pip install -r requirements.txt
3. Download dataset (see above)
4. streamlit run app.py

## Tech stack

Python · Pandas · NumPy · Scikit-learn · Scipy · Plotly · Streamlit
