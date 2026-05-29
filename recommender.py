import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

DATA_PATH = "./ml-100k"

GENRES = [
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime",
    "Documentary","Drama","Fantasy","Film-Noir","Horror","Musical","Mystery",
    "Romance","Sci-Fi","Thriller","War","Western"
]

# ── Load data ──────────────────────────────────────────────────────────────────

def load_data():
    ratings = pd.read_csv(
        f"{DATA_PATH}/u.data", sep="\t",
        names=["user_id","movie_id","rating","timestamp"]
    )
    movies = pd.read_csv(
        f"{DATA_PATH}/u.item", sep="|", encoding="latin-1",
        names=["movie_id","title","release_date","video_date","imdb_url"] + GENRES
    )
    movies = movies[["movie_id","title"] + GENRES]
    return ratings, movies


# ── Content-based filtering ───────────────────────────────────────────────────
# Recommend movies similar to a given movie based on genre features

def build_content_similarity(movies: pd.DataFrame) -> np.ndarray:
    genre_matrix = movies[GENRES].values.astype(float)
    similarity = cosine_similarity(genre_matrix)
    return similarity


def content_based_recommendations(
    movie_title: str,
    movies: pd.DataFrame,
    content_sim: np.ndarray,
    n: int = 10
) -> pd.DataFrame:
    # find the index of the chosen movie
    matches = movies[movies["title"].str.contains(movie_title, case=False, na=False)]
    if matches.empty:
        return pd.DataFrame()

    idx = matches.index[0]
    sim_scores = list(enumerate(content_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:n]

    movie_indices = [s[0] for s in sim_scores]
    scores       = [round(s[1], 3) for s in sim_scores]

    result = movies.iloc[movie_indices][["movie_id","title"]].copy()
    result["content_score"] = scores
    return result.reset_index(drop=True)


# ── Collaborative filtering ───────────────────────────────────────────────────
# Recommend movies that users similar to the input user also liked

def build_user_item_matrix(ratings: pd.DataFrame):
    matrix = ratings.pivot_table(
        index="user_id", columns="movie_id", values="rating"
    ).fillna(0)
    return matrix


def collaborative_recommendations(
    user_id: int,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    n: int = 10
) -> pd.DataFrame:
    user_item = build_user_item_matrix(ratings)

    if user_id not in user_item.index:
        return pd.DataFrame()

    sparse_matrix = csr_matrix(user_item.values)
    user_sim      = cosine_similarity(sparse_matrix)
    user_sim_df   = pd.DataFrame(user_sim, index=user_item.index, columns=user_item.index)

    # find top 20 similar users
    sim_users = user_sim_df[user_id].sort_values(ascending=False)[1:21]

    # movies the target user hasn't rated
    rated_by_user    = set(ratings[ratings["user_id"] == user_id]["movie_id"])
    all_movies       = set(ratings["movie_id"].unique())
    unrated_movies   = list(all_movies - rated_by_user)

    # weighted average rating from similar users
    scores = {}
    for movie_id in unrated_movies:
        movie_ratings = ratings[
            (ratings["movie_id"] == movie_id) &
            (ratings["user_id"].isin(sim_users.index))
        ]
        if movie_ratings.empty:
            continue
        weighted_sum = sum(
            row["rating"] * sim_users.get(row["user_id"], 0)
            for _, row in movie_ratings.iterrows()
        )
        sim_sum = sum(
            sim_users.get(uid, 0)
            for uid in movie_ratings["user_id"]
        )
        if sim_sum > 0:
            scores[movie_id] = round(weighted_sum / sim_sum, 3)

    top_movies = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:n]
    if not top_movies:
        return pd.DataFrame()

    result = pd.DataFrame(top_movies, columns=["movie_id","cf_score"])
    result = result.merge(movies[["movie_id","title"]], on="movie_id")
    return result[["movie_id","title","cf_score"]].reset_index(drop=True)


# ── Hybrid recommendations ────────────────────────────────────────────────────
# Combine content + collaborative scores with a tunable weight

def hybrid_recommendations(
    user_id: int,
    movie_title: str,
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    content_sim: np.ndarray,
    cf_weight: float = 0.5,
    n: int = 10
) -> pd.DataFrame:
    cb = content_based_recommendations(movie_title, movies, content_sim, n=50)
    cf = collaborative_recommendations(user_id, ratings, movies, n=50)

    if cb.empty and cf.empty:
        return pd.DataFrame()

    # merge both recommendation lists
    if cb.empty:
        merged = cf.rename(columns={"cf_score": "score"})
        merged["source"] = "Collaborative"
        return merged.head(n)

    if cf.empty:
        merged = cb.rename(columns={"content_score": "score"})
        merged["source"] = "Content-based"
        return merged.head(n)

    merged = cb.merge(cf, on=["movie_id","title"], how="outer").fillna(0)

    # normalise both scores to 0-1 range before combining
    if merged["content_score"].max() > 0:
        merged["content_score"] /= merged["content_score"].max()
    if merged["cf_score"].max() > 0:
        merged["cf_score"] /= merged["cf_score"].max()

    cb_weight = 1 - cf_weight
    merged["hybrid_score"] = (
        cb_weight * merged["content_score"] +
        cf_weight  * merged["cf_score"]
    ).round(3)

    # label the dominant source for each recommendation
    def source_label(row):
        if row["content_score"] > 0 and row["cf_score"] > 0:
            return "Hybrid"
        elif row["content_score"] > 0:
            return "Content-based"
        else:
            return "Collaborative"

    merged["source"] = merged.apply(source_label, axis=1)
    merged = merged.sort_values("hybrid_score", ascending=False).head(n)
    return merged[["movie_id","title","hybrid_score","content_score","cf_score","source"]].reset_index(drop=True)


# ── Helper: get genres of a movie ─────────────────────────────────────────────

def get_movie_genres(movie_title: str, movies: pd.DataFrame) -> list:
    matches = movies[movies["title"].str.contains(movie_title, case=False, na=False)]
    if matches.empty:
        return []
    row = matches.iloc[0]
    return [g for g in GENRES if row[g] == 1]


# ── Helper: get user stats ────────────────────────────────────────────────────

def get_user_stats(user_id: int, ratings: pd.DataFrame, movies: pd.DataFrame) -> dict:
    user_ratings = ratings[ratings["user_id"] == user_id]
    if user_ratings.empty:
        return {}
    top_movies = (
        user_ratings.sort_values("rating", ascending=False)
        .head(5)
        .merge(movies[["movie_id","title"]], on="movie_id")
    )
    return {
        "total_ratings": len(user_ratings),
        "avg_rating": round(user_ratings["rating"].mean(), 2),
        "top_movies": top_movies[["title","rating"]].values.tolist()
    }