import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from recommender import (
    load_data,
    build_content_similarity,
    content_based_recommendations,
    collaborative_recommendations,
    hybrid_recommendations,
    get_movie_genres,
    get_user_stats,
    GENRES
)

st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 CineMatch — Hybrid Movie Recommendation Engine")
st.caption("Combining collaborative filtering + content-based filtering · MovieLens 100K dataset")

# ── Load data (cached so it only runs once) ────────────────────────────────────
@st.cache_data
def get_data():
    ratings, movies = load_data()
    content_sim     = build_content_similarity(movies)
    return ratings, movies, content_sim

with st.spinner("Loading MovieLens dataset..."):
    ratings, movies, content_sim = get_data()

# ── Sidebar controls ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Settings")

    mode = st.radio(
        "Recommendation mode",
        ["Hybrid (recommended)", "Content-based only", "Collaborative only"],
        index=0
    )

    st.divider()
    st.subheader("Hybrid weight")
    cf_weight = st.slider(
        "Collaborative ← → Content-based",
        min_value=0.0, max_value=1.0, value=0.5, step=0.1,
        help="0 = pure content-based, 1 = pure collaborative"
    )
    st.caption(f"CF weight: {cf_weight:.0%} · CB weight: {1-cf_weight:.0%}")

    st.divider()
    n_recs = st.slider("Number of recommendations", 5, 20, 10)

    st.divider()
    st.subheader("Dataset stats")
    col1, col2 = st.columns(2)
    col1.metric("Movies", f"{len(movies):,}")
    col2.metric("Users", f"{ratings['user_id'].nunique():,}")
    col1.metric("Ratings", f"{len(ratings):,}")
    col2.metric("Avg rating", f"{ratings['rating'].mean():.1f} / 5")

# ── Main tabs ──────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["Get Recommendations", "Explore Dataset", "How it works"])

# ── TAB 1: Get Recommendations ─────────────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("1. Pick a movie you like")
        movie_search = st.text_input("Search movie title", placeholder="e.g. Toy Story")

        if movie_search:
            matches = movies[movies["title"].str.contains(movie_search, case=False, na=False)]
            if matches.empty:
                st.warning("No movies found. Try a different title.")
            else:
                movie_options = matches["title"].tolist()
                selected_movie = st.selectbox("Select a movie", movie_options)
                genres = get_movie_genres(selected_movie, movies)
                if genres:
                    st.write("Genres:", " · ".join(genres))

    with col_right:
        st.subheader("2. Enter your user ID")
        user_id = st.number_input(
            "User ID (1–943)",
            min_value=1, max_value=943, value=1, step=1
        )
        stats = get_user_stats(user_id, ratings, movies)
        if stats:
            st.write(f"Ratings given: **{stats['total_ratings']}** · Avg: **{stats['avg_rating']}/5**")
            with st.expander("Your top-rated movies"):
                for title, rating in stats["top_movies"]:
                    st.write(f"⭐ {rating}/5 — {title}")

    st.divider()

    if st.button("Get recommendations", use_container_width=True, type="primary"):
        if not movie_search or 'selected_movie' not in dir():
            st.warning("Please search and select a movie first.")
        else:
            with st.spinner("Finding the best movies for you..."):

                if mode == "Content-based only":
                    results = content_based_recommendations(
                        selected_movie, movies, content_sim, n=n_recs
                    )
                    score_col = "content_score"

                elif mode == "Collaborative only":
                    results = collaborative_recommendations(
                        user_id, ratings, movies, n=n_recs
                    )
                    score_col = "cf_score"

                else:
                    results = hybrid_recommendations(
                        user_id, selected_movie, ratings, movies,
                        content_sim, cf_weight=cf_weight, n=n_recs
                    )
                    score_col = "hybrid_score"
                    # rename score column to generic "score" right away
                    results = results.rename(columns={score_col: "score"})
                    score_col = "score"

            if results.empty:
                st.error("No recommendations found. Try a different movie or user ID.")
            else:
                st.subheader(f"Top {len(results)} recommendations for you")

                # bar chart of scores
                fig = px.bar(
                    results.head(10),
                    x=score_col, y="title",
                    orientation="h",
                    color=score_col,
                    color_continuous_scale="Blues",
                    labels={"title": "", score_col: "Score"},
                    height=400
                )
                fig.update_layout(
                    yaxis=dict(autorange="reversed"),
                    showlegend=False,
                    coloraxis_showscale=False,
                    margin=dict(l=0, r=0, t=20, b=0)
                )
                st.plotly_chart(fig, use_container_width=True)

                # results table
                display_cols = ["title", score_col]
                if "source" in results.columns:
                    display_cols.append("source")

                st.dataframe(
                    results[display_cols].rename(columns={
                        score_col: "score",
                        "title": "Movie",
                        "source": "Source"
                    }),
                    use_container_width=True,
                    hide_index=True
                )

                # source breakdown pie chart (hybrid mode)
                if "source" in results.columns:
                    source_counts = results["source"].value_counts().reset_index()
                    source_counts.columns = ["source", "count"]
                    fig2 = px.pie(
                        source_counts, names="source", values="count",
                        title="Recommendation source breakdown",
                        color_discrete_sequence=["#378ADD","#1D9E75","#7F77DD"]
                    )
                    fig2.update_layout(margin=dict(t=40, b=0))
                    st.plotly_chart(fig2, use_container_width=True)

# ── TAB 2: Explore Dataset ─────────────────────────────────────────────────────
with tab2:
    st.subheader("Rating distribution")
    rating_counts = ratings["rating"].value_counts().sort_index().reset_index()
    rating_counts.columns = ["rating", "count"]
    fig3 = px.bar(
        rating_counts, x="rating", y="count",
        color="count", color_continuous_scale="Blues",
        labels={"rating": "Rating (1-5)", "count": "Number of ratings"}
    )
    fig3.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig3, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Most rated movies")
        top_rated = (
            ratings.groupby("movie_id")
            .agg(num_ratings=("rating","count"), avg_rating=("rating","mean"))
            .reset_index()
            .merge(movies[["movie_id","title"]], on="movie_id")
            .sort_values("num_ratings", ascending=False)
            .head(10)
        )
        fig4 = px.bar(
            top_rated, x="num_ratings", y="title",
            orientation="h",
            labels={"num_ratings": "Number of ratings", "title": ""},
            color="avg_rating", color_continuous_scale="Greens"
        )
        fig4.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=0))
        st.plotly_chart(fig4, use_container_width=True)

    with col2:
        st.subheader("Genre distribution")
        genre_counts = movies[GENRES].sum().sort_values(ascending=False).reset_index()
        genre_counts.columns = ["genre", "count"]
        fig5 = px.bar(
            genre_counts, x="count", y="genre",
            orientation="h",
            color="count", color_continuous_scale="Purples",
            labels={"count": "Number of movies", "genre": ""}
        )
        fig5.update_layout(
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False,
            margin=dict(l=0)
        )
        st.plotly_chart(fig5, use_container_width=True)

# ── TAB 3: How it works ────────────────────────────────────────────────────────
with tab3:
    st.subheader("How the hybrid recommendation engine works")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("#### Content-based filtering")
        st.markdown("""
Each movie is represented as a vector of genre flags.
Cosine similarity finds movies closest in genre-space to the one you picked.

**Pros:** Works for new users, explainable  
**Cons:** Recommends similar genres only (filter bubble)
        """)
    with c2:
        st.markdown("#### Collaborative filtering")
        st.markdown("""
Finds users similar to you using cosine similarity on rating patterns.
Predicts your rating for unseen movies using weighted average of similar users' ratings.

**Pros:** Discovers surprising recommendations  
**Cons:** Cold start problem for new users
        """)
    with c3:
        st.markdown("#### Hybrid")
        st.markdown("""
Combines both scores using a tunable weight:

`score = CF_weight × CF_score + (1-CF_weight) × CB_score`

Use the sidebar slider to control the balance. Default is 50/50.
        """)

    st.divider()
    st.markdown("#### Algorithms used")
    st.markdown("""
- **Cosine similarity** (sklearn) — measures angle between vectors, range 0-1
- **User-based collaborative filtering** — weighted average rating from similar users
- **TF-IDF genre matrix** — binary genre vectors normalised before similarity
- **Score normalisation** — both scores scaled to 0-1 before combining so neither dominates
    """)