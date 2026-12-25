"""
MovieMate – Personalized Movie Recommendation System
Streamlit Web Application
"""

from __future__ import annotations

import html
from typing import Optional

import pandas as pd
import streamlit as st

from pages_extra import (
    render_model_evaluation_page,
    render_visualization_results_page,
)
from recommender import MovieRecommender

# ----------------------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="MovieMate | Personalized Movie Recommendations",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = [
    "Home",
    "Collaborative Filtering",
    "Content-Based Filtering",
    "Hybrid Recommendation",
    "Model Evaluation",
    "Visualization Results",
]


# ----------------------------------------------------------------------
# Cached Engine Loader
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading MovieLens dataset and building ML models...")
def load_recommender() -> MovieRecommender:
    return MovieRecommender(movies_path="data/movie.csv", ratings_path="data/rating.csv")


# ----------------------------------------------------------------------
# Styling (Netflix-Inspired Dark Navy & Red Theme)
# ----------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --bg-primary: #0B0D14;
            --bg-secondary: #121726;
            --bg-card: #161C2E;
            --accent-red: #E50914;
            --accent-red-hover: #FF1F2A;
            --text-primary: #F5F7FA;
            --text-muted: #9BA3B8;
            --border-subtle: rgba(255, 255, 255, 0.08);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
        }

        .stApp {
            background: radial-gradient(circle at top right, #1B1020 0%, #0B0D14 45%, #07090F 100%);
        }

        /* Hide default Streamlit header/footer clutter while keeping sidebar toggle */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1320px;
        }

        /* Top Navbar */
        .mm-navbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 1rem;
            padding: 0.9rem 1.4rem;
            background: rgba(18, 23, 38, 0.88);
            backdrop-filter: blur(12px);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
        }
        .mm-brand {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .mm-logo-badge {
            background: linear-gradient(135deg, #E50914, #B20710);
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.1rem;
            padding: 0.35rem 0.65rem;
            border-radius: 8px;
            letter-spacing: 0.5px;
            box-shadow: 0 4px 14px rgba(229, 9, 20, 0.45);
        }
        .mm-brand-title {
            font-size: 1.35rem;
            font-weight: 800;
            letter-spacing: -0.3px;
            color: #FFFFFF;
        }
        .mm-brand-sub {
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-left: 0.25rem;
        }

        /* Hero Banner */
        .mm-hero {
            background: linear-gradient(120deg, rgba(229, 9, 20, 0.16) 0%, rgba(20, 24, 36, 0.95) 55%, rgba(11, 13, 20, 0.98) 100%);
            border: 1px solid rgba(229, 9, 20, 0.28);
            border-radius: 16px;
            padding: 2rem 2rem;
            margin-bottom: 1.75rem;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.45);
        }
        .mm-hero h1 {
            margin: 0 0 0.5rem 0;
            font-size: clamp(1.5rem, 3vw, 2.3rem);
            font-weight: 800;
            color: #FFFFFF;
        }
        .mm-hero p {
            margin: 0;
            color: #CBD2E0;
            font-size: 1rem;
            line-height: 1.6;
            max-width: 780px;
        }

        /* Metric Pills */
        .mm-stat-card {
            background: var(--bg-secondary);
            border: 1px solid var(--border-subtle);
            border-radius: 12px;
            padding: 1rem 1.2rem;
            text-align: center;
        }
        .mm-stat-val {
            font-size: 1.55rem;
            font-weight: 800;
            color: #FFFFFF;
        }
        .mm-stat-lbl {
            font-size: 0.8rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.6px;
            margin-top: 0.2rem;
        }

        /* Responsive Movie Grid */
        .mm-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
            gap: 1.25rem;
            margin-top: 1rem;
            margin-bottom: 1.5rem;
        }

        /* Movie Card */
        .mm-card {
            background: var(--bg-card);
            border: 1px solid var(--border-subtle);
            border-radius: 14px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
            box-shadow: 0 8px 22px rgba(0, 0, 0, 0.35);
            height: 100%;
        }
        .mm-card:hover {
            transform: translateY(-6px) scale(1.015);
            border-color: rgba(229, 9, 20, 0.75);
            box-shadow: 0 16px 34px rgba(229, 9, 20, 0.22);
        }

        /* Stylized Poster */
        .mm-poster {
            position: relative;
            height: 175px;
            padding: 1rem;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            overflow: hidden;
        }
        .mm-poster::after {
            content: "";
            position: absolute;
            inset: 0;
            background: linear-gradient(180deg, rgba(11,13,20,0.12) 0%, rgba(11,13,20,0.85) 100%);
            pointer-events: none;
        }
        .mm-poster-top {
            position: relative;
            z-index: 2;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .mm-year-badge {
            background: rgba(11, 13, 20, 0.75);
            border: 1px solid rgba(255, 255, 255, 0.18);
            color: #E2E8F0;
            font-size: 0.72rem;
            font-weight: 600;
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
        }
        .mm-rating-badge {
            background: rgba(229, 9, 20, 0.92);
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 700;
            padding: 0.22rem 0.58rem;
            border-radius: 999px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.4);
        }
        .mm-poster-title {
            position: relative;
            z-index: 2;
            font-size: 1.02rem;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.28;
            text-shadow: 0 2px 8px rgba(0, 0, 0, 0.85);
            display: -webkit-box;
            -webkit-line-clamp: 3;
            -webkit-box-orient: vertical;
            overflow: hidden;
        }

        /* Card Body */
        .mm-card-body {
            padding: 0.9rem 1rem 1rem 1rem;
            display: flex;
            flex-direction: column;
            gap: 0.55rem;
            flex: 1;
        }
        .mm-genres {
            display: flex;
            flex-wrap: wrap;
            gap: 0.35rem;
        }
        .mm-genre-tag {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.09);
            color: #CBD5E1;
            font-size: 0.7rem;
            font-weight: 500;
            padding: 0.16rem 0.48rem;
            border-radius: 6px;
        }
        .mm-meta-row {
            margin-top: auto;
            padding-top: 0.45rem;
            border-top: 1px solid rgba(255, 255, 255, 0.07);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.78rem;
            color: var(--text-muted);
        }
        .mm-score-pill {
            background: rgba(229, 9, 20, 0.16);
            border: 1px solid rgba(229, 9, 20, 0.45);
            color: #FF6B74;
            font-weight: 700;
            font-size: 0.75rem;
            padding: 0.18rem 0.5rem;
            border-radius: 6px;
        }

        /* Section Header */
        .mm-section-title {
            font-size: 1.3rem;
            font-weight: 700;
            color: #FFFFFF;
            margin: 1.2rem 0 0.25rem 0;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }
        .mm-section-bar {
            width: 4px;
            height: 20px;
            background: var(--accent-red);
            border-radius: 4px;
            display: inline-block;
        }

        /* Buttons */
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
            transition: all 0.2s ease;
        }
        div.stButton > button[kind="primary"] {
            background-color: var(--accent-red);
            border-color: var(--accent-red);
            color: #FFFFFF;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: var(--accent-red-hover);
            border-color: var(--accent-red-hover);
            box-shadow: 0 4px 16px rgba(229, 9, 20, 0.4);
        }

        /* Mobile tweaks */
        @media (max-width: 640px) {
            .mm-grid {
                grid-template-columns: repeat(auto-fill, minmax(160px, 1fr));
                gap: 0.85rem;
            }
            .mm-hero {
                padding: 1.25rem;
            }
            .mm-poster {
                height: 150px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------------------------------------------------
# Poster & Card Rendering Helpers
# ----------------------------------------------------------------------
GENRE_GRADIENTS = {
    "Action": ("#991B1B", "#1E1B4B"),
    "Adventure": ("#B45309", "#1E293B"),
    "Animation": ("#7C3AED", "#1E1B4B"),
    "Children": ("#0284C7", "#1E293B"),
    "Comedy": ("#D97706", "#31102F"),
    "Crime": ("#374151", "#111827"),
    "Documentary": ("#0F766E", "#0F172A"),
    "Drama": ("#1D4ED8", "#0F172A"),
    "Fantasy": ("#6D28D9", "#172554"),
    "Horror": ("#7F1D1D", "#09090B"),
    "Mystery": ("#4338CA", "#0F172A"),
    "Romance": ("#BE185D", "#1E1B4B"),
    "Sci-Fi": ("#0369A1", "#090D16"),
    "Thriller": ("#9F1239", "#0F172A"),
    "War": ("#4D7C0F", "#1C1917"),
    "Western": ("#92400E", "#1C1917"),
}


def _poster_gradient(genres_str: str) -> str:
    primary_genre = str(genres_str).split("|")[0].strip()
    c1, c2 = GENRE_GRADIENTS.get(primary_genre, ("#B91C1C", "#111827"))
    return f"linear-gradient(135deg, {c1} 0%, {c2} 100%)"


def render_movie_grid(df: pd.DataFrame, score_mode: Optional[str] = None) -> None:
    """
    Render a responsive grid of Netflix-style movie cards.
    score_mode: None | 'cf' | 'content' | 'hybrid' | 'user_rating'
    """
    if df is None or df.empty:
        return

    cards_html = ['<div class="mm-grid">']
    for _, row in df.iterrows():
        raw_title = str(row.get("title", "Untitled"))
        title = html.escape(raw_title)
        genres_str = str(row.get("genres", "(no genres listed)"))
        year_val = row.get("year")
        year_txt = str(int(year_val)) if pd.notna(year_val) else "Movie"

        avg_rating = float(row.get("avg_rating", 0.0))
        rating_count = int(row.get("rating_count", 0))
        gradient = _poster_gradient(genres_str)

        genres_list = [g.strip() for g in genres_str.split("|") if g.strip()][:3]
        genre_tags = "".join(
            f'<span class="mm-genre-tag">{html.escape(g)}</span>'
            for g in genres_list
        )

        # Optional algorithm-specific score badge
        extra_badge = f"<span>{rating_count:,} ratings</span>"
        if score_mode == "cf" and "predicted_rating" in row:
            pred = float(row["predicted_rating"])
            extra_badge = f'<span class="mm-score-pill">Pred: ★ {pred:.2f}</span>'
        elif score_mode == "content" and "similarity_score" in row:
            sim_pct = float(row["similarity_score"]) * 100
            extra_badge = f'<span class="mm-score-pill">Match: {sim_pct:.1f}%</span>'
        elif score_mode == "hybrid" and "hybrid_score" in row:
            hyb_pct = float(row["hybrid_score"]) * 100
            cf_pct = float(row.get("cf_score", 0.0)) * 100
            cb_pct = float(row.get("content_score", 0.0)) * 100
            extra_badge = (
                f'<span class="mm-score-pill" title="CF: {cf_pct:.0f}% | Content: {cb_pct:.0f}%">'
                f"Hybrid: {hyb_pct:.1f}%</span>"
            )
        elif score_mode == "user_rating" and "rating" in row:
            ur = float(row["rating"])
            extra_badge = f'<span class="mm-score-pill">Your Rating: ★ {ur:.1f}</span>'

        card = (
            '<div class="mm-card">'
            f'  <div class="mm-poster" style="background: {gradient};">'
            '    <div class="mm-poster-top">'
            f'      <span class="mm-year-badge">{html.escape(year_txt)}</span>'
            f'      <span class="mm-rating-badge">★ {avg_rating:.1f}</span>'
            "    </div>"
            f'    <div class="mm-poster-title">{title}</div>'
            "  </div>"
            '  <div class="mm-card-body">'
            f'    <div class="mm-genres">{genre_tags}</div>'
            '    <div class="mm-meta-row">'
            f"      <span>Avg ★ {avg_rating:.2f}</span>"
            f"      {extra_badge}"
            "    </div>"
            "  </div>"
            "</div>"
        )
        cards_html.append(card)

    cards_html.append("</div>")
    st.markdown("\n".join(cards_html), unsafe_allow_html=True)


# ----------------------------------------------------------------------
# Navigation Bar
# ----------------------------------------------------------------------
def render_navigation() -> str:
    if "current_page" not in st.session_state:
        st.session_state.current_page = "Home"

    # Brand header
    st.markdown(
        """
        <div class="mm-navbar">
            <div class="mm-brand">
                <span class="mm-logo-badge">MM</span>
                <span class="mm-brand-title">MovieMate</span>
                <span class="mm-brand-sub">Personalized Movie Recommender</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top horizontal navigation buttons
    nav_cols = st.columns(len(PAGES))
    for col, page_name in zip(nav_cols, PAGES):
        is_active = st.session_state.current_page == page_name
        with col:
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state.current_page = page_name
                st.rerun()

    # Synced sidebar navigation
    with st.sidebar:
        st.markdown("### 🎬 MovieMate Navigation")
        selected = st.radio(
            "Go to",
            PAGES,
            index=PAGES.index(st.session_state.current_page),
            label_visibility="collapsed",
        )
        if selected != st.session_state.current_page:
            st.session_state.current_page = selected
            st.rerun()
        st.divider()
        st.caption("B.Tech 2nd Year • Foundation of Data Science")

    return st.session_state.current_page


# ----------------------------------------------------------------------
# Pages
# ----------------------------------------------------------------------
def render_home_page(rec: MovieRecommender) -> None:
    stats = rec.get_dataset_summary()
    st.markdown(
        """
        <div class="mm-hero">
            <h1>Welcome to MovieMate 🎬</h1>
            <p>
                Discover your next favorite film with machine-learning-powered recommendations.
                Explore trending classics, search the MovieLens catalog, or switch to
                <strong>Collaborative</strong>, <strong>Content-Based</strong>, or <strong>Hybrid</strong> filtering.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Dataset KPIs
    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (f"{stats['total_movies']:,}", "Movies"),
        (f"{stats['total_ratings']:,}", "User Ratings"),
        (f"{stats['total_users']:,}", "Active Users"),
        (f"★ {stats['avg_rating']:.2f}", "Average Rating"),
    ]
    for col, (val, lbl) in zip([c1, c2, c3, c4], kpis):
        with col:
            st.markdown(
                f'<div class="mm-stat-card"><div class="mm-stat-val">{val}</div>'
                f'<div class="mm-stat-lbl">{lbl}</div></div>',
                unsafe_allow_html=True,
            )

    # Search Section
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Search Movies by Title</div>',
        unsafe_allow_html=True,
    )
    genres = ["All Genres"] + rec.get_all_genres()

    with st.form("home_search_form", clear_on_submit=False):
        s_col1, s_col2, s_col3 = st.columns([3, 1.5, 1])
        with s_col1:
            search_query = st.text_input(
                "Movie Title",
                placeholder="Search e.g. Toy Story, Matrix, Inception, Godfather...",
                label_visibility="collapsed",
            )
        with s_col2:
            selected_genre = st.selectbox(
                "Genre", genres, label_visibility="collapsed"
            )
        with s_col3:
            search_submitted = st.form_submit_button(
                "Search", type="primary", use_container_width=True
            )

    if search_submitted or search_query.strip():
        result = rec.search_movies(search_query, genre=selected_genre, limit=16)
        if result.success:
            st.success(result.message)
            render_movie_grid(result.recommendations)
        else:
            st.warning(result.message)

    # Popular Movies Section
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Popular Movies</div>',
        unsafe_allow_html=True,
    )
    p_col1, p_col2 = st.columns([2, 1])
    with p_col1:
        pop_genre = st.selectbox("Filter Popular Movies by Genre", genres, key="pop_genre")
    with p_col2:
        pop_count = st.slider("Number of Movies", min_value=4, max_value=24, value=12, step=4)

    popular_df = rec.get_popular_movies(top_n=pop_count, genre=pop_genre)
    if popular_df.empty:
        st.info("No popular movies available for the selected filter.")
    else:
        render_movie_grid(popular_df)


def render_collaborative_page(rec: MovieRecommender) -> None:
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Collaborative Filtering (User-Based)</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Finds users with similar rating patterns using **mean-centered Cosine Similarity** "
        "and predicts ratings for movies you haven't watched yet."
    )

    user_ids = rec.get_available_user_ids()
    min_u, max_u = min(user_ids), max(user_ids)

    col1, col2, col3 = st.columns([1.4, 1.4, 1.2])
    with col1:
        user_id_input = st.number_input(
            f"Enter User ID ({min_u} – {max_u})",
            min_value=1,
            max_value=999999,
            value=1,
            step=1,
            help="Enter any integer User ID. Invalid IDs are handled with a clear message.",
        )
    with col2:
        top_n = st.slider("Recommendations to Show", 4, 20, 8, step=2, key="cf_top_n")
    with col3:
        n_neighbors = st.slider("Similar Users (K)", 5, 50, 25, step=5, key="cf_k")

    if st.button("Get Collaborative Recommendations", type="primary"):
        st.session_state["cf_run_user"] = int(user_id_input)

    target_user = int(st.session_state.get("cf_run_user", user_id_input))

    result = rec.recommend_collaborative(
        user_id=target_user, top_n=top_n, n_neighbors=n_neighbors
    )

    if not result.success:
        st.error(result.message)
        return

    st.success(result.message)
    render_movie_grid(result.recommendations, score_mode="cf")

    # Show user's top rated movies for context
    with st.expander(f"View User {target_user}'s Top-Rated Movies (History)", expanded=False):
        history_df = rec.get_user_top_movies(target_user, top_n=8)
        if history_df.empty:
            st.info("No rating history available for this user.")
        else:
            render_movie_grid(history_df, score_mode="user_rating")


def render_content_based_page(rec: MovieRecommender) -> None:
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Content-Based Filtering (TF-IDF + Cosine Similarity)</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Select any movie to discover similar films based on **TF-IDF vectorization** "
        "of movie titles and genres combined with **Cosine Similarity**."
    )

    movie_titles = rec.get_movie_titles()
    col1, col2 = st.columns([3, 1])
    with col1:
        selected_movie = st.selectbox(
            "Select a Movie",
            options=movie_titles,
            index=0,
            help="Start typing inside the box to search for any movie title.",
        )
    with col2:
        top_n = st.slider("Similar Movies", 4, 20, 8, step=2, key="cb_top_n")

    if st.button("Find Similar Movies", type="primary"):
        st.session_state["cb_selected_movie"] = selected_movie

    target_movie = st.session_state.get("cb_selected_movie", selected_movie)
    result = rec.recommend_content_based(movie_title=target_movie, top_n=top_n)

    if not result.success:
        st.warning(result.message)
    else:
        st.success(result.message)
        render_movie_grid(result.recommendations, score_mode="content")


def render_hybrid_page(rec: MovieRecommender) -> None:
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Hybrid Recommendation Engine</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Combines **Collaborative Filtering** (user behavior) and **Content-Based Filtering** "
        "(movie metadata) into a unified weighted hybrid score."
    )

    user_ids = rec.get_available_user_ids()
    min_u, max_u = min(user_ids), max(user_ids)
    movie_options = ["Auto (User's Top-Rated Movies)"] + rec.get_movie_titles()

    c1, c2 = st.columns([1.2, 2.2])
    with c1:
        user_id_input = st.number_input(
            f"Enter User ID ({min_u} – {max_u})",
            min_value=1,
            max_value=999999,
            value=1,
            step=1,
            key="hyb_user_id",
        )
    with c2:
        seed_movie = st.selectbox(
            "Reference Movie (Optional)",
            options=movie_options,
            index=0,
            help="Use Auto to build content similarity from the user's top-rated movies, or pick a specific movie.",
        )

    c3, c4 = st.columns([2, 1])
    with c3:
        cf_weight = st.slider(
            "Collaborative Filtering Weight (vs. Content-Based)",
            min_value=0.0,
            max_value=1.0,
            value=0.6,
            step=0.1,
        )
    with c4:
        top_n = st.slider("Recommendations", 4, 20, 8, step=2, key="hyb_top_n")

    if st.button("Generate Hybrid Recommendations", type="primary"):
        st.session_state["hyb_trigger"] = True

    result = rec.recommend_hybrid(
        user_id=int(user_id_input),
        seed_movie_title=seed_movie,
        top_n=top_n,
        cf_weight=cf_weight,
    )

    if not result.success:
        st.error(result.message)
        return

    st.success(result.message)
    render_movie_grid(result.recommendations, score_mode="hybrid")

    # Score breakdown table
    with st.expander("View Detailed Recommendation Score Breakdown", expanded=False):
        display_cols = [
            "title",
            "genres",
            "avg_rating",
            "cf_score",
            "content_score",
            "hybrid_score",
        ]
        st.dataframe(
            result.recommendations[display_cols].rename(
                columns={
                    "title": "Movie Title",
                    "genres": "Genres",
                    "avg_rating": "Avg Rating",
                    "cf_score": "CF Score (0-1)",
                    "content_score": "Content Score (0-1)",
                    "hybrid_score": "Hybrid Score (0-1)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_about_page(rec: MovieRecommender) -> None:
    stats = rec.get_dataset_summary()
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>About MovieMate</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        #### 1. Project Introduction
        **MovieMate** is a personalized movie recommendation web application developed as a
        **B.Tech 2nd-Year Foundation of Data Science** academic project. It uses real machine learning
        techniques on the MovieLens dataset (**{stats['total_movies']:,} movies**, **{stats['total_ratings']:,} ratings**,
        and **{stats['total_users']:,} users**) to help users discover relevant films.

        #### 2. Problem Statement
        With thousands of movies available across streaming platforms, users often experience
        choice overload when searching for something to watch. Basic keyword search cannot capture
        personal taste or hidden similarity across genres and viewing histories.

        #### 3. Objectives
        - Clean, preprocess, and analyze movie metadata (`movie.csv`) and user rating logs (`rating.csv`).
        - Implement **User-Based Collaborative Filtering** using mean-centered user-item matrices and Cosine Similarity.
        - Implement **Content-Based Filtering** using **TF-IDF Vectorization** and **Cosine Similarity** on movie titles and genres.
        - Build a **Hybrid Recommendation Engine** that blends both models and exposes transparent recommendation scores.
        - Deliver an intuitive, responsive, Netflix-inspired web interface using **Streamlit**.

        #### 4. Methodology
        1. **Data Preprocessing:** Handle missing values, validate rating bounds (`0.5`–`5.0`), extract release years, and compute Bayesian weighted popularity scores.
        2. **Collaborative Filtering:** Construct a user-item rating matrix, subtract each user's mean rating to account for rating bias, identify top-$K$ nearest neighbors via Cosine Similarity, and predict ratings for unseen movies.
        3. **Content-Based Filtering:** Combine cleaned movie titles and pipe-separated genres into text documents, transform them with `TfidfVectorizer` (unigrams & bigrams), and rank candidates by Cosine Similarity.
        4. **Hybrid Model:** Normalize Collaborative and Content-Based scores to `[0, 1]` and compute a weighted combination:
           `Hybrid Score = α × CF Score + (1 − α) × Content Score`.

        #### 5. Technologies Used
        - **Python** — Core programming language
        - **Pandas & NumPy** — Data cleaning, aggregation, and matrix operations
        - **Scikit-learn** — `TfidfVectorizer` and `cosine_similarity`
        - **Streamlit** — Interactive, responsive web interface
        - **MovieLens CSV Datasets** — `movie.csv` and `rating.csv`

        #### 6. Conclusion
        MovieMate demonstrates how combining collaborative user behavior with content-level
        metadata overcomes the limitations of single-method recommenders, producing accurate,
        explainable, and personalized movie recommendations in real time.
        """
    )


# ----------------------------------------------------------------------
# Main Entrypoint
# ----------------------------------------------------------------------
def main() -> None:
    inject_custom_css()

    try:
        recommender = load_recommender()
    except Exception as exc:
        st.error(f"Failed to initialize MovieMate recommendation engine: {exc}")
        st.stop()

    current_page = render_navigation()

    if current_page == "Home":
        render_home_page(recommender)
    elif current_page == "Collaborative Filtering":
        render_collaborative_page(recommender)
    elif current_page == "Content-Based Filtering":
        render_content_based_page(recommender)
    elif current_page == "Hybrid Recommendation":
        render_hybrid_page(recommender)
    elif current_page == "Model Evaluation":
        render_model_evaluation_page(recommender)
    elif current_page == "Visualization Results":
        render_visualization_results_page(recommender)


if __name__ == "__main__":
    main()
