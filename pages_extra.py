"""
MovieMate Extra Pages
---------------------
Implements:
1. Model Evaluation Page (RMSE, Precision@K, Recall@K across CF, Content-Based, Hybrid)
2. Visualization Results Page (Dataset distributions & recommendation score charts)
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from evaluation import evaluate_models
from recommender import MovieRecommender

# Netflix-inspired chart palette
RED_ACCENT = "#E50914"
AMBER_ACCENT = "#F59E0B"
BLUE_ACCENT = "#38BDF8"
CARD_BG = "#121726"
TEXT_COLOR = "#E2E8F0"
GRID_COLOR = "rgba(255,255,255,0.08)"


def _style_chart(chart: alt.Chart, height: int = 340) -> alt.Chart:
    """Apply consistent dark Netflix-inspired styling to Altair charts."""
    return (
        chart.properties(height=height, background="transparent")
        .configure_axis(
            labelColor=TEXT_COLOR,
            titleColor="#FFFFFF",
            gridColor=GRID_COLOR,
            domainColor=GRID_COLOR,
            labelFontSize=11,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor=TEXT_COLOR,
            titleColor="#FFFFFF",
            orient="top",
        )
        .configure_title(
            color="#FFFFFF",
            fontSize=15,
            anchor="start",
            subtitleColor="#9BA3B8",
        )
        .configure_view(strokeWidth=0)
    )


@st.cache_data(show_spinner="Running 80/20 hold-out evaluation across all 3 models...")
def _cached_evaluate(
    _rec: MovieRecommender, k: int, max_users: int, cf_weight: float
) -> dict:
    return evaluate_models(
        _rec,
        k=k,
        max_users=max_users,
        min_user_ratings=20,
        relevance_threshold=3.5,
        cf_weight=cf_weight,
        seed=42,
    )


# ----------------------------------------------------------------------
# 1. Model Evaluation Page
# ----------------------------------------------------------------------
def render_model_evaluation_page(rec: MovieRecommender) -> None:
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Model Evaluation</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Real quantitative evaluation computed directly on the MovieLens dataset using an "
        "**80/20 per-user hold-out split** (ratings ≥ 3.5 treated as relevant)."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        k_val = st.selectbox("Top-K Cutoff (K)", [5, 10, 15, 20], index=1, key="eval_k")
    with c2:
        max_users = st.selectbox(
            "Sampled Active Users", [25, 40, 60], index=1, key="eval_users"
        )
    with c3:
        cf_weight = st.slider(
            "Hybrid CF Weight (α)", 0.2, 0.8, 0.6, step=0.1, key="eval_cf_w"
        )

    eval_result = _cached_evaluate(rec, k=k_val, max_users=max_users, cf_weight=cf_weight)
    summary_df: pd.DataFrame = eval_result["summary_df"]
    cfg = eval_result["config"]

    st.caption(
        f"Evaluated on **{cfg['evaluated_users']}** active users "
        f"(≥ {cfg['min_user_ratings']} ratings each) • Relevance threshold: ★ {cfg['relevance_threshold']}"
    )

    # Metric Cards per Model
    st.markdown("#### Evaluation Metrics Summary")
    cols = st.columns(3)
    prec_col = f"Precision@{k_val}"
    rec_col = f"Recall@{k_val}"

    for col, (_, row) in zip(cols, summary_df.iterrows()):
        with col:
            st.markdown(
                f"""
                <div class="mm-stat-card" style="text-align:left; border-top: 3px solid {RED_ACCENT};">
                    <div style="font-size:1.05rem; font-weight:700; color:#FFFFFF; margin-bottom:0.65rem;">
                        {row['Model']}
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.35rem;">
                        <span style="color:#9BA3B8;">RMSE</span>
                        <span style="font-weight:700; color:#FFFFFF;">{row['RMSE']:.4f}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between; margin-bottom:0.35rem;">
                        <span style="color:#9BA3B8;">{prec_col}</span>
                        <span style="font-weight:700; color:{AMBER_ACCENT};">{row[prec_col]:.4f}</span>
                    </div>
                    <div style="display:flex; justify-content:space-between;">
                        <span style="color:#9BA3B8;">{rec_col}</span>
                        <span style="font-weight:700; color:{BLUE_ACCENT};">{row[rec_col]:.4f}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("")

    # Charts: RMSE and Precision@K / Recall@K
    ch_col1, ch_col2 = st.columns(2)

    with ch_col1:
        rmse_chart = (
            alt.Chart(summary_df)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
            .encode(
                x=alt.X("Model:N", title="Recommendation Model", sort=None),
                y=alt.Y("RMSE:Q", title="RMSE (Lower is Better)"),
                color=alt.Color(
                    "Model:N",
                    scale=alt.Scale(
                        domain=[
                            "Collaborative Filtering",
                            "Content-Based Filtering",
                            "Hybrid Recommendation",
                        ],
                        range=[BLUE_ACCENT, AMBER_ACCENT, RED_ACCENT],
                    ),
                    legend=alt.Legend(title="Model"),
                ),
                tooltip=["Model", "RMSE", "Test Predictions"],
            )
            .properties(title="RMSE Comparison Across Models")
        )
        st.altair_chart(_style_chart(rmse_chart, height=340), use_container_width=True)

    with ch_col2:
        pr_long = summary_df.melt(
            id_vars=["Model"],
            value_vars=[prec_col, rec_col],
            var_name="Metric",
            value_name="Score",
        )
        pr_chart = (
            alt.Chart(pr_long)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Model:N", title="Recommendation Model", sort=None),
                y=alt.Y("Score:Q", title="Score (Higher is Better)"),
                xOffset="Metric:N",
                color=alt.Color(
                    "Metric:N",
                    scale=alt.Scale(
                        domain=[prec_col, rec_col],
                        range=[RED_ACCENT, BLUE_ACCENT],
                    ),
                    legend=alt.Legend(title="Ranking Metric"),
                ),
                tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".4f")],
            )
            .properties(title=f"Precision@{k_val} & Recall@{k_val} Comparison")
        )
        st.altair_chart(_style_chart(pr_chart, height=340), use_container_width=True)

    # Exact Metrics Table
    with st.expander("View Exact Calculated Evaluation Table", expanded=True):
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # Metric Explanations
    st.markdown("#### Understanding the Evaluation Metrics")
    e1, e2, e3 = st.columns(3)
    with e1:
        st.info(
            "**RMSE (Root Mean Square Error)**\n\n"
            "Measures the average magnitude of rating prediction error on held-out test ratings. "
            "**Lower RMSE** indicates more accurate rating predictions."
        )
    with e2:
        st.info(
            f"**Precision@{k_val}**\n\n"
            f"Fraction of the top-{k_val} recommended unseen movies that the user actually rated "
            "favorably (≥ 3.5 ★) in the held-out test set. **Higher is better.**"
        )
    with e3:
        st.info(
            f"**Recall@{k_val}**\n\n"
            f"Fraction of all relevant held-out movies (≥ 3.5 ★) that appear inside the top-{k_val} "
            "recommendations. **Higher is better.**"
        )


# ----------------------------------------------------------------------
# 2. Visualization Results Page
# ----------------------------------------------------------------------
def render_visualization_results_page(rec: MovieRecommender) -> None:
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Visualization Results</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Interactive data visualizations of the MovieLens dataset and live recommendation "
        "scores across Collaborative Filtering, Content-Based Filtering, and Hybrid models."
    )

    # ------------------------------------------------------------------
    # Row 1: Rating Distribution Histogram & Top 10 Most Popular Movies
    # ------------------------------------------------------------------
    v_col1, v_col2 = st.columns(2)

    with v_col1:
        rating_dist = (
            rec.ratings["rating"]
            .value_counts()
            .sort_index()
            .reset_index()
        )
        rating_dist.columns = ["Rating", "Count"]
        rating_dist["Rating"] = rating_dist["Rating"].astype(str)

        hist_chart = (
            alt.Chart(rating_dist)
            .mark_bar(
                color=RED_ACCENT,
                cornerRadiusTopLeft=5,
                cornerRadiusTopRight=5,
            )
            .encode(
                x=alt.X("Rating:O", title="Star Rating (0.5 – 5.0)"),
                y=alt.Y("Count:Q", title="Number of Ratings"),
                tooltip=["Rating", alt.Tooltip("Count:Q", format=",")],
            )
            .properties(title="Movie Rating Distribution (Histogram)")
        )
        st.altair_chart(_style_chart(hist_chart, height=340), use_container_width=True)
        st.caption(
            "Shows how all 100,836 user ratings are distributed across rating values. "
            "Whole-star ratings (3.0, 4.0, 5.0) appear more frequently than half-star ratings."
        )

    with v_col2:
        top_popular = (
            rec.movie_stats.sort_values(by="rating_count", ascending=False)
            .head(10)
            .copy()
        )
        top_popular["short_title"] = top_popular["title"].str.slice(0, 30)

        pop_chart = (
            alt.Chart(top_popular)
            .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
            .encode(
                y=alt.Y("short_title:N", sort="-x", title="Movie Title"),
                x=alt.X("rating_count:Q", title="Total Rating Count"),
                color=alt.Color(
                    "avg_rating:Q",
                    scale=alt.Scale(scheme="reds"),
                    legend=alt.Legend(title="Avg Rating"),
                ),
                tooltip=[
                    "title",
                    alt.Tooltip("rating_count:Q", title="Ratings", format=","),
                    alt.Tooltip("avg_rating:Q", title="Avg Rating", format=".2f"),
                ],
            )
            .properties(title="Top 10 Most Popular Movies (by Rating Count)")
        )
        st.altair_chart(_style_chart(pop_chart, height=340), use_container_width=True)
        st.caption(
            "Ranks the 10 most frequently rated movies in the dataset. Darker red bars indicate "
            "higher average user ratings."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Row 2: Top Rated Movies & Average Movie Ratings Visualization
    # ------------------------------------------------------------------
    v_col3, v_col4 = st.columns(2)

    with v_col3:
        top_rated = (
            rec.movie_stats[rec.movie_stats["rating_count"] >= 50]
            .sort_values(by=["avg_rating", "rating_count"], ascending=[False, False])
            .head(10)
            .copy()
        )
        top_rated["short_title"] = top_rated["title"].str.slice(0, 30)

        rated_chart = (
            alt.Chart(top_rated)
            .mark_bar(
                color=AMBER_ACCENT,
                cornerRadiusTopRight=5,
                cornerRadiusBottomRight=5,
            )
            .encode(
                y=alt.Y("short_title:N", sort="-x", title="Movie Title"),
                x=alt.X(
                    "avg_rating:Q",
                    title="Average Rating (★)",
                    scale=alt.Scale(domain=[3.5, 5.0]),
                ),
                tooltip=[
                    "title",
                    alt.Tooltip("avg_rating:Q", title="Avg Rating", format=".2f"),
                    alt.Tooltip("rating_count:Q", title="Ratings", format=","),
                ],
            )
            .properties(title="Top 10 Highest Rated Movies (Min. 50 Ratings)")
        )
        st.altair_chart(_style_chart(rated_chart, height=340), use_container_width=True)
        st.caption(
            "Displays the highest-rated movies with at least 50 user ratings to avoid small-sample bias."
        )

    with v_col4:
        # Average movie ratings by primary genre
        genre_df = rec.movie_stats[rec.movie_stats["rating_count"] > 0].copy()
        genre_df["primary_genre"] = (
            genre_df["genres"].str.split("|").str[0].str.strip()
        )
        genre_df = genre_df[genre_df["primary_genre"] != "(no genres listed)"]
        genre_avg = (
            genre_df.groupby("primary_genre", as_index=False)["avg_rating"]
            .mean()
            .sort_values(by="avg_rating", ascending=False)
            .head(12)
        )

        avg_chart = (
            alt.Chart(genre_avg)
            .mark_bar(
                color=BLUE_ACCENT,
                cornerRadiusTopRight=5,
                cornerRadiusBottomRight=5,
            )
            .encode(
                y=alt.Y("primary_genre:N", sort="-x", title="Primary Genre"),
                x=alt.X(
                    "avg_rating:Q",
                    title="Mean Movie Rating (★)",
                    scale=alt.Scale(domain=[2.5, 4.0]),
                ),
                tooltip=[
                    alt.Tooltip("primary_genre:N", title="Genre"),
                    alt.Tooltip("avg_rating:Q", title="Avg Rating", format=".2f"),
                ],
            )
            .properties(title="Average Movie Ratings by Primary Genre")
        )
        st.altair_chart(_style_chart(avg_chart, height=340), use_container_width=True)
        st.caption(
            "Compares mean movie ratings across major genres, highlighting how genres like Film-Noir "
            "and Documentary tend to receive higher average scores."
        )

    st.divider()

    # ------------------------------------------------------------------
    # Row 3: Live Recommendation Score Comparison (CF, Content, Hybrid)
    # ------------------------------------------------------------------
    st.markdown(
        '<div class="mm-section-title"><span class="mm-section-bar"></span>Recommendation Score Comparison</div>',
        unsafe_allow_html=True,
    )
    user_ids = rec.get_available_user_ids()
    movie_titles = rec.get_movie_titles()

    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        vis_user = st.number_input(
            "User ID for CF & Hybrid Charts",
            min_value=min(user_ids),
            max_value=max(user_ids),
            value=1,
            step=1,
            key="vis_user",
        )
    with ctrl2:
        vis_movie = st.selectbox(
            "Reference Movie for Content-Based Chart",
            options=movie_titles,
            index=0,
            key="vis_movie",
        )

    cf_res = rec.recommend_collaborative(user_id=int(vis_user), top_n=8)
    cb_res = rec.recommend_content_based(movie_title=vis_movie, top_n=8)
    hyb_res = rec.recommend_hybrid(user_id=int(vis_user), top_n=8, cf_weight=0.6)

    # Side-by-side CF and Content-Based charts
    r_col1, r_col2 = st.columns(2)
    with r_col1:
        if cf_res.success:
            cf_df = cf_res.recommendations.copy()
            cf_df["short_title"] = cf_df["title"].str.slice(0, 28)
            cf_chart = (
                alt.Chart(cf_df)
                .mark_bar(color=BLUE_ACCENT, cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    y=alt.Y("short_title:N", sort="-x", title="Recommended Movie"),
                    x=alt.X("cf_score:Q", title="Normalized CF Score (0 – 1)", scale=alt.Scale(domain=[0, 1])),
                    tooltip=[
                        "title",
                        alt.Tooltip("predicted_rating:Q", title="Predicted ★", format=".2f"),
                        alt.Tooltip("cf_score:Q", title="CF Score", format=".3f"),
                    ],
                )
                .properties(title=f"Collaborative Filtering Results (User {int(vis_user)})")
            )
            st.altair_chart(_style_chart(cf_chart, height=320), use_container_width=True)
            st.caption(
                f"Top Collaborative Filtering recommendations for User {int(vis_user)} ranked by predicted rating."
            )
        else:
            st.warning(cf_res.message)

    with r_col2:
        if cb_res.success:
            cb_df = cb_res.recommendations.copy()
            cb_df["short_title"] = cb_df["title"].str.slice(0, 28)
            cb_chart = (
                alt.Chart(cb_df)
                .mark_bar(color=AMBER_ACCENT, cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                .encode(
                    y=alt.Y("short_title:N", sort="-x", title="Similar Movie"),
                    x=alt.X("similarity_score:Q", title="Cosine Similarity (0 – 1)", scale=alt.Scale(domain=[0, 1])),
                    tooltip=[
                        "title",
                        "genres",
                        alt.Tooltip("similarity_score:Q", title="Similarity", format=".3f"),
                    ],
                )
                .properties(title=f"Content-Based Filtering Results ({vis_movie[:22]}...)")
            )
            st.altair_chart(_style_chart(cb_chart, height=320), use_container_width=True)
            st.caption(
                f"Top TF-IDF + Cosine Similarity matches for '{vis_movie}'."
            )
        else:
            st.warning(cb_res.message)

    # Full-width Hybrid Recommendation Results & Score Comparison
    r_col3, r_col4 = st.columns(2)
    with r_col3:
        if hyb_res.success:
            hyb_df = hyb_res.recommendations.copy()
            hyb_df["short_title"] = hyb_df["title"].str.slice(0, 28)
            hyb_long = hyb_df.melt(
                id_vars=["short_title", "title"],
                value_vars=["cf_score", "content_score", "hybrid_score"],
                var_name="Score Type",
                value_name="Score",
            )
            hyb_long["Score Type"] = hyb_long["Score Type"].map(
                {
                    "cf_score": "CF Score",
                    "content_score": "Content Score",
                    "hybrid_score": "Hybrid Score",
                }
            )
            hyb_chart = (
                alt.Chart(hyb_long)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                .encode(
                    y=alt.Y("short_title:N", sort="-x", title="Recommended Movie"),
                    x=alt.X("Score:Q", title="Normalized Score (0 – 1)", scale=alt.Scale(domain=[0, 1])),
                    yOffset="Score Type:N",
                    color=alt.Color(
                        "Score Type:N",
                        scale=alt.Scale(
                            domain=["CF Score", "Content Score", "Hybrid Score"],
                            range=[BLUE_ACCENT, AMBER_ACCENT, RED_ACCENT],
                        ),
                        legend=alt.Legend(title="Component"),
                    ),
                    tooltip=["title", "Score Type", alt.Tooltip("Score:Q", format=".3f")],
                )
                .properties(title=f"Hybrid Recommendation Results (User {int(vis_user)})")
            )
            st.altair_chart(_style_chart(hyb_chart, height=360), use_container_width=True)
            st.caption(
                "Compares CF Score, Content Score, and final Hybrid Score for each top Hybrid recommendation."
            )
        else:
            st.warning(hyb_res.message)

    with r_col4:
        # Mean top-N recommendation score comparison across the 3 engines
        comp_rows = []
        if cf_res.success:
            comp_rows.append(
                {
                    "Model": "Collaborative Filtering",
                    "Mean Top-8 Score": round(float(cf_res.recommendations["cf_score"].mean()), 4),
                }
            )
        if cb_res.success:
            comp_rows.append(
                {
                    "Model": "Content-Based Filtering",
                    "Mean Top-8 Score": round(
                        float(cb_res.recommendations["similarity_score"].mean()), 4
                    ),
                }
            )
        if hyb_res.success:
            comp_rows.append(
                {
                    "Model": "Hybrid Recommendation",
                    "Mean Top-8 Score": round(
                        float(hyb_res.recommendations["hybrid_score"].mean()), 4
                    ),
                }
            )
        if comp_rows:
            comp_df = pd.DataFrame(comp_rows)
            comp_chart = (
                alt.Chart(comp_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=52)
                .encode(
                    x=alt.X("Model:N", title="Recommendation Engine", sort=None),
                    y=alt.Y("Mean Top-8 Score:Q", title="Mean Normalized Score (0 – 1)", scale=alt.Scale(domain=[0, 1])),
                    color=alt.Color(
                        "Model:N",
                        scale=alt.Scale(
                            domain=[
                                "Collaborative Filtering",
                                "Content-Based Filtering",
                                "Hybrid Recommendation",
                            ],
                            range=[BLUE_ACCENT, AMBER_ACCENT, RED_ACCENT],
                        ),
                        legend=alt.Legend(title="Engine"),
                    ),
                    tooltip=["Model", alt.Tooltip("Mean Top-8 Score:Q", format=".4f")],
                )
                .properties(title="Overall Recommendation Score Comparison")
            )
            st.altair_chart(_style_chart(comp_chart, height=360), use_container_width=True)
            st.caption(
                "Compares the average normalized recommendation confidence score of the top-8 results "
                "produced by each filtering approach."
            )
