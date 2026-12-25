"""
MovieMate Recommendation Engine
-------------------------------
Implements data loading/cleaning, popularity ranking, User-Based Collaborative
Filtering, Content-Based Filtering (TF-IDF + Cosine Similarity), and Hybrid
Recommendations using Pandas, NumPy, and Scikit-learn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RecommendationResult:
    """Container for recommendation outputs and status messages."""

    recommendations: pd.DataFrame
    message: str = ""
    success: bool = True


class MovieRecommender:
    """Core recommendation engine for MovieMate."""

    def __init__(
        self,
        movies_path: str | Path = "data/movie.csv",
        ratings_path: str | Path = "data/rating.csv",
    ) -> None:
        self.movies_path = self._resolve_path(movies_path, fallback="movie.csv")
        self.ratings_path = self._resolve_path(ratings_path, fallback="rating.csv")

        self.movies: pd.DataFrame = pd.DataFrame()
        self.ratings: pd.DataFrame = pd.DataFrame()
        self.movie_stats: pd.DataFrame = pd.DataFrame()

        # Collaborative filtering structures
        self.user_ids: np.ndarray = np.array([])
        self.movie_ids: np.ndarray = np.array([])
        self.user_id_to_idx: dict[int, int] = {}
        self.movie_id_to_idx: dict[int, int] = {}
        self.user_item_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.user_centered_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self.user_means: np.ndarray = np.array([], dtype=np.float32)

        # Content-based filtering structures
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None
        self.movie_idx_by_id: dict[int, int] = {}

        self._load_and_prepare_data()

    @staticmethod
    def _resolve_path(primary: str | Path, fallback: str) -> Path:
        """Resolve relative dataset paths with a root-directory fallback."""
        primary_path = Path(primary)
        if primary_path.exists():
            return primary_path
        fallback_path = Path(fallback)
        if fallback_path.exists():
            return fallback_path
        return primary_path

    def _load_and_prepare_data(self) -> None:
        """Load CSV datasets, handle missing/invalid values, and build ML matrices."""
        if not self.movies_path.exists():
            raise FileNotFoundError(
                f"Movies dataset not found at '{self.movies_path}'."
            )
        if not self.ratings_path.exists():
            raise FileNotFoundError(
                f"Ratings dataset not found at '{self.ratings_path}'."
            )

        movies_df = pd.read_csv(self.movies_path)
        ratings_df = pd.read_csv(self.ratings_path)

        # Validate required columns
        required_movie_cols = {"movieId", "title", "genres"}
        required_rating_cols = {"userId", "movieId", "rating"}
        if not required_movie_cols.issubset(movies_df.columns):
            raise ValueError(
                f"movie.csv must contain columns: {sorted(required_movie_cols)}"
            )
        if not required_rating_cols.issubset(ratings_df.columns):
            raise ValueError(
                f"rating.csv must contain columns: {sorted(required_rating_cols)}"
            )

        # Clean movies dataframe
        movies_df = movies_df.dropna(subset=["movieId", "title"]).copy()
        movies_df["movieId"] = pd.to_numeric(movies_df["movieId"], errors="coerce")
        movies_df = movies_df.dropna(subset=["movieId"])
        movies_df["movieId"] = movies_df["movieId"].astype(int)
        movies_df["title"] = movies_df["title"].astype(str).str.strip()
        movies_df["genres"] = (
            movies_df["genres"]
            .fillna("(no genres listed)")
            .astype(str)
            .str.strip()
            .replace("", "(no genres listed)")
        )
        movies_df = movies_df.drop_duplicates(subset=["movieId"]).reset_index(
            drop=True
        )
        movies_df["year"] = movies_df["title"].apply(self._extract_year)
        movies_df["clean_title"] = movies_df["title"].apply(self._strip_year)

        # Clean ratings dataframe
        ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"]).copy()
        ratings_df["userId"] = pd.to_numeric(ratings_df["userId"], errors="coerce")
        ratings_df["movieId"] = pd.to_numeric(ratings_df["movieId"], errors="coerce")
        ratings_df["rating"] = pd.to_numeric(ratings_df["rating"], errors="coerce")
        ratings_df = ratings_df.dropna(subset=["userId", "movieId", "rating"])
        ratings_df["userId"] = ratings_df["userId"].astype(int)
        ratings_df["movieId"] = ratings_df["movieId"].astype(int)
        ratings_df["rating"] = ratings_df["rating"].astype(np.float32)

        # Keep valid rating range and known movies
        ratings_df = ratings_df[
            (ratings_df["rating"] >= 0.5)
            & (ratings_df["rating"] <= 5.0)
            & (ratings_df["movieId"].isin(movies_df["movieId"]))
        ]
        ratings_df = ratings_df.drop_duplicates(
            subset=["userId", "movieId"], keep="last"
        ).reset_index(drop=True)

        self.movies = movies_df
        self.ratings = ratings_df

        self._build_movie_stats()
        self._build_collaborative_structures()
        self._build_content_structures()

    @staticmethod
    def _extract_year(title: str) -> Optional[int]:
        """Extract 4-digit release year from MovieLens title format."""
        match = re.search(r"\((\d{4})\)\s*$", title)
        return int(match.group(1)) if match else None

    @staticmethod
    def _strip_year(title: str) -> str:
        """Remove trailing release year for cleaner TF-IDF tokenization."""
        return re.sub(r"\s*\(\d{4}\)\s*$", "", title).strip()

    def _build_movie_stats(self) -> None:
        """Compute average rating, rating count, and Bayesian weighted score."""
        agg = (
            self.ratings.groupby("movieId")["rating"]
            .agg(rating_count="count", avg_rating="mean")
            .reset_index()
        )
        merged = self.movies.merge(agg, on="movieId", how="left")
        merged["rating_count"] = merged["rating_count"].fillna(0).astype(int)
        merged["avg_rating"] = merged["avg_rating"].fillna(0.0).astype(float)

        global_mean = float(self.ratings["rating"].mean()) if len(self.ratings) else 3.5
        min_votes = max(20, int(merged["rating_count"].quantile(0.75)))

        v = merged["rating_count"]
        r = merged["avg_rating"]
        merged["weighted_rating"] = np.where(
            v > 0,
            (v / (v + min_votes)) * r + (min_votes / (v + min_votes)) * global_mean,
            0.0,
        )
        self.movie_stats = merged

    def _build_collaborative_structures(self) -> None:
        """Construct user-item rating matrix and mean-centered matrix for CF."""
        self.user_ids = np.sort(self.ratings["userId"].unique())
        self.movie_ids = self.movies["movieId"].to_numpy(dtype=int)

        self.user_id_to_idx = {uid: idx for idx, uid in enumerate(self.user_ids)}
        self.movie_id_to_idx = {mid: idx for idx, mid in enumerate(self.movie_ids)}

        n_users = len(self.user_ids)
        n_movies = len(self.movie_ids)

        matrix = np.zeros((n_users, n_movies), dtype=np.float32)
        u_indices = self.ratings["userId"].map(self.user_id_to_idx).to_numpy()
        m_indices = self.ratings["movieId"].map(self.movie_id_to_idx).to_numpy()
        matrix[u_indices, m_indices] = self.ratings["rating"].to_numpy(dtype=np.float32)

        self.user_item_matrix = matrix

        # Mean-center only over rated entries (non-zero) per user
        rated_mask = matrix > 0
        rating_counts = rated_mask.sum(axis=1)
        rating_sums = matrix.sum(axis=1)
        user_means = np.divide(
            rating_sums,
            rating_counts,
            out=np.full(n_users, 3.5, dtype=np.float32),
            where=rating_counts > 0,
        )
        self.user_means = user_means

        centered = np.zeros_like(matrix, dtype=np.float32)
        centered[rated_mask] = (
            matrix - user_means[:, np.newaxis]
        )[rated_mask]
        self.user_centered_matrix = centered

    def _build_content_structures(self) -> None:
        """Fit TF-IDF vectorizer on movie titles and genres."""
        genres_clean = (
            self.movies["genres"]
            .str.replace("|", " ", regex=False)
            .str.replace("(no genres listed)", "", regex=False)
            .str.replace("-", "", regex=False)
        )
        # Repeat genres to give genre alignment strong weight alongside title tokens
        corpus = (
            self.movies["clean_title"] + " " + genres_clean + " " + genres_clean
        ).str.strip()

        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(corpus)
        self.movie_idx_by_id = {
            mid: idx for idx, mid in enumerate(self.movies["movieId"].tolist())
        }

    # ------------------------------------------------------------------
    # Public Helpers & Metadata
    # ------------------------------------------------------------------

    def get_dataset_summary(self) -> dict[str, int | float]:
        """Return summary statistics for UI metrics and About page."""
        return {
            "total_movies": int(len(self.movies)),
            "total_ratings": int(len(self.ratings)),
            "total_users": int(len(self.user_ids)),
            "avg_rating": round(float(self.ratings["rating"].mean()), 2)
            if len(self.ratings)
            else 0.0,
        }

    def get_all_genres(self) -> list[str]:
        """Return sorted list of unique genres in the dataset."""
        genres_set: set[str] = set()
        for g_str in self.movies["genres"]:
            for g in str(g_str).split("|"):
                g_clean = g.strip()
                if g_clean and g_clean != "(no genres listed)":
                    genres_set.add(g_clean)
        return sorted(genres_set)

    def get_available_user_ids(self) -> list[int]:
        """Return sorted list of valid user IDs."""
        return [int(uid) for uid in self.user_ids]

    def get_movie_titles(self) -> list[str]:
        """Return list of movie titles sorted by popularity for dropdowns."""
        ordered = self.movie_stats.sort_values(
            by=["rating_count", "avg_rating"], ascending=[False, False]
        )
        return ordered["title"].tolist()

    def get_user_top_movies(self, user_id: int, top_n: int = 5) -> pd.DataFrame:
        """Return a user's highest-rated movies."""
        if user_id not in self.user_id_to_idx:
            return pd.DataFrame()
        user_ratings = self.ratings[self.ratings["userId"] == user_id]
        merged = user_ratings.merge(self.movie_stats, on="movieId", how="inner")
        return (
            merged.sort_values(by=["rating", "rating_count"], ascending=[False, False])
            .head(top_n)
            .reset_index(drop=True)
        )

    # ------------------------------------------------------------------
    # 1. Popularity & Search
    # ------------------------------------------------------------------

    def get_popular_movies(
        self, top_n: int = 12, genre: Optional[str] = None
    ) -> pd.DataFrame:
        """Return top popular movies ranked by Bayesian weighted rating."""
        df = self.movie_stats
        if genre and genre != "All Genres":
            df = df[df["genres"].str.contains(re.escape(genre), case=False, na=False)]
        df = df[df["rating_count"] > 0]
        return (
            df.sort_values(
                by=["weighted_rating", "rating_count"], ascending=[False, False]
            )
            .head(top_n)
            .reset_index(drop=True)
        )

    def search_movies(
        self, query: str, genre: Optional[str] = None, limit: int = 24
    ) -> RecommendationResult:
        """Search movies by title substring and optional genre filter."""
        clean_query = (query or "").strip()
        df = self.movie_stats

        if genre and genre != "All Genres":
            df = df[df["genres"].str.contains(re.escape(genre), case=False, na=False)]

        if clean_query:
            mask = df["title"].str.contains(
                re.escape(clean_query), case=False, na=False
            )
            df = df[mask]

        if df.empty:
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"No movies found matching '{clean_query}'"
                + (f" in genre '{genre}'." if genre and genre != "All Genres" else "."),
                success=False,
            )

        results = (
            df.sort_values(
                by=["rating_count", "weighted_rating"], ascending=[False, False]
            )
            .head(limit)
            .reset_index(drop=True)
        )
        return RecommendationResult(
            recommendations=results,
            message=f"Found {len(df)} matching movie(s) (showing top {len(results)}).",
            success=True,
        )

    # ------------------------------------------------------------------
    # 2. Collaborative Filtering (User-Based)
    # ------------------------------------------------------------------

    def _compute_cf_scores_for_user(
        self, user_id: int, n_neighbors: int = 25
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute predicted ratings and valid-prediction mask for all movies
        for a given user using User-Based Collaborative Filtering.
        """
        u_idx = self.user_id_to_idx[user_id]
        target_vec = self.user_centered_matrix[u_idx : u_idx + 1]

        # Cosine similarity between target user and all users
        sims = cosine_similarity(target_vec, self.user_centered_matrix).ravel()
        sims[u_idx] = -1.0  # exclude self

        # Select top-K neighbors with positive similarity
        positive_indices = np.where(sims > 0)[0]
        if len(positive_indices) == 0:
            return np.zeros(len(self.movie_ids), dtype=np.float32), np.zeros(
                len(self.movie_ids), dtype=bool
            )

        top_k_order = np.argsort(sims[positive_indices])[::-1][:n_neighbors]
        neighbor_indices = positive_indices[top_k_order]
        neighbor_sims = sims[neighbor_indices]

        # Neighbor centered ratings for all movies: shape (K, n_movies)
        neighbor_centered = self.user_centered_matrix[neighbor_indices]
        neighbor_rated = self.user_item_matrix[neighbor_indices] > 0

        weighted_sum = (neighbor_sims[:, np.newaxis] * neighbor_centered).sum(axis=0)
        sim_sum = (
            np.abs(neighbor_sims)[:, np.newaxis] * neighbor_rated
        ).sum(axis=0)
        support_count = neighbor_rated.sum(axis=0)

        valid_mask = (sim_sum > 1e-6) & (support_count >= 2)
        predicted = np.zeros(len(self.movie_ids), dtype=np.float32)
        predicted[valid_mask] = (
            self.user_means[u_idx] + weighted_sum[valid_mask] / sim_sum[valid_mask]
        )
        predicted = np.clip(predicted, 0.5, 5.0)
        return predicted, valid_mask

    def recommend_collaborative(
        self, user_id: int, top_n: int = 10, n_neighbors: int = 25
    ) -> RecommendationResult:
        """Recommend unseen movies for a user via User-Based Collaborative Filtering."""
        if user_id not in self.user_id_to_idx:
            min_u, max_u = int(self.user_ids.min()), int(self.user_ids.max())
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"User ID {user_id} was not found. Please enter a valid User ID between {min_u} and {max_u}.",
                success=False,
            )

        u_idx = self.user_id_to_idx[user_id]
        already_rated = self.user_item_matrix[u_idx] > 0

        predicted_ratings, valid_mask = self._compute_cf_scores_for_user(
            user_id, n_neighbors=n_neighbors
        )
        candidate_mask = valid_mask & (~already_rated)

        if not np.any(candidate_mask):
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"Not enough similar user ratings to generate collaborative recommendations for User {user_id}.",
                success=False,
            )

        candidate_indices = np.where(candidate_mask)[0]
        candidate_scores = predicted_ratings[candidate_indices]

        # Sort by predicted rating, break ties with movie weighted rating
        cand_df = self.movie_stats.iloc[candidate_indices].copy()
        cand_df["predicted_rating"] = np.round(candidate_scores.astype(float), 2)
        cand_df["cf_score"] = np.round(
            ((candidate_scores - 0.5) / 4.5).clip(0.0, 1.0), 3
        )
        cand_df = (
            cand_df.sort_values(
                by=["predicted_rating", "weighted_rating"], ascending=[False, False]
            )
            .head(top_n)
            .reset_index(drop=True)
        )

        return RecommendationResult(
            recommendations=cand_df,
            message=f"Generated {len(cand_df)} personalized recommendations for User {user_id} using {n_neighbors} nearest neighbors.",
            success=True,
        )

    # ------------------------------------------------------------------
    # 3. Content-Based Filtering (TF-IDF + Cosine Similarity)
    # ------------------------------------------------------------------

    def recommend_content_based(
        self, movie_title: str, top_n: int = 10
    ) -> RecommendationResult:
        """Recommend similar movies using TF-IDF vectorization and cosine similarity."""
        if not movie_title or not movie_title.strip():
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message="Please select or enter a movie title.",
                success=False,
            )

        matches = self.movies[
            self.movies["title"].str.lower() == movie_title.strip().lower()
        ]
        if matches.empty:
            matches = self.movies[
                self.movies["title"].str.contains(
                    re.escape(movie_title.strip()), case=False, na=False
                )
            ]

        if matches.empty:
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"Movie '{movie_title}' was not found in the dataset.",
                success=False,
            )

        selected_movie_id = int(matches.iloc[0]["movieId"])
        selected_title = str(matches.iloc[0]["title"])
        target_idx = self.movie_idx_by_id[selected_movie_id]

        sim_scores = cosine_similarity(
            self.tfidf_matrix[target_idx], self.tfidf_matrix
        ).ravel()
        sim_scores[target_idx] = -1.0  # exclude the selected movie itself

        top_indices = np.argsort(sim_scores)[::-1][:top_n]
        top_sims = sim_scores[top_indices]

        valid = top_sims > 0
        if not np.any(valid):
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"No similar movies found for '{selected_title}'.",
                success=False,
            )

        rec_df = self.movie_stats.iloc[top_indices[valid]].copy()
        rec_df["similarity_score"] = np.round(top_sims[valid].astype(float), 3)
        rec_df = rec_df.reset_index(drop=True)

        return RecommendationResult(
            recommendations=rec_df,
            message=f"Showing top {len(rec_df)} movies similar to '{selected_title}'.",
            success=True,
        )

    # ------------------------------------------------------------------
    # 4. Hybrid Recommendation (CF + Content-Based)
    # ------------------------------------------------------------------

    def recommend_hybrid(
        self,
        user_id: int,
        seed_movie_title: Optional[str] = None,
        top_n: int = 10,
        cf_weight: float = 0.6,
    ) -> RecommendationResult:
        """
        Combine Collaborative Filtering and Content-Based Filtering scores.

        If `seed_movie_title` is provided, content similarity is computed against
        that movie. Otherwise, content similarity is aggregated across the user's
        top-3 highest-rated movies weighted by their rating.
        """
        if user_id not in self.user_id_to_idx:
            min_u, max_u = int(self.user_ids.min()), int(self.user_ids.max())
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"User ID {user_id} was not found. Please enter a valid User ID between {min_u} and {max_u}.",
                success=False,
            )

        cf_weight = float(np.clip(cf_weight, 0.0, 1.0))
        content_weight = 1.0 - cf_weight

        u_idx = self.user_id_to_idx[user_id]
        already_rated = self.user_item_matrix[u_idx] > 0

        # 1. Collaborative scores normalized to [0, 1]
        cf_pred, cf_valid = self._compute_cf_scores_for_user(user_id)
        cf_norm = np.zeros(len(self.movie_ids), dtype=np.float32)
        cf_norm[cf_valid] = np.clip((cf_pred[cf_valid] - 0.5) / 4.5, 0.0, 1.0)

        # 2. Content scores normalized to [0, 1]
        seed_indices: list[int] = []
        seed_weights: list[float] = []
        seed_description = ""

        if seed_movie_title and seed_movie_title != "Auto (User's Top-Rated Movies)":
            matches = self.movies[
                self.movies["title"].str.lower() == seed_movie_title.strip().lower()
            ]
            if not matches.empty:
                mid = int(matches.iloc[0]["movieId"])
                seed_indices = [self.movie_idx_by_id[mid]]
                seed_weights = [1.0]
                seed_description = f"and similarity to '{matches.iloc[0]['title']}'"
        else:
            top_user_movies = self.get_user_top_movies(user_id, top_n=3)
            for _, row in top_user_movies.iterrows():
                mid = int(row["movieId"])
                if mid in self.movie_idx_by_id:
                    seed_indices.append(self.movie_idx_by_id[mid])
                    seed_weights.append(float(row["rating"]))
            if seed_indices:
                seed_description = "and content profile from your top-rated movies"

        content_norm = np.zeros(len(self.movie_ids), dtype=np.float32)
        if seed_indices:
            weights_arr = np.array(seed_weights, dtype=np.float32)
            weights_arr /= weights_arr.sum()
            for idx, w in zip(seed_indices, weights_arr):
                sims = cosine_similarity(
                    self.tfidf_matrix[idx], self.tfidf_matrix
                ).ravel()
                content_norm += w * sims.astype(np.float32)

        # Exclude already-rated movies and explicit seed movie
        candidate_mask = (~already_rated) & (cf_valid | (content_norm > 0))
        for idx in seed_indices:
            candidate_mask[idx] = False

        if not np.any(candidate_mask):
            return RecommendationResult(
                recommendations=pd.DataFrame(),
                message=f"No hybrid recommendations could be generated for User {user_id}.",
                success=False,
            )

        hybrid_scores = cf_weight * cf_norm + content_weight * content_norm
        candidate_indices = np.where(candidate_mask)[0]

        cand_df = self.movie_stats.iloc[candidate_indices].copy()
        cand_df["cf_score"] = np.round(cf_norm[candidate_indices].astype(float), 3)
        cand_df["content_score"] = np.round(
            content_norm[candidate_indices].astype(float), 3
        )
        cand_df["hybrid_score"] = np.round(
            hybrid_scores[candidate_indices].astype(float), 3
        )

        cand_df = (
            cand_df.sort_values(
                by=["hybrid_score", "weighted_rating"], ascending=[False, False]
            )
            .head(top_n)
            .reset_index(drop=True)
        )

        return RecommendationResult(
            recommendations=cand_df,
            message=(
                f"Generated {len(cand_df)} hybrid recommendations for User {user_id} "
                f"({int(cf_weight * 100)}% Collaborative + {int(content_weight * 100)}% Content-Based {seed_description})."
            ),
            success=True,
        )
