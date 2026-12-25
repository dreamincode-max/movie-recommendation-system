"""
MovieMate Model Evaluation Module
---------------------------------
Computes real hold-out evaluation metrics (RMSE, Precision@K, Recall@K)
for Collaborative Filtering, Content-Based Filtering, and Hybrid Recommendation
using the existing MovieRecommender matrices and MovieLens dataset.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity

from recommender import MovieRecommender


def evaluate_models(
    rec: MovieRecommender,
    k: int = 10,
    max_users: int = 50,
    min_user_ratings: int = 20,
    relevance_threshold: float = 3.5,
    cf_weight: float = 0.6,
    seed: int = 42,
) -> dict:
    """
    Evaluate Collaborative, Content-Based, and Hybrid recommenders using
    an 80/20 per-user hold-out split on active users.

    Returns a dictionary with:
    - summary_df: DataFrame with Model, RMSE, Precision@K, Recall@K, Evaluated_Users, Test_Ratings
    - per_user_df: Per-user metric breakdown
    - config: Evaluation parameters used
    """
    rng = np.random.default_rng(seed)

    # Identify users with at least `min_user_ratings` ratings
    rating_counts = (rec.user_item_matrix > 0).sum(axis=1)
    eligible_u_indices = np.where(rating_counts >= min_user_ratings)[0]

    if len(eligible_u_indices) == 0:
        raise ValueError("No users meet the minimum rating count for evaluation.")

    if len(eligible_u_indices) > max_users:
        eval_u_indices = np.sort(
            rng.choice(eligible_u_indices, size=max_users, replace=False)
        )
    else:
        eval_u_indices = eligible_u_indices

    # Build a working copy of the user-item matrix with 20% of each eval user's ratings held out
    train_matrix = rec.user_item_matrix.copy()
    test_splits: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for u_idx in eval_u_indices:
        rated_items = np.where(train_matrix[u_idx] > 0)[0]
        n_test = max(4, int(0.2 * len(rated_items)))
        test_items = rng.choice(rated_items, size=n_test, replace=False)
        test_ratings = train_matrix[u_idx, test_items].copy()

        # Zero out held-out test ratings in train_matrix
        train_matrix[u_idx, test_items] = 0.0
        test_splits[int(u_idx)] = (test_items, test_ratings)

    # Recompute mean-centered matrix on train_matrix
    rated_mask = train_matrix > 0
    counts = rated_mask.sum(axis=1)
    sums = train_matrix.sum(axis=1)
    train_means = np.divide(
        sums,
        counts,
        out=np.full(train_matrix.shape[0], 3.5, dtype=np.float32),
        where=counts > 0,
    )
    train_centered = np.zeros_like(train_matrix, dtype=np.float32)
    train_centered[rated_mask] = (train_matrix - train_means[:, np.newaxis])[rated_mask]

    # Accumulators for RMSE (actual vs predicted)
    cf_y_true, cf_y_pred = [], []
    cb_y_true, cb_y_pred = [], []
    hyb_y_true, hyb_y_pred = [], []

    # Accumulators for Precision@K & Recall@K
    per_user_rows = []
    n_movies = train_matrix.shape[1]
    n_neighbors = 25
    content_weight = 1.0 - cf_weight

    for u_idx in eval_u_indices:
        u_idx_int = int(u_idx)
        test_items, test_ratings = test_splits[u_idx_int]
        relevant_test_set = set(
            int(m) for m, r in zip(test_items, test_ratings) if r >= relevance_threshold
        )
        if not relevant_test_set:
            continue

        train_rated_mask = train_matrix[u_idx_int] > 0
        train_rated_items = np.where(train_rated_mask)[0]
        train_rated_ratings = train_matrix[u_idx_int, train_rated_items]

        # 1. Collaborative Filtering predictions for this user
        u_vec = train_centered[u_idx_int : u_idx_int + 1]
        u_sims = cosine_similarity(u_vec, train_centered).ravel()
        u_sims[u_idx_int] = -1.0
        pos_idx = np.where(u_sims > 0)[0]

        cf_pred = np.full(n_movies, train_means[u_idx_int], dtype=np.float32)
        cf_valid = np.zeros(n_movies, dtype=bool)
        if len(pos_idx) > 0:
            top_k_nbrs = pos_idx[np.argsort(u_sims[pos_idx])[::-1][:n_neighbors]]
            nbr_sims = u_sims[top_k_nbrs]
            nbr_centered = train_centered[top_k_nbrs]
            nbr_rated = train_matrix[top_k_nbrs] > 0

            w_sum = (nbr_sims[:, np.newaxis] * nbr_centered).sum(axis=0)
            s_sum = (np.abs(nbr_sims)[:, np.newaxis] * nbr_rated).sum(axis=0)
            sup = nbr_rated.sum(axis=0)

            cf_valid = (s_sum > 1e-6) & (sup >= 2)
            cf_pred[cf_valid] = np.clip(
                train_means[u_idx_int] + w_sum[cf_valid] / s_sum[cf_valid],
                0.5,
                5.0,
            )

        # 2. Content-Based predictions for this user
        # Item-item TF-IDF similarity against user's training-rated items
        train_tfidf = rec.tfidf_matrix[train_rated_items]
        item_sims = cosine_similarity(rec.tfidf_matrix, train_tfidf)  # (n_movies, n_train)

        sim_abs_sum = np.abs(item_sims).sum(axis=1)
        cb_pred = np.full(n_movies, train_means[u_idx_int], dtype=np.float32)
        cb_has_sim = sim_abs_sum > 1e-6
        cb_pred[cb_has_sim] = np.clip(
            (item_sims[cb_has_sim] @ train_rated_ratings) / sim_abs_sum[cb_has_sim],
            0.5,
            5.0,
        )

        # Content ranking score from user's positively rated training items
        pos_train_mask = train_rated_ratings >= relevance_threshold
        if np.any(pos_train_mask):
            pos_weights = train_rated_ratings[pos_train_mask]
            pos_weights = pos_weights / pos_weights.sum()
            cb_rank_score = item_sims[:, pos_train_mask] @ pos_weights
        else:
            cb_rank_score = item_sims.mean(axis=1)

        # 3. Hybrid predictions
        hyb_pred = np.clip(cf_weight * cf_pred + content_weight * cb_pred, 0.5, 5.0)
        cf_norm = np.clip((cf_pred - 0.5) / 4.5, 0.0, 1.0)
        cb_norm = np.clip(cb_rank_score, 0.0, 1.0)
        hyb_rank_score = cf_weight * cf_norm + content_weight * cb_norm

        # Collect RMSE pairs on held-out test items
        for m_idx, actual_r in zip(test_items, test_ratings):
            if cf_valid[m_idx]:
                cf_y_true.append(float(actual_r))
                cf_y_pred.append(float(cf_pred[m_idx]))
            cb_y_true.append(float(actual_r))
            cb_y_pred.append(float(cb_pred[m_idx]))
            hyb_y_true.append(float(actual_r))
            hyb_y_pred.append(float(hyb_pred[m_idx]))

        # Rank unseen (non-train) items for Precision@K & Recall@K
        candidate_mask = ~train_rated_mask
        cand_indices = np.where(candidate_mask)[0]

        cf_scores_cand = np.where(cf_valid[cand_indices], cf_pred[cand_indices], -1.0)
        cf_top_k = set(
            int(cand_indices[i]) for i in np.argsort(cf_scores_cand)[::-1][:k]
        )

        cb_top_k = set(
            int(cand_indices[i]) for i in np.argsort(cb_rank_score[cand_indices])[::-1][:k]
        )

        hyb_top_k = set(
            int(cand_indices[i]) for i in np.argsort(hyb_rank_score[cand_indices])[::-1][:k]
        )

        n_rel = len(relevant_test_set)
        cf_hits = len(cf_top_k & relevant_test_set)
        cb_hits = len(cb_top_k & relevant_test_set)
        hyb_hits = len(hyb_top_k & relevant_test_set)

        per_user_rows.append(
            {
                "userId": int(rec.user_ids[u_idx_int]),
                "cf_precision": cf_hits / k,
                "cf_recall": cf_hits / n_rel,
                "cb_precision": cb_hits / k,
                "cb_recall": cb_hits / n_rel,
                "hyb_precision": hyb_hits / k,
                "hyb_recall": hyb_hits / n_rel,
            }
        )

    per_user_df = pd.DataFrame(per_user_rows)

    cf_rmse = float(np.sqrt(mean_squared_error(cf_y_true, cf_y_pred))) if cf_y_true else 0.0
    cb_rmse = float(np.sqrt(mean_squared_error(cb_y_true, cb_y_pred))) if cb_y_true else 0.0
    hyb_rmse = float(np.sqrt(mean_squared_error(hyb_y_true, hyb_y_pred))) if hyb_y_true else 0.0

    summary_df = pd.DataFrame(
        [
            {
                "Model": "Collaborative Filtering",
                "RMSE": round(cf_rmse, 4),
                f"Precision@{k}": round(float(per_user_df["cf_precision"].mean()), 4),
                f"Recall@{k}": round(float(per_user_df["cf_recall"].mean()), 4),
                "Test Predictions": len(cf_y_true),
            },
            {
                "Model": "Content-Based Filtering",
                "RMSE": round(cb_rmse, 4),
                f"Precision@{k}": round(float(per_user_df["cb_precision"].mean()), 4),
                f"Recall@{k}": round(float(per_user_df["cb_recall"].mean()), 4),
                "Test Predictions": len(cb_y_true),
            },
            {
                "Model": "Hybrid Recommendation",
                "RMSE": round(hyb_rmse, 4),
                f"Precision@{k}": round(float(per_user_df["hyb_precision"].mean()), 4),
                f"Recall@{k}": round(float(per_user_df["hyb_recall"].mean()), 4),
                "Test Predictions": len(hyb_y_true),
            },
        ]
    )

    return {
        "summary_df": summary_df,
        "per_user_df": per_user_df,
        "config": {
            "k": k,
            "evaluated_users": int(len(per_user_df)),
            "min_user_ratings": min_user_ratings,
            "relevance_threshold": relevance_threshold,
            "cf_weight": cf_weight,
        },
    }
