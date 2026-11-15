"""Hybrid recommendation combining ingredient fit and collaborative filtering."""

from __future__ import annotations

import pandas as pd

from fridge_rescue.recommenders.content_based import RECOMMENDATION_COLUMNS


class HybridRecommender:
    """Combine Jaccard ingredient fit with Item-KNN preference predictions."""

    def __init__(self, content_recommender, collaborative_recommender):
        self.content_recommender = content_recommender
        self.collaborative_recommender = collaborative_recommender

    def weights_for_user(self, user_id) -> tuple[float, float]:
        """Return content and collaborative weights based on rating history."""
        user_idx = self.collaborative_recommender.user_to_index.get(user_id)
        if user_idx is None:
            return 1.0, 0.0

        history_size = len(
            self.collaborative_recommender.user_rated_items[user_idx]
        )
        if history_size < 5:
            return 0.8, 0.2
        if history_size >= 20:
            return 0.35, 0.65

        collaborative_weight = 0.2 + (history_size - 5) / 15 * 0.45
        return 1.0 - collaborative_weight, collaborative_weight

    def recommend(self, user_id, ingredients, *, top_k=10, max_minutes=None):
        """Rank the union of content and Item-KNN candidates using hybrid scores."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer")

        candidate_count = min(
            max(top_k * 5, top_k),
            self.content_recommender.max_top_k,
        )

        content_candidates = self.content_recommender.recommend(
            ingredients,
            top_k=candidate_count,
            max_minutes=max_minutes,
        )

        cf_candidates = self.collaborative_recommender.recommend(
            user_id,
            top_k=candidate_count,
            max_minutes=max_minutes,
        )

        candidate_ids = list(
            dict.fromkeys(
                content_candidates["recipe_id"].tolist()
                + cf_candidates["recipe_id"].tolist()
            )
        )

        if not candidate_ids:
            return pd.DataFrame(
                columns=RECOMMENDATION_COLUMNS
                + ["predicted_preference", "hybrid_score"]
            )

        # Recalculate ingredient fit for every candidate in the combined pool.
        scored = self.content_recommender.score_recipes(
            ingredients,
            candidate_ids,
            max_minutes=max_minutes,
        )

        if scored.empty:
            return pd.DataFrame(
                columns=RECOMMENDATION_COLUMNS
                + ["predicted_preference", "hybrid_score"]
            )

        collaborative = self.collaborative_recommender.predict_preferences_for_items(
            user_id,
            scored["recipe_id"].tolist(),
        )

        collaborative_columns = ["recipe_id", "predicted_preference"]
        if "preference_rank_score" in collaborative.columns:
            collaborative_columns.append("preference_rank_score")

        merged = scored.merge(
            collaborative[collaborative_columns],
            on="recipe_id",
            how="left",
            validate="one_to_one",
        )

        merged["content_score"] = (
            pd.to_numeric(merged["content_score"], errors="coerce")
            .fillna(0.0)
            .clip(0.0, 1.0)
        )
        merged["ingredient_coverage"] = (
            pd.to_numeric(merged["ingredient_coverage"], errors="coerce")
            .fillna(0.0)
            .clip(0.0, 1.0)
        )

        preference = pd.to_numeric(
            merged["predicted_preference"], errors="coerce"
        )
        if "preference_rank_score" in merged.columns:
            ranking_signal = pd.to_numeric(
                merged["preference_rank_score"], errors="coerce"
            )
        else:
            ranking_signal = preference

        merged["preference_score"] = ranking_signal.rank(
            method="average",
            pct=True,
        ).clip(0.0, 1.0)

        alpha, beta = self.weights_for_user(user_id)
        merged["hybrid_score"] = (
            alpha * merged["content_score"]
            + beta * merged["preference_score"].fillna(0.0)
        )

        # If CF cannot predict a candidate, retain its content score.
        merged["hybrid_score"] = merged["hybrid_score"].where(
            preference.notna(),
            merged["content_score"],
        )

        merged["matched_ingredients"] = merged["matched_ingredients"].apply(
            lambda value: value if isinstance(value, list) else []
        )
        merged["missing_ingredients"] = merged["missing_ingredients"].apply(
            lambda value: value if isinstance(value, list) else []
        )
        merged["missing_count"] = (
            pd.to_numeric(merged["missing_count"], errors="coerce")
            .fillna(0)
            .astype(int)
        )

        return (
            merged.sort_values(
                ["hybrid_score", "recipe_id"],
                ascending=[False, True],
                kind="stable",
            )
            .reindex(
                columns=RECOMMENDATION_COLUMNS
                + ["predicted_preference", "hybrid_score"]
            )
            .head(top_k)
            .reset_index(drop=True)
        )
