import math

import pandas as pd

from fridge_rescue.recommenders.content_based import (
    RECOMMENDATION_COLUMNS,
    ContentBasedRecommender,
)
from fridge_rescue.recommenders.hybrid import HybridRecommender


class FakeCollaborative:
    def __init__(self):
        self.user_to_index = {100: 0}
        self.user_rated_items = {0: {1, 2, 3, 4, 5}}
        self.predictions = {
            10: 5.0,
            20: 3.0,
            30: 4.0,
        }

    def recommend(self, user_id, *, top_k=10, max_minutes=None):
        return pd.DataFrame(
            [
                {
                    "recipe_id": recipe_id,
                    "predicted_preference": score,
                }
                for recipe_id, score in self.predictions.items()
            ]
        )

    def predict_preferences_for_items(self, user_id, recipe_ids):
        return pd.DataFrame(
            [
                {
                    "recipe_id": recipe_id,
                    "predicted_preference": self.predictions.get(recipe_id),
                }
                for recipe_id in recipe_ids
            ]
        )


def _hybrid():
    recipes = pd.DataFrame(
        {
            "recipe_id": [10, 20, 30, 40],
            "title": ["Egg Rice", "Milk Soup", "Egg Toast", "Chicken Rice"],
            "normalized_ingredients": [
                ["egg", "rice"],
                ["milk", "onion"],
                ["egg", "bread"],
                ["chicken", "rice"],
            ],
            "minutes": [10, 15, 20, 25],
            "dataset": ["foodcom"] * 4,
        }
    )
    content = ContentBasedRecommender(recipes)
    collaborative = FakeCollaborative()
    return HybridRecommender(content, collaborative)


def test_hybrid_combines_content_and_collaborative_candidates():
    result = _hybrid().recommend(
        100, ["egg", "milk"], top_k=10
    )

    assert set(result["recipe_id"]) == {10, 20, 30}
    assert 40 not in result["recipe_id"].tolist()
    assert result["predicted_preference"].notna().all()


def test_hybrid_score_uses_both_model_predictions():
    recommender = _hybrid()
    result = recommender.recommend(100, ["egg", "milk"], top_k=10)

    alpha, beta = recommender.weights_for_user(100)
    row = result.loc[result["recipe_id"] == 10].iloc[0]
    expected = alpha * row["content_score"] + beta * 1.0

    assert math.isclose(row["hybrid_score"], expected)


def test_hybrid_excludes_recipes_without_ingredient_overlap():
    result = _hybrid().recommend(100, ["egg", "milk"], top_k=10)

    assert result["recipe_id"].tolist()
    assert result["ingredient_coverage"].gt(0).all()


def test_hybrid_respects_cooking_time_limit():
    result = _hybrid().recommend(
        100, ["egg", "milk"], top_k=10, max_minutes=15
    )

    assert set(result["recipe_id"]) == {10, 20}
    assert result["minutes"].le(15).all()


def test_hybrid_returns_expected_columns():
    result = _hybrid().recommend(100, ["egg", "milk"], top_k=10)

    assert result.columns.tolist() == (
        RECOMMENDATION_COLUMNS
        + ["predicted_preference", "hybrid_score"]
    )
