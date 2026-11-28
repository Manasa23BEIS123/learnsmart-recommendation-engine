
import pandas as pd
import pytest

from src.models.collaborative import CollaborativeFiltering
from src.models.content_based import ContentBasedFiltering
from src.models.hybrid import HybridRecommendation


@pytest.fixture
def sample_data(tmp_path):
    courses = pd.DataFrame([
        ["C001", "Python Basics", "Programming", "Programming", "Beginner"],
        ["C002", "Python Advanced", "Programming", "Programming", "Advanced"],
        ["C003", "Data Analysis", "Data Science", "Programming", "Intermediate"],
        ["C004", "Web Development", "Web Development", "Development", "Beginner"],
        ["C005", "Machine Learning", "AI", "Programming", "Advanced"],
    ], columns=[
        "course_id", "course_name", "category",
        "interest_group", "difficulty"
    ])

    interactions = pd.DataFrame([
        ["U001", "C001", 1, 90, 1],
        ["U001", "C004", 0, 60, 2],
        ["U002", "C001", 1, 90, 1],
        ["U002", "C002", 1, 85, 2],
        ["U003", "C001", 1, 90, 1],
        ["U003", "C003", 1, 80, 2],
        ["U004", "C005", 1, 95, 1],
    ], columns=[
        "user_id", "course_id", "completed",
        "quiz_score", "sequence"
    ])

    users = pd.DataFrame([
        ["U001", "Programming", "Beginner"],
        ["U002", "Programming", "Advanced"],
        ["U003", "Programming", "Intermediate"],
        ["U004", "Programming", "Advanced"],
    ], columns=["user_id", "interest", "learning_level"])

    courses_path = tmp_path / "courses.csv"
    interactions_path = tmp_path / "interactions.csv"
    users_path = tmp_path / "users.csv"

    courses.to_csv(courses_path, index=False)
    interactions.to_csv(interactions_path, index=False)
    users.to_csv(users_path, index=False)

    return {
        "courses": str(courses_path),
        "interactions": str(interactions_path),
        "users": str(users_path),
    }


# Collaborative Filtering Tests

def test_collaborative_returns_recommendations(sample_data):
    model = CollaborativeFiltering(sample_data["interactions"])

    recommendations = model.recommend("U001", top_n=5)

    assert len(recommendations) > 0
    assert "C001" not in recommendations


def test_collaborative_excludes_completed_courses(sample_data):
    model = CollaborativeFiltering(sample_data["interactions"])

    recommendations = model.recommend("U001")

    assert "C001" not in recommendations


def test_collaborative_unknown_user(sample_data):
    model = CollaborativeFiltering(sample_data["interactions"])

    assert model.recommend("UNKNOWN") == []


def test_collaborative_invalid_top_n(sample_data):
    model = CollaborativeFiltering(sample_data["interactions"])

    with pytest.raises(ValueError):
        model.recommend("U001", top_n=0)


# Content-Based Filtering Tests

def test_content_based_returns_recommendations(sample_data):
    model = ContentBasedFiltering(sample_data["courses"])

    recommendations = model.recommend(
        "U001", sample_data["interactions"], top_n=5
    )

    assert len(recommendations) > 0
    assert "C001" not in recommendations


def test_content_based_excludes_completed_courses(sample_data):
    model = ContentBasedFiltering(sample_data["courses"])

    recommendations = model.recommend(
        "U001", sample_data["interactions"]
    )

    assert "C001" not in recommendations


def test_content_based_user_without_history(sample_data):
    model = ContentBasedFiltering(sample_data["courses"])

    recommendations = model.recommend(
        "UNKNOWN", sample_data["interactions"]
    )

    assert recommendations == []


def test_content_based_invalid_top_n(sample_data):
    model = ContentBasedFiltering(sample_data["courses"])

    with pytest.raises(ValueError):
        model.recommend(
            "U001", sample_data["interactions"], top_n=0
        )


# Hybrid Recommendation Tests

def test_hybrid_returns_recommendations(sample_data):
    model = HybridRecommendation(
        sample_data["courses"],
        sample_data["interactions"],
        sample_data["users"],
    )

    recommendations = model.recommend("U001", top_n=5)

    assert len(recommendations) > 0
    assert "C001" not in recommendations


def test_hybrid_excludes_completed_courses(sample_data):
    model = HybridRecommendation(
        sample_data["courses"],
        sample_data["interactions"],
        sample_data["users"],
    )

    recommendations = model.recommend("U001")

    assert "C001" not in recommendations


def test_hybrid_invalid_top_n(sample_data):
    model = HybridRecommendation(
        sample_data["courses"],
        sample_data["interactions"],
        sample_data["users"],
    )

    with pytest.raises(ValueError):
        model.recommend("U001", top_n=0)
