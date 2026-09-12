from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from src.models.hybrid import HybridRecommendation


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

COURSES_PATH = BASE_DIR / "data" / "processed" / "courses.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "processed" / "interactions.csv"
USERS_PATH = BASE_DIR / "data" / "processed" / "users.csv"


# Create FastAPI application
app = FastAPI(
    title="LearnSmart Recommendation API",
    description="Adaptive learning course recommendation engine",
    version="1.0.0"
)


# Load users and courses
users = pd.read_csv(USERS_PATH)
courses = pd.read_csv(COURSES_PATH)


# Create recommendation model
model = HybridRecommendation(
    str(COURSES_PATH),
    str(INTERACTIONS_PATH),
    str(USERS_PATH)
)


@app.get("/")
def root():
    return {
        "message": "LearnSmart Recommendation API is running"
    }


@app.get("/recommend/cold-start")
def cold_start_recommendations(
    interest: str,
    learning_level: str,
    top_n: int = 5
):
    """
    Generate recommendations for a new student
    with no previous course history.
    """

    if top_n < 1:
        raise HTTPException(
            status_code=400,
            detail="top_n must be greater than 0"
        )

    # Find courses matching the student's interest
    matching_courses = courses[
        courses["interest_group"].str.lower()
        == interest.lower()
    ].copy()

    # If no courses match the interest, return an error
    if matching_courses.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No courses found for interest: {interest}"
        )

    # Prefer courses matching the student's learning level
    level_matches = matching_courses[
        matching_courses["difficulty"].str.lower()
        == learning_level.lower()
    ]

    if not level_matches.empty:
        matching_courses = level_matches

    recommendations = matching_courses.head(top_n)

    return {
        "type": "cold-start",
        "interest": interest,
        "learning_level": learning_level,
        "recommendations": recommendations[
            ["course_id", "course_name", "difficulty"]
        ].to_dict(orient="records")
    }


@app.get("/recommend/{user_id}")
def recommend_courses(user_id: str, top_n: int = 5):

    # Check whether the user exists
    if user_id not in users["user_id"].values:
        raise HTTPException(
            status_code=404,
            detail=f"User {user_id} not found"
        )

    # Validate top_n
    if top_n < 1:
        raise HTTPException(
            status_code=400,
            detail="top_n must be greater than 0"
        )

    recommendations = model.recommend(
        user_id,
        top_n=top_n
    )

    if not recommendations:
        raise HTTPException(
            status_code=404,
            detail=f"No recommendations found for user {user_id}"
        )

    return {
        "user_id": user_id,
        "recommendations": recommendations
    }