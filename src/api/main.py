
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.models.hybrid import HybridRecommendation


BASE_DIR = Path(__file__).resolve().parents[2]

COURSES_PATH = BASE_DIR / "data" / "processed" / "courses.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "processed" / "interactions.csv"
USERS_PATH = BASE_DIR / "data" / "processed" / "users.csv"


app = FastAPI(
    title="LearnSmart Recommendation API",
    description="Adaptive learning course recommendation engine",
    version="1.0.0"
)


users = pd.read_csv(USERS_PATH)
courses = pd.read_csv(COURSES_PATH)

model = HybridRecommendation(
    str(COURSES_PATH),
    str(INTERACTIONS_PATH),
    str(USERS_PATH)
)


@app.get("/")
def root():
    return {
        "message": "LearnSmart Recommendation API is running",
        "status": "healthy"
    }


@app.get("/recommend/cold-start")
def cold_start_recommendations(
    interest: str,
    learning_level: str,
    top_n: int = Query(default=5, ge=1, le=20)
):

    interest = interest.strip()
    learning_level = learning_level.strip()

    if not interest or not learning_level:
        raise HTTPException(
            status_code=400,
            detail="Interest and learning level cannot be empty"
        )

    matching_courses = courses[
        courses["interest_group"].str.lower() == interest.lower()
    ].copy()

    if matching_courses.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No courses found for interest: {interest}"
        )

    level_matches = matching_courses[
        matching_courses["difficulty"].str.lower()
        == learning_level.lower()
    ]

    if not level_matches.empty:
        matching_courses = level_matches

    recommendations = matching_courses.drop_duplicates(
        subset=["course_id"]
    ).head(top_n)

    return {
        "type": "cold-start",
        "interest": interest,
        "learning_level": learning_level,
        "recommendations": recommendations[
            ["course_id", "course_name", "difficulty"]
        ].to_dict(orient="records")
    }


@app.get("/recommend/{user_id}")
def recommend_courses(
    user_id: str,
    top_n: int = Query(default=5, ge=1, le=20)
):

    if user_id not in users["user_id"].values:
        raise HTTPException(
            status_code=404,
            detail=f"User {user_id} not found"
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

    result = courses[
        courses["course_id"].isin(recommendations)
    ].drop_duplicates(subset=["course_id"])

    result["rank"] = result["course_id"].map(
        {course_id: rank for rank, course_id in enumerate(recommendations, 1)}
    )

    result = result.sort_values("rank")

    return {
        "user_id": user_id,
        "recommendations": result[
            ["course_id", "course_name", "difficulty"]
        ].to_dict(orient="records")
    }
