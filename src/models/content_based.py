
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedFiltering:

    def __init__(self, courses_path: str):

        self.courses = pd.read_csv(courses_path)

        self.courses["features"] = (
            self.courses["category"].fillna("").astype(str) + " "
            + self.courses["interest_group"].fillna("").astype(str) + " "
            + self.courses["difficulty"].fillna("").astype(str) + " "
            + self.courses["interest_group"].fillna("").astype(str)
        )

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )

        self.feature_matrix = self.vectorizer.fit_transform(
            self.courses["features"]
        )

        self.similarity_matrix = cosine_similarity(
            self.feature_matrix
        )

    def recommend(
        self,
        user_id: str,
        interactions_path: str,
        top_n: int = 5
    ):

        if top_n <= 0:
            raise ValueError("top_n must be greater than 0")

        interactions = pd.read_csv(interactions_path)

        user_history = interactions[
            (interactions["user_id"] == user_id)
            & (interactions["completed"] == 1)
        ]

        if user_history.empty:
            return []

        user_courses = user_history["course_id"].tolist()

        completed_indices = self.courses[
            self.courses["course_id"].isin(user_courses)
        ].index.tolist()

        if not completed_indices:
            return []

        similarity_scores = self.similarity_matrix[
            completed_indices
        ].mean(axis=0)

        scored_courses = pd.DataFrame({
            "course_id": self.courses["course_id"],
            "score": similarity_scores,
            "difficulty": self.courses["difficulty"],
            "interest_group": self.courses["interest_group"]
        })

        # Estimate the user's preferred difficulty
        average_score = user_history["quiz_score"].mean()

        if average_score >= 85:
            preferred_difficulty = "Advanced"
        elif average_score >= 75:
            preferred_difficulty = "Intermediate"
        else:
            preferred_difficulty = "Beginner"

        # Give a bonus to courses at the preferred difficulty
        scored_courses["score"] += (
            scored_courses["difficulty"]
            .str.lower()
            .eq(preferred_difficulty.lower())
            .astype(float) * 0.15
        )

        # Remove completed courses
        scored_courses = scored_courses[
            ~scored_courses["course_id"].isin(user_courses)
        ]

        recommendations = (
            scored_courses
            .sort_values("score", ascending=False)
            .head(top_n)
        )

        return recommendations["course_id"].tolist()


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parents[2]

    courses_path = BASE_DIR / "data" / "processed" / "courses.csv"
    interactions_path = BASE_DIR / "data" / "processed" / "interactions.csv"

    model = ContentBasedFiltering(str(courses_path))

    recommendations = model.recommend(
        "U001",
        str(interactions_path),
        top_n=5
    )

    print("Content-based recommendations for U001:")
    print(recommendations)
