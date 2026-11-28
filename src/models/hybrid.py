
import pandas as pd

from src.models.collaborative import CollaborativeFiltering
from src.models.content_based import ContentBasedFiltering


class HybridRecommendation:

    def __init__(
        self,
        courses_path: str,
        interactions_path: str,
        users_path: str
    ):
        self.courses = pd.read_csv(courses_path)
        self.interactions_path = interactions_path
        self.users = pd.read_csv(users_path)

        self.collaborative = CollaborativeFiltering(
            interactions_path
        )

        self.content_based = ContentBasedFiltering(
            courses_path
        )

        self.interactions = pd.read_csv(interactions_path)

    def recommend(self, user_id: str, top_n: int = 5):

        if top_n <= 0:
            raise ValueError("top_n must be greater than zero")

        completed_courses = set(
            self.interactions[
                (self.interactions["user_id"] == user_id)
                & (self.interactions["completed"] == 1)
            ]["course_id"]
        )

        candidate_courses = [
            course_id
            for course_id in self.courses["course_id"]
            if course_id not in completed_courses
        ]

        if not candidate_courses:
            return []

        scores = {course_id: 0.0 for course_id in candidate_courses}

        # Collaborative filtering contribution
        cf_recommendations = self.collaborative.recommend(
            user_id, top_n=10
        )

        for rank, course_id in enumerate(cf_recommendations):
            if course_id in scores:
                scores[course_id] += 0.45 * (10 - rank)

        # Content-based contribution
        cb_recommendations = self.content_based.recommend(
            user_id,
            self.interactions_path,
            top_n=10
        )

        for rank, course_id in enumerate(cb_recommendations):
            if course_id in scores:
                scores[course_id] += 0.35 * (10 - rank)

        # User profile contribution
        user_data = self.users[
            self.users["user_id"] == user_id
        ]

        if not user_data.empty:
            user = user_data.iloc[0]

            for course_id in candidate_courses:
                course = self.courses[
                    self.courses["course_id"] == course_id
                ]

                if course.empty:
                    continue

                course = course.iloc[0]

                if course["interest_group"] == user["interest"]:
                    scores[course_id] += 1.5

                if course["difficulty"] == user["learning_level"]:
                    scores[course_id] += 0.5

        ranked_courses = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            course_id
            for course_id, score in ranked_courses[:top_n]
        ]


if __name__ == "__main__":

    from pathlib import Path

    BASE_DIR = Path(__file__).resolve().parents[2]

    model = HybridRecommendation(
        str(BASE_DIR / "data" / "processed" / "courses.csv"),
        str(BASE_DIR / "data" / "processed" / "interactions.csv"),
        str(BASE_DIR / "data" / "processed" / "users.csv")
    )

    print(
        "Hybrid recommendations for U002:",
        model.recommend("U002", top_n=5)
    )
