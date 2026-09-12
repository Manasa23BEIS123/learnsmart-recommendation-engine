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

        self.interactions = pd.read_csv(
            interactions_path
        )

    def recommend(self, user_id: str, top_n: int = 5):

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

        scores = {
            course_id: 0.0
            for course_id in candidate_courses
        }

        # --------------------------------------------------
        # 1. Collaborative Filtering
        # --------------------------------------------------

        cf_recommendations = self.collaborative.recommend(
            user_id,
            top_n=10
        )

        for rank, course_id in enumerate(cf_recommendations):
            if course_id in scores:
                scores[course_id] += 3 * (10 - rank)

        # --------------------------------------------------
        # 2. Content-Based Filtering
        # --------------------------------------------------

        cb_recommendations = self.content_based.recommend(
            user_id,
            self.interactions_path,
            top_n=10
        )

        for rank, course_id in enumerate(cb_recommendations):
            if course_id in scores:
                scores[course_id] += 2 * (10 - rank)

        # --------------------------------------------------
        # 3. User Profile
        # --------------------------------------------------

        user_data = self.users[
            self.users["user_id"] == user_id
        ]

        if not user_data.empty:

            user_interest = user_data.iloc[0]["interest"]
            user_level = user_data.iloc[0]["learning_level"]

            for course_id in candidate_courses:

                course = self.courses[
                    self.courses["course_id"] == course_id
                ]

                if course.empty:
                    continue

                course = course.iloc[0]

                if course["interest_group"] == user_interest:
                    scores[course_id] += 8

                if course["difficulty"] == user_level:
                    scores[course_id] += 3

        # --------------------------------------------------
        # 4. Sequential Recommendation
        #
        # Learn which course normally comes immediately
        # after the user's last completed course.
        # --------------------------------------------------

        user_history = self.interactions[
            (self.interactions["user_id"] == user_id)
            & (self.interactions["completed"] == 1)
        ].sort_values("sequence")

        if not user_history.empty:

            last_course = user_history.iloc[-1]["course_id"]

            transition_counts = {}

            for other_user in self.interactions["user_id"].unique():

                other_history = self.interactions[
                    (self.interactions["user_id"] == other_user)
                    & (self.interactions["completed"] == 1)
                ].sort_values("sequence")

                course_ids = other_history[
                    "course_id"
                ].tolist()

                if last_course not in course_ids:
                    continue

                position = course_ids.index(last_course)

                # Only learn the immediate next course.
                if position + 1 < len(course_ids):

                    next_course = course_ids[position + 1]

                    if next_course in scores:

                        transition_counts[next_course] = (
                            transition_counts.get(
                                next_course,
                                0
                            ) + 1
                        )

            # Strong sequential signal.
            for course_id, count in transition_counts.items():

                scores[course_id] += 25 * count

        # --------------------------------------------------
        # 5. Rank recommendations
        # --------------------------------------------------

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

    courses_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "courses.csv"
    )

    interactions_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "interactions.csv"
    )

    users_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "users.csv"
    )

    model = HybridRecommendation(
        str(courses_path),
        str(interactions_path),
        str(users_path)
    )

    recommendations = model.recommend(
        "U002",
        top_n=5
    )

    print("Hybrid recommendations for U002:")
    print(recommendations)