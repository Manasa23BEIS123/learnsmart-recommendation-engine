
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity


class CollaborativeFiltering:
    def __init__(self, interactions_path: str):
        self.interactions = pd.read_csv(interactions_path)

        # Use completed courses only
        self.interactions = self.interactions[
            self.interactions["completed"] == 1
        ].copy()

        # Create user-course interaction matrix
        self.user_course_matrix = self.interactions.pivot_table(
            index="user_id",
            columns="course_id",
            values="quiz_score",
            fill_value=0
        )

        # Calculate similarity between users
        similarity = cosine_similarity(self.user_course_matrix)

        self.user_similarity = pd.DataFrame(
            similarity,
            index=self.user_course_matrix.index,
            columns=self.user_course_matrix.index
        )

    def recommend(self, user_id: str, top_n: int = 5):

        if top_n <= 0:
            raise ValueError("top_n must be greater than 0")

        if user_id not in self.user_course_matrix.index:
            return []

        # Find most similar users
        similar_users = (
            self.user_similarity[user_id]
            .drop(index=user_id)
            .sort_values(ascending=False)
            .head(10)
        )

        course_scores = {}

        # Collect recommendations from similar users
        for similar_user, similarity_score in similar_users.items():

            if similarity_score <= 0:
                continue

            user_courses = self.interactions[
                self.interactions["user_id"] == similar_user
            ]

            for _, row in user_courses.iterrows():

                course_id = row["course_id"]
                quiz_score = row["quiz_score"]

                weighted_score = similarity_score * quiz_score

                course_scores[course_id] = (
                    course_scores.get(course_id, 0)
                    + weighted_score
                )

        # Exclude courses already completed by target user
        completed_courses = set(
            self.interactions[
                self.interactions["user_id"] == user_id
            ]["course_id"]
        )

        for course_id in completed_courses:
            course_scores.pop(course_id, None)

        # Rank recommendations
        ranked_courses = sorted(
            course_scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            course_id
            for course_id, score in ranked_courses[:top_n]
        ]


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parents[2]

    interactions_path = (
        BASE_DIR / "data" / "processed" / "interactions.csv"
    )

    model = CollaborativeFiltering(str(interactions_path))

    recommendations = model.recommend("U001", top_n=5)

    print("Collaborative recommendations for U001:")
    print(recommendations)
