import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class ContentBasedFiltering:

    def __init__(self, courses_path: str):

        self.courses = pd.read_csv(
            courses_path
        )

        # Combine course information into
        # one text representation.
        self.courses["features"] = (
            self.courses["category"].fillna("")
            + " "
            + self.courses["interest_group"].fillna("")
            + " "
            + self.courses["difficulty"].fillna("")
        )

        # Convert course features into
        # numerical TF-IDF vectors.
        self.vectorizer = TfidfVectorizer()

        self.feature_matrix = (
            self.vectorizer.fit_transform(
                self.courses["features"]
            )
        )

        # Calculate similarity between courses.
        self.similarity_matrix = cosine_similarity(
            self.feature_matrix
        )

    def recommend(
        self,
        user_id: str,
        interactions_path: str,
        top_n: int = 5
    ):

        interactions = pd.read_csv(
            interactions_path
        )

        # Find courses completed by the user.
        user_courses = interactions[
            (interactions["user_id"] == user_id)
            & (interactions["completed"] == 1)
        ]["course_id"].tolist()

        # No history means content-based
        # recommendations cannot use course history.
        if not user_courses:
            return []

        # Find indexes of completed courses.
        completed_indices = self.courses[
            self.courses["course_id"].isin(
                user_courses
            )
        ].index.tolist()

        if not completed_indices:
            return []

        # Calculate average similarity between
        # candidate courses and completed courses.
        similarity_scores = (
            self.similarity_matrix[
                completed_indices
            ].mean(axis=0)
        )

        scored_courses = pd.DataFrame({
            "course_id": self.courses["course_id"],
            "score": similarity_scores
        })

        # Remove courses already completed.
        scored_courses = scored_courses[
            ~scored_courses["course_id"].isin(
                user_courses
            )
        ]

        # Sort by similarity.
        recommendations = (
            scored_courses
            .sort_values(
                "score",
                ascending=False
            )
            .head(top_n)
        )

        return recommendations[
            "course_id"
        ].tolist()


if __name__ == "__main__":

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

    model = ContentBasedFiltering(
        str(courses_path)
    )

    recommendations = model.recommend(
        "U001",
        str(interactions_path),
        top_n=5
    )

    print(
        "Content-based recommendations for U001:"
    )

    print(recommendations)

