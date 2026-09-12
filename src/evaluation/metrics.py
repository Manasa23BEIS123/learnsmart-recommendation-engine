import pandas as pd
from pathlib import Path

from src.models.hybrid import HybridRecommendation


def precision_at_k(actual_courses, recommended_courses, k=5):
    """
    Calculate Precision@K.

    Precision@K = relevant recommendations in
    the top K divided by K.
    """

    recommended = recommended_courses[:k]

    if not recommended:
        return 0.0

    relevant = set(actual_courses).intersection(recommended)

    return len(relevant) / k


def evaluate_model(courses_path, interactions_path, k=5):
    """
    Evaluate the hybrid recommendation model using
    a sequential 60/40 train-test split.

    For every user:
    - First 60% of completed courses are used for training.
    - Remaining 40% are used as test courses.
    """

    interactions = pd.read_csv(interactions_path)

    scores = []

    for user_id in interactions["user_id"].unique():

        user_interactions = interactions[
            interactions["user_id"] == user_id
        ].sort_values("sequence").copy()

        # Skip users without enough interaction history.
        if len(user_interactions) < 5:
            continue

        # Use the first 60% for training.
        train_size = int(len(user_interactions) * 0.6)

        train_interactions = user_interactions.iloc[:train_size]

        # Use the remaining 40% for testing.
        test_interactions = user_interactions.iloc[train_size:]

        test_courses = test_interactions[
            "course_id"
        ].tolist()

        # Keep all other users' interactions.
        other_users = interactions[
            interactions["user_id"] != user_id
        ].copy()

        # Add this user's training history.
        training_data = pd.concat(
            [
                other_users,
                train_interactions
            ],
            ignore_index=True
        )

        # Temporary training file.
        temp_path = (
            Path(interactions_path).parent
            / "temp_training_interactions.csv"
        )

        training_data.to_csv(
            temp_path,
            index=False
        )

        users_path = (
            Path(interactions_path).parent
            / "users.csv"
        )

        # Train the hybrid recommender
        # using only the training data.
        model = HybridRecommendation(
            str(courses_path),
            str(temp_path),
            str(users_path)
        )

        recommendations = model.recommend(
            user_id,
            top_n=k
        )

        score = precision_at_k(
            test_courses,
            recommendations,
            k=k
        )

        scores.append(score)

        # Remove temporary training file.
        temp_path.unlink(
            missing_ok=True
        )

    if not scores:
        return 0.0

    return sum(scores) / len(scores)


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

    precision = evaluate_model(
        courses_path,
        interactions_path,
        k=5
    )

    print("Evaluation Results")
    print("------------------")
    print(f"Precision@5: {precision:.3f}")

    if precision >= 0.6:

        print(
            "Acceptance criterion met: "
            "Precision@5 >= 0.6"
        )

    else:

        print(
            "Acceptance criterion not yet met."
        )