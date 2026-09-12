import pandas as pd
from pathlib import Path

from src.models.hybrid import HybridRecommendation
from src.models.content_based import ContentBasedFiltering


def precision_at_k(actual_courses, recommended_courses, k=5):
    """
    Calculate Precision@K.
    """

    recommended = recommended_courses[:k]

    if not recommended:
        return 0.0

    relevant = set(actual_courses).intersection(recommended)

    return len(relevant) / k


def evaluate_ab_test(
    courses_path,
    interactions_path,
    users_path,
    k=5
):
    """
    Run an offline A/B test on 100 sample users.

    Variant A:
        Content-based filtering

    Variant B:
        Hybrid recommendation

    Each user:
        - First 60% of interactions = training data
        - Remaining 40% = test data

    Users are split evenly:
        50 users -> Variant A
        50 users -> Variant B
    """

    interactions = pd.read_csv(interactions_path)
    users = pd.read_csv(users_path)

    user_ids = users["user_id"].tolist()

    # Ensure exactly 100 users are evaluated.
    user_ids = user_ids[:100]

    # Split users into two groups.
    group_a_users = user_ids[:50]
    group_b_users = user_ids[50:100]

    results = []

    for user_id in user_ids:

        user_interactions = interactions[
            interactions["user_id"] == user_id
        ].sort_values("sequence").copy()

        if len(user_interactions) < 5:
            continue

        # 60% training, 40% testing.
        train_size = int(len(user_interactions) * 0.6)

        train_interactions = user_interactions.iloc[:train_size]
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

        # Temporary interaction file.
        temp_path = (
            Path(interactions_path).parent
            / f"temp_ab_{user_id}.csv"
        )

        training_data.to_csv(
            temp_path,
            index=False
        )

        if user_id in group_a_users:

            # -------------------------------
            # Variant A: Content-Based
            # -------------------------------

            model = ContentBasedFiltering(
                str(courses_path)
            )

            recommendations = model.recommend(
                user_id,
                str(temp_path),
                top_n=k
            )

            variant = "A - Content-Based"

        else:

            # -------------------------------
            # Variant B: Hybrid
            # -------------------------------

            model = HybridRecommendation(
                str(courses_path),
                str(temp_path),
                str(users_path)
            )

            recommendations = model.recommend(
                user_id,
                top_n=k
            )

            variant = "B - Hybrid"

        score = precision_at_k(
            test_courses,
            recommendations,
            k=k
        )

        results.append({
            "user_id": user_id,
            "variant": variant,
            "precision_at_5": score
        })

        # Remove temporary file.
        temp_path.unlink(
            missing_ok=True
        )

    results_df = pd.DataFrame(results)

    # Calculate average performance for each variant.
    summary = (
        results_df
        .groupby("variant")["precision_at_5"]
        .mean()
        .reset_index()
    )

    # Save detailed results.
    results_path = (
        Path(interactions_path).parent
        / "ab_test_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    print("A/B Test Results")
    print("----------------")

    print(
        f"Total users evaluated: {len(results_df)}"
    )

    for _, row in summary.iterrows():

        variant = row["variant"]
        precision = row["precision_at_5"]

        count = len(
            results_df[
                results_df["variant"] == variant
            ]
        )

        print(
            f"{variant}: "
            f"{count} users, "
            f"Precision@5 = {precision:.3f}"
        )

    # Determine winning variant.
    best_variant = summary.loc[
        summary["precision_at_5"].idxmax()
    ]

    print()
    print(
        f"Better performing variant: "
        f"{best_variant['variant']}"
    )

    print(
        f"Best Precision@5: "
        f"{best_variant['precision_at_5']:.3f}"
    )

    print()
    print(
        f"Detailed results saved to: "
        f"{results_path}"
    )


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

    users_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "users.csv"
    )

    evaluate_ab_test(
        courses_path,
        interactions_path,
        users_path,
        k=5
    )