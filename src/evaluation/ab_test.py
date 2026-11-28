
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split

from src.models.hybrid import HybridRecommendation
from src.models.content_based import ContentBasedFiltering


def precision_at_k(actual_courses, recommended_courses, k=5):
    if k <= 0:
        raise ValueError("k must be greater than 0")

    recommended = recommended_courses[:k]

    if not recommended:
        return 0.0

    relevant = set(actual_courses).intersection(recommended)
    return len(relevant) / k


def evaluate_ab_test(courses_path, interactions_path, users_path, k=5):

    interactions = pd.read_csv(interactions_path)
    users = pd.read_csv(users_path)

    required_columns = {
        "user_id", "course_id", "completed", "sequence"
    }

    if not required_columns.issubset(interactions.columns):
        raise ValueError("Interactions file is missing required columns.")

    user_ids = users["user_id"].dropna().unique().tolist()[:100]

    if len(user_ids) < 2:
        raise ValueError("At least two users are required.")

    # Randomly divide users into two balanced groups.
    group_a_users, group_b_users = train_test_split(
        user_ids,
        test_size=0.5,
        random_state=42
    )

    completed = interactions[
        interactions["completed"] == 1
    ].copy()

    results = []

    for user_id in user_ids:

        user_interactions = completed[
            completed["user_id"] == user_id
        ].sort_values("sequence")

        if len(user_interactions) < 5:
            continue

        train_size = int(len(user_interactions) * 0.6)

        train_interactions = user_interactions.iloc[:train_size]
        test_interactions = user_interactions.iloc[train_size:]

        if test_interactions.empty:
            continue

        test_courses = test_interactions["course_id"].tolist()

        other_users = completed[
            completed["user_id"] != user_id
        ].copy()

        training_data = pd.concat(
            [other_users, train_interactions],
            ignore_index=True
        )

        temp_path = (
            Path(interactions_path).parent
            / f"temp_ab_{user_id}.csv"
        )

        try:
            training_data.to_csv(temp_path, index=False)

            if user_id in group_a_users:

                model = ContentBasedFiltering(str(courses_path))

                recommendations = model.recommend(
                    user_id,
                    str(temp_path),
                    top_n=k
                )

                variant = "A - Content-Based"

            else:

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
                k
            )

            results.append({
                "user_id": user_id,
                "variant": variant,
                "precision_at_5": score
            })

        finally:
            temp_path.unlink(missing_ok=True)

    if not results:
        raise ValueError("No users had enough completed interactions to evaluate.")

    results_df = pd.DataFrame(results)

    summary = (
        results_df
        .groupby("variant")["precision_at_5"]
        .agg(["count", "mean"])
    )

    results_path = (
        Path(interactions_path).parent
        / "ab_test_results.csv"
    )

    results_df.to_csv(results_path, index=False)

    print("A/B Test Results")
    print("----------------")
    print(f"Total users evaluated: {len(results_df)}")

    for variant, row in summary.iterrows():
        print(
            f"{variant}: {int(row['count'])} users, "
            f"Precision@{k} = {row['mean']:.3f}"
        )

    best_variant = summary["mean"].idxmax()

    print()
    print(f"Better performing variant: {best_variant}")
    print(f"Best Precision@{k}: {summary.loc[best_variant, 'mean']:.3f}")
    print(f"\nDetailed results saved to: {results_path}")


if __name__ == "__main__":

    BASE_DIR = Path(__file__).resolve().parents[2]

    evaluate_ab_test(
        BASE_DIR / "data" / "processed" / "courses.csv",
        BASE_DIR / "data" / "processed" / "interactions.csv",
        BASE_DIR / "data" / "processed" / "users.csv",
        k=5
    )
