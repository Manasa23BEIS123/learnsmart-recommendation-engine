import pandas as pd
from pathlib import Path

from src.models.hybrid import HybridRecommendation


BASE_DIR = Path(__file__).resolve().parents[1]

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

interactions = pd.read_csv(
    interactions_path
)

results = []

for user_id in interactions["user_id"].unique():

    user_data = interactions[
        interactions["user_id"] == user_id
    ].copy()

    if len(user_data) < 4:
        continue

    test_size = max(
        1,
        int(len(user_data) * 0.4)
    )

    train_data = user_data.iloc[:-test_size]

    test_data = user_data.iloc[-test_size:]

    test_courses = test_data[
        "course_id"
    ].tolist()

    other_users = interactions[
        interactions["user_id"] != user_id
    ]

    training_data = pd.concat(
        [
            other_users,
            train_data
        ],
        ignore_index=True
    )

    temp_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "diagnostic_training.csv"
    )

    training_data.to_csv(
        temp_path,
        index=False
    )

    model = HybridRecommendation(
        str(courses_path),
        str(temp_path),
        str(users_path)
    )

    recommendations = model.recommend(
        user_id,
        top_n=5
    )

    hits = len(
        set(test_courses).intersection(
            recommendations
        )
    )

    results.append({
        "user_id": user_id,
        "test_courses": test_courses,
        "recommendations": recommendations,
        "hits": hits
    })

    temp_path.unlink(
        missing_ok=True
    )


results_df = pd.DataFrame(results)

print()
print("Recommendation Diagnostic")
print("==========================")
print(
    "Users evaluated:",
    len(results_df)
)

print(
    "Total hits:",
    results_df["hits"].sum()
)

print(
    "Average hits per user:",
    results_df["hits"].mean()
)

print()
print("Users with at least one correct recommendation:")

successful = results_df[
    results_df["hits"] > 0
]

print(
    len(successful),
    "out of",
    len(results_df)
)

print()
print("Sample results:")
print(
    results_df.head(10).to_string(
        index=False
    )
)