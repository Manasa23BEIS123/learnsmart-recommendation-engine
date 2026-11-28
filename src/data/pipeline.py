
import pandas as pd
import numpy as np
from pathlib import Path


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def create_users():
    """Create synthetic student profiles."""

    np.random.seed(42)

    users = pd.DataFrame({
        "user_id": [f"U{i:03d}" for i in range(1, 101)],
        "age": np.random.randint(18, 30, 100),
        "learning_level": np.random.choice(
            [
                "Beginner",
                "Intermediate",
                "Advanced"
            ],
            100
        ),
        "interest": np.random.choice(
            [
                "Programming",
                "AI/ML",
                "Data Science",
                "Database",
                "Cloud"
            ],
            100
        )
    })

    return users


def create_courses():
    """Create synthetic course catalog."""

    courses = pd.DataFrame([
        ["C001", "Python Basics", "Programming", "Programming", "Beginner"],
        ["C002", "Advanced Python", "Programming", "Programming", "Advanced"],
        ["C003", "Data Structures", "Computer Science", "Programming", "Intermediate"],
        ["C004", "Machine Learning", "AI/ML", "AI/ML", "Intermediate"],
        ["C005", "Deep Learning", "AI/ML", "AI/ML", "Advanced"],
        ["C006", "Statistics for Data Science", "Data Science", "Data Science", "Intermediate"],
        ["C007", "Data Analysis with Pandas", "Data Science", "Data Science", "Beginner"],
        ["C008", "SQL Fundamentals", "Database", "Database", "Beginner"],
        ["C009", "Advanced SQL", "Database", "Database", "Advanced"],
        ["C010", "Natural Language Processing", "AI/ML", "AI/ML", "Advanced"],
        ["C011", "Computer Vision", "AI/ML", "AI/ML", "Advanced"],
        ["C012", "FastAPI Development", "Programming", "Programming", "Intermediate"],
        ["C013", "Git and GitHub", "Development Tools", "Programming", "Beginner"],
        ["C014", "Cloud Computing Basics", "Cloud", "Cloud", "Beginner"],
        ["C015", "AWS Fundamentals", "Cloud", "Cloud", "Intermediate"],
        ["C016", "Data Visualization", "Data Science", "Data Science", "Beginner"],
        ["C017", "Linear Regression", "Machine Learning", "AI/ML", "Intermediate"],
        ["C018", "Recommendation Systems", "Machine Learning", "AI/ML", "Advanced"],
        ["C019", "Python for Data Science", "Data Science", "Data Science", "Intermediate"],
        ["C020", "MLOps Fundamentals", "Machine Learning", "AI/ML", "Advanced"],
    ], columns=[
        "course_id",
        "course_name",
        "category",
        "interest_group",
        "difficulty"
    ])

    return courses


def create_learning_paths():
    """
    Define realistic course progression for each interest.
    """

    return {
        "Programming": [
            "C001",
            "C003",
            "C002",
            "C012",
            "C013",
            "C019",
            "C007",
            "C014"
        ],

        "AI/ML": [
            "C006",
            "C004",
            "C017",
            "C005",
            "C018",
            "C010",
            "C011",
            "C020"
        ],

        "Data Science": [
            "C001",
            "C006",
            "C007",
            "C016",
            "C019",
            "C017",
            "C004",
            "C018"
        ],

        "Database": [
            "C008",
            "C009",
            "C013",
            "C001",
            "C003",
            "C002",
            "C012",
            "C020"
        ],

        "Cloud": [
            "C014",
            "C015",
            "C013",
            "C001",
            "C012",
            "C020",
            "C007",
            "C016"
        ]
    }


def create_interactions(users, courses):
    """
    Generate varied student-course interactions.

    Students mostly follow their interest-specific
    learning path but can explore other courses.

    Some courses remain in progress to simulate
    realistic learning behaviour.
    """

    np.random.seed(42)

    learning_paths = create_learning_paths()

    interactions = []

    for _, user in users.iterrows():

        user_id = user["user_id"]
        interest = user["interest"]
        level = user["learning_level"]

        # Get courses from the preferred learning path
        preferred_path = learning_paths[interest]

        # Select a varied number of preferred courses
        num_preferred = np.random.randint(4, 7)

        selected_preferred = list(
            np.random.choice(
                preferred_path,
                size=num_preferred,
                replace=False
            )
        )

        # Get courses outside the preferred learning path
        other_courses = courses[
            ~courses["course_id"].isin(preferred_path)
        ]["course_id"].tolist()

        # Select additional exploratory courses
        num_other = np.random.randint(1, 4)

        selected_other = list(
            np.random.choice(
                other_courses,
                size=num_other,
                replace=False
            )
        )

        # Combine both selections
        selected_courses = (
            selected_preferred + selected_other
        )

        # Randomize course order
        np.random.shuffle(selected_courses)

        for position, course_id in enumerate(
            selected_courses,
            start=1
        ):

            course_info = courses[
                courses["course_id"] == course_id
            ].iloc[0]

            # Generate quiz score
            quiz_score = np.random.randint(65, 91)

            # Slight performance improvement for matching levels
            if course_info["difficulty"] == level:

                quiz_score += np.random.randint(3, 8)

            quiz_score = min(quiz_score, 100)

            # Generate completion status
            completed = np.random.choice(
                [0, 1],
                p=[0.15, 0.85]
            )

            interactions.append([
                user_id,
                course_id,
                completed,
                quiz_score,
                position
            ])

    return pd.DataFrame(
        interactions,
        columns=[
            "user_id",
            "course_id",
            "completed",
            "quiz_score",
            "sequence"
        ]
    )


def main():
    """Generate and save all synthetic datasets."""

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    users = create_users()

    courses = create_courses()

    interactions = create_interactions(
        users,
        courses
    )

    # Save users
    users.to_csv(
        PROCESSED_DIR / "users.csv",
        index=False
    )

    # Save courses
    courses.to_csv(
        PROCESSED_DIR / "courses.csv",
        index=False
    )

    # Save interactions
    interactions.to_csv(
        PROCESSED_DIR / "interactions.csv",
        index=False
    )

    print("Synthetic recommendation datasets created successfully!")

    print(f"Users: {len(users)}")
    print(f"Courses: {len(courses)}")
    print(f"Interactions: {len(interactions)}")

    print(
        f"Completed interactions: "
        f"{interactions['completed'].sum()}"
    )

    print(
        f"In-progress interactions: "
        f"{(interactions['completed'] == 0).sum()}"
    )


if __name__ == "__main__":
    main()
