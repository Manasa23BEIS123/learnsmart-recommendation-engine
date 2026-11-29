import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is importable regardless of working directory
BASE_DIR = Path(__file__).resolve().parents[1]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.api.main import cold_start_recommendations
from src.data.pipeline import main as generate_datasets
from src.models.hybrid import HybridRecommendation

COURSES_PATH = BASE_DIR / "data" / "processed" / "courses.csv"
INTERACTIONS_PATH = BASE_DIR / "data" / "processed" / "interactions.csv"
USERS_PATH = BASE_DIR / "data" / "processed" / "users.csv"


st.set_page_config(
    page_title="LearnSmart | Adaptive Learning Dashboard",
    page_icon="ðŸŽ“",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom EdTech styling
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.9rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .main-header p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        color: #DBEAFE;
    }
    .rec-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #2563EB;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    .rec-card-cold {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #0D9488;
        border-radius: 10px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
    }
    .rec-rank {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #2563EB;
    }
    .rec-rank-cold {
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #0D9488;
    }
    .rec-title {
        font-size: 1.12rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.25rem 0 0.5rem 0;
    }
    .badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-id {
        background-color: #EFF6FF;
        color: #1D4ED8;
    }
    .badge-cat {
        background-color: #F1F5F9;
        color: #334155;
    }
    .badge-diff-beginner {
        background-color: #DCFCE7;
        color: #166534;
    }
    .badge-diff-intermediate {
        background-color: #FEF3C7;
        color: #92400E;
    }
    .badge-diff-advanced {
        background-color: #FEE2E2;
        color: #991B1B;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine():
    """Load processed datasets and initialize the existing HybridRecommendation model."""
    if not (COURSES_PATH.exists() and INTERACTIONS_PATH.exists() and USERS_PATH.exists()):
        generate_datasets()

    users_df = pd.read_csv(USERS_PATH)
    courses_df = pd.read_csv(COURSES_PATH)
    interactions_df = pd.read_csv(INTERACTIONS_PATH)

    hybrid_model = HybridRecommendation(
        str(COURSES_PATH),
        str(INTERACTIONS_PATH),
        str(USERS_PATH),
    )
    return users_df, courses_df, interactions_df, hybrid_model


def difficulty_badge_class(difficulty: str) -> str:
    level = str(difficulty).strip().lower()
    if level == "beginner":
        return "badge-diff-beginner"
    if level == "intermediate":
        return "badge-diff-intermediate"
    return "badge-diff-advanced"


def render_recommendation_card(rank: int, course: pd.Series, cold_start: bool = False):
    rank_class = "rec-rank-cold" if cold_start else "rec-rank"
    card_class = "rec-card-cold" if cold_start else "rec-card"
    diff_class = difficulty_badge_class(course["difficulty"])

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="{rank_class}">Recommendation #{rank}</div>
            <div class="rec-title">{course['course_name']}</div>
            <div>
                <span class="badge badge-id">ID: {course['course_id']}</span>
                <span class="badge badge-cat">Category: {course['category']}</span>
                <span class="badge {diff_class}">{course['difficulty']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    users_df, courses_df, interactions_df, hybrid_model = load_engine()

    # Sidebar Branding & Navigation
    with st.sidebar:
        st.markdown("## ðŸŽ“ LearnSmart")
        st.caption("Adaptive Learning Recommendation Engine")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Student Recommendations",
                "Cold-Start Explorer",
                "Dataset Analytics",
                "Recommendation Methods",
            ],
            index=0,
        )

        st.divider()
        st.markdown("**Dataset Snapshot**")
        st.write(f"â€¢ Students: **{len(users_df)}**")
        st.write(f"â€¢ Courses: **{len(courses_df)}**")
        st.write(f"â€¢ Interactions: **{len(interactions_df)}**")

    # Header Banner
    st.markdown(
        """
        <div class="main-header">
            <h1>ðŸŽ“ LearnSmart Adaptive Learning Recommendation Dashboard</h1>
            <p>Personalized course discovery powered by Collaborative Filtering, TF-IDF Content-Based Filtering, and Hybrid Ranking</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top Summary Metric Cards (Live from dataset)
    completed_count = int((interactions_df["completed"] == 1).sum())
    in_progress_count = int((interactions_df["completed"] == 0).sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Students", len(users_df))
    m2.metric("Total Courses", len(courses_df))
    m3.metric("Completed Interactions", completed_count)
    m4.metric("In-Progress Interactions", in_progress_count)

    st.divider()

    # ---------------------------------------------------------
    # SECTION 1: STUDENT PROFILE & PERSONALIZED RECOMMENDATIONS
    # ---------------------------------------------------------
    if page == "Student Recommendations":
        st.subheader("Student Profile & Personalized Top-5 Recommendations")

        student_ids = users_df["user_id"].tolist()
        selected_user_id = st.selectbox(
            "Select Existing Student ID",
            options=student_ids,
            index=0,
            help="Choose a student ID from data/processed/users.csv to view their learning profile and Top-5 hybrid recommendations.",
        )

        student_row = users_df[users_df["user_id"] == selected_user_id].iloc[0]
        student_interactions = interactions_df[
            interactions_df["user_id"] == selected_user_id
        ].merge(courses_df, on="course_id", how="left")

        completed_df = student_interactions[student_interactions["completed"] == 1]
        in_progress_df = student_interactions[student_interactions["completed"] == 0]

        avg_quiz = (
            f"{student_interactions['quiz_score'].mean():.1f}%"
            if not student_interactions.empty
            else "N/A"
        )

        # Student Profile Card & Metrics
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Student ID", student_row["user_id"])
        p2.metric("Primary Interest", student_row["interest"])
        p3.metric("Learning Level", student_row["learning_level"])
        p4.metric("Completed / In-Progress", f"{len(completed_df)} / {len(in_progress_df)}")
        p5.metric("Average Quiz Score", avg_quiz)

        col_left, col_right = st.columns([1.05, 1.15], gap="large")

        with col_left:
            st.markdown("#### Course History")

            st.markdown("**Completed Courses**")
            if completed_df.empty:
                st.info("No completed courses recorded for this student.")
            else:
                st.dataframe(
                    completed_df[
                        ["course_id", "course_name", "category", "difficulty", "quiz_score"]
                    ].rename(
                        columns={
                            "course_id": "Course ID",
                            "course_name": "Course Name",
                            "category": "Category",
                            "difficulty": "Difficulty",
                            "quiz_score": "Quiz Score",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

            st.markdown("**In-Progress Courses**")
            if in_progress_df.empty:
                st.info("No in-progress courses for this student.")
            else:
                st.dataframe(
                    in_progress_df[
                        ["course_id", "course_name", "category", "difficulty", "quiz_score"]
                    ].rename(
                        columns={
                            "course_id": "Course ID",
                            "course_name": "Course Name",
                            "category": "Category",
                            "difficulty": "Difficulty",
                            "quiz_score": "Quiz Score",
                        }
                    ),
                    width="stretch",
                    hide_index=True,
                )

        with col_right:
            st.markdown(f"#### Top-5 Personalized Recommendations for `{selected_user_id}`")
            st.caption(
                "Generated by `HybridRecommendation` (already-completed courses are automatically excluded)."
            )

            rec_ids = hybrid_model.recommend(selected_user_id, top_n=5)

            if not rec_ids:
                st.warning("No new courses available to recommend for this student.")
            else:
                completed_set = set(completed_df["course_id"].tolist())
                for idx, cid in enumerate(rec_ids, start=1):
                    if cid in completed_set:
                        continue
                    course_info = courses_df[courses_df["course_id"] == cid].iloc[0]
                    render_recommendation_card(idx, course_info, cold_start=False)

    # ---------------------------------------------------------
    # SECTION 2: COLD-START RECOMMENDATIONS
    # ---------------------------------------------------------
    elif page == "Cold-Start Explorer":
        st.subheader("New Student Cold-Start Recommendations")
        st.write(
            "Select an interest area and learning level to generate starter recommendations using the existing cold-start recommendation logic."
        )

        c1, c2 = st.columns(2)
        with c1:
            available_interests = sorted(courses_df["interest_group"].dropna().unique().tolist())
            selected_interest = st.selectbox("Select Student Interest", available_interests)
        with c2:
            available_levels = ["Beginner", "Intermediate", "Advanced"]
            selected_level = st.selectbox("Select Learning Level", available_levels)

        cold_start_response = cold_start_recommendations(
            interest=selected_interest,
            learning_level=selected_level,
            top_n=5,
        )

        rec_records = cold_start_response.get("recommendations", [])
        st.markdown(
            f"#### Recommended Starter Courses for **{selected_interest}** ({selected_level})"
        )

        if not rec_records:
            st.warning("No matching starter courses found.")
        else:
            for idx, item in enumerate(rec_records, start=1):
                course_row = courses_df[courses_df["course_id"] == item["course_id"]].iloc[0]
                render_recommendation_card(idx, course_row, cold_start=True)

    # ---------------------------------------------------------
    # SECTION 3: DATASET ANALYTICS
    # ---------------------------------------------------------
    elif page == "Dataset Analytics":
        st.subheader("Dataset Analytics & Distributions")
        st.caption("All charts are computed directly from `data/processed/users.csv`, `courses.csv`, and `interactions.csv`.")

        chart_col1, chart_col2 = st.columns(2, gap="large")

        with chart_col1:
            st.markdown("#### Course Completion Distribution")
            completion_counts = (
                interactions_df["completed"]
                .map({1: "Completed", 0: "In Progress"})
                .value_counts()
                .rename_axis("Status")
                .reset_index(name="Interactions")
            )
            st.bar_chart(completion_counts, x="Status", y="Interactions", color="#2563EB")
            st.dataframe(completion_counts, width="stretch", hide_index=True)

        with chart_col2:
            st.markdown("#### Student Learning-Level Distribution")
            level_order = ["Beginner", "Intermediate", "Advanced"]
            level_counts = (
                users_df["learning_level"]
                .value_counts()
                .reindex(level_order, fill_value=0)
                .rename_axis("Learning Level")
                .reset_index(name="Students")
            )
            st.bar_chart(level_counts, x="Learning Level", y="Students", color="#0D9488")
            st.dataframe(level_counts, width="stretch", hide_index=True)

        st.divider()

        st.markdown("#### Course Category Distribution")
        category_counts = (
            courses_df["category"]
            .value_counts()
            .rename_axis("Category")
            .reset_index(name="Course Count")
        )
        cat_col1, cat_col2 = st.columns([1.4, 1], gap="large")
        with cat_col1:
            st.bar_chart(category_counts, x="Category", y="Course Count", color="#4F46E5")
        with cat_col2:
            st.dataframe(category_counts, width="stretch", hide_index=True)

    # ---------------------------------------------------------
    # SECTION 4: RECOMMENDATION METHODS EXPLANATION
    # ---------------------------------------------------------
    elif page == "Recommendation Methods":
        st.subheader("How LearnSmart Recommendation Methods Work")

        m_col1, m_col2 = st.columns(2, gap="large")

        with m_col1:
            st.markdown("### 1. Collaborative Filtering (`src/models/collaborative.py`)")
            st.info(
                """
                - **Data Used:** Filters `interactions.csv` for completed courses (`completed == 1`) and builds a userâ€“course pivot matrix filled with `quiz_score` values.
                - **Similarity Metric:** Computes pairwise **cosine similarity** across student quiz-score vectors to identify the top 10 most similar peers.
                - **Scoring:** Aggregates peer quiz scores weighted by user similarity (`similarity_score * quiz_score`), excluding courses the target student has already completed.
                """
            )

            st.markdown("### 3. Hybrid Recommendation (`src/models/hybrid.py`)")
            st.info(
                """
                - **Candidate Filtering:** Starts with all courses in `courses.csv` not yet completed by the target student.
                - **Weighted Rank Fusion:** Combines ranked outputs from Collaborative Filtering (`0.45 * (10 - rank)`) and Content-Based Filtering (`0.35 * (10 - rank)`).
                - **Profile Alignment Boost:** Adds `+1.5` if the course `interest_group` matches the student's `interest` and `+0.5` if the course `difficulty` matches their `learning_level`.
                """
            )

        with m_col2:
            st.markdown("### 2. Content-Based Filtering (`src/models/content_based.py`)")
            st.info(
                """
                - **Feature Engineering:** Combines each course's `category`, `interest_group` (weighted twice), and `difficulty` into a text representation.
                - **Vectorization & Similarity:** Applies **TF-IDF** (`ngram_range=(1, 2)`, `sublinear_tf=True`) and computes cosine similarity across courses against the student's completed courses.
                - **Adaptive Difficulty Bonus:** Infers preferred difficulty from the student's mean quiz score (`>= 85` Advanced, `>= 75` Intermediate, else Beginner) and adds a `+0.15` score boost to matching difficulty courses.
                """
            )

            st.markdown("### 4. Cold-Start Recommendation (`src/api/main.py`)")
            st.info(
                """
                - **Purpose:** Serves new students who have zero completed course interactions in `interactions.csv`.
                - **Filtering Logic:** Filters `courses.csv` by matching `interest_group` (case-insensitive) to the student's selected interest.
                - **Difficulty Prioritization:** Narrows results to courses matching the selected `learning_level` (`Beginner`, `Intermediate`, or `Advanced`) when available, returning up to `top_n` starter courses.
                """
            )


if __name__ == "__main__":
    main()
    
