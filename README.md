# LearnSmart Adaptive Learning Recommendation Engine

An adaptive learning recommendation engine developed for LearnSmart EdTech. The system recommends relevant next courses to students using a hybrid recommendation approach that combines collaborative filtering, content-based filtering, student profiles, and sequential learning patterns.

## Project Objective

The objective is to recommend suitable courses based on:

- Previously completed courses
- Quiz performance
- Student learning level
- Student interests
- Course characteristics
- Learning sequence patterns

The project also provides REST API endpoints using FastAPI and evaluates recommendation approaches through an offline A/B test.

## Key Features

- **Collaborative Filtering:** Identifies students with similar learning patterns and recommends courses based on their interactions.
- **Content-Based Filtering:** Recommends courses based on course categories, difficulty levels, and student interests.
- **Hybrid Recommendation:** Combines collaborative and content-based recommendation scores to generate ranked results.
- **Cold-Start Recommendations:** Provides recommendations using student interests and learning levels when historical interaction data is unavailable.
- **Quiz Performance:** Uses quiz scores as an additional signal when generating recommendations.
- **Sequential Learning Patterns:** Considers students' previous course completion sequences.
- **REST API:** Provides recommendation functionality through FastAPI.
- **Offline A/B Testing:** Compares content-based and hybrid recommendation approaches.

## Project Architecture

```text
Student
   |
   v
FastAPI Recommendation API
   |
   v
Hybrid Recommendation Engine
   |
   +----------------------+
   |                      |
   v                      v
Collaborative         Content-Based
Filtering             Filtering
   |                      |
   +----------+-----------+
              |
              v
        User Profile
              |
              v
     Sequential Signals
              |
              v
       Ranked Courses
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core development |
| Pandas | Data processing and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | TF-IDF, cosine similarity, and data splitting |
| FastAPI | REST API development |
| Uvicorn | Running the API server |
| Pytest | Unit testing |
| Git and GitHub | Version control |

## Project Structure

```text
learnsmart-recommendation-engine/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│   ├── ab_test_results.md
│   └── research_and_architecture.md
│
├── src/
│   ├── api/
│   │   └── main.py
│   │
│   ├── data/
│   │   └── pipeline.py
│   │
│   ├── evaluation/
│   │   ├── ab_test.py
│   │   └── metrics.py
│   │
│   └── models/
│       ├── collaborative.py
│       ├── content_based.py
│       └── hybrid.py
│
├── tests/
│   └── diagnose_recommendations.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset

The project currently uses synthetically generated student-course interaction data for development and evaluation.

The processed dataset includes:

- 100 students
- 20 courses
- 682 student-course interactions
- 567 completed interactions
- 115 in-progress interactions

The data includes student interests, learning levels, course information, completion status, and quiz scores.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-github-repository-url>
cd learnsmart-recommendation-engine
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Generate the dataset

```bash
python -m src.data.pipeline
```

### 6. Run the recommendation API

```bash
uvicorn src.api.main:app --reload
```

The API will be available at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

## API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Checks API availability |
| `/recommend/{user_id}` | GET | Generates personalized course recommendations |
| `/recommend/cold-start` | GET | Generates recommendations using student interests and learning level |

### Example Requests

**Personalized recommendation:**

```text
GET /recommend/U001?top_n=5
```

**Cold-start recommendation:**

```text
GET /recommend/cold-start?interest=Programming&learning_level=Beginner&top_n=5
```

## Model Evaluation

The project compares two recommendation approaches using an offline A/B testing process.

| Recommendation Approach | Users Evaluated | Precision@5 |
|---|---:|---:|
| Content-Based Filtering (A) | 39 | 0.241 |
| Hybrid Recommendation (B) | 46 | 0.226 |

**Observation:** Content-based filtering performed slightly better than the hybrid approach in the current evaluation.

The target Precision@5 is 0.6. The current results indicate that further improvements are needed.

Detailed evaluation results are available in `docs/ab_test_results.md`.

## Limitations

- The current dataset is synthetic and may not fully represent real student learning behaviour.
- Recommendation accuracy needs further improvement.
- The A/B test is an offline evaluation rather than a live experiment with actual students.
- Additional real-world interaction data is needed to evaluate the system's performance more reliably.

## Future Improvements

- Improve recommendation accuracy and achieve the target Precision@5.
- Evaluate the system using real student interaction data.
- Improve cold-start recommendations.
- Introduce more advanced hybrid recommendation techniques.
- Conduct live A/B testing with students.
- Add further personalization based on learning progress and feedback.

## Conclusion

The LearnSmart Adaptive Learning Recommendation Engine demonstrates how collaborative filtering, content-based filtering, and student learning information can be combined to generate personalized course recommendations. The project provides a foundation for an adaptive learning platform that can be further improved using real-world student data and model optimization.
