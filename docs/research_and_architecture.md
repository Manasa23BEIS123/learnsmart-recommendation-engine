# Research and Architecture

## 1. Research Review

Three references were reviewed to understand recommender-system techniques, evaluation, and practical system design.

### Reference 1 — Recommender Systems: The Textbook

**Author:** Charu C. Aggarwal  
**Publisher:** Springer  
**Year:** 2016  
**Link:** https://doi.org/10.1007/978-3-319-29659-3

This reference covers collaborative filtering, content-based recommendation, hybrid recommendation, and recommender-system evaluation.

**Relevance to this project:**  
The project combines collaborative filtering and content-based filtering in a hybrid architecture. The reference helped guide the selection of these established recommendation approaches and the use of ranking-based evaluation.

### Reference 2 — Neural Collaborative Filtering

**Authors:** Xiangnan He, Lizi Liao, Hanwang Zhang, Liqiang Nie, Xia Hu, Tat-Seng Chua  
**Conference:** WWW 2017  
**Year:** 2017  
**Link:** https://doi.org/10.1145/3038912.3052569

This research investigates collaborative filtering using neural models to learn user-item interaction patterns.

**Relevance to this project:**  
The paper provided background on collaborative recommendation and user-item interaction modelling. This project uses a simpler neighborhood-based approach because the current dataset is small and the objective is to build an interpretable recommendation prototype.

### Reference 3 — Recommender Systems Handbook

**Editors:** Francesco Ricci, Lior Rokach, Bracha Shapira  
**Edition:** 3rd Edition  
**Publisher:** Springer  
**Year:** 2022  
**Link:** https://doi.org/10.1007/978-1-0716-2197-4

The handbook provides an overview of classical and modern recommender-system techniques, including collaborative filtering, content-based methods, implicit feedback, neural recommendation, context-aware methods, and recommendation evaluation.

**Relevance to this project:**  
It supported the overall architecture selection and highlighted the importance of evaluation, personalization, and handling practical recommendation challenges.

## 2. Problem Definition

LearnSmart requires an adaptive learning system that recommends suitable next courses for students.

The recommendation should consider:

- Previous completed courses
- Quiz scores
- Student interest
- Learning level
- Course characteristics
- Course sequence

The system must support both existing students and new students without interaction history.

## 3. Proposed Architecture

```text
                  Student
                     |
                     v
              FastAPI REST API
                     |
             +-------+-------+
             |               |
             v               v
        Existing User    New User
             |               |
             v               v
       Hybrid Model      Cold-Start
             |            Strategy
             |               |
     +-------+-------+       |
     |       |       |       |
     v       v       v       v
   CF      Content  User   Course
   Model   Model   Profile Catalog
     \       |       /        |
      \      |      /         |
       +-----+-----+----------+
             |
             v
       Ranked Courses
             |
             v
          Response