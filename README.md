# LearnSmart Adaptive Learning Recommendation Engine

An adaptive learning recommendation engine built for LearnSmart EdTech. The system recommends relevant courses to students using a hybrid recommendation approach that combines collaborative filtering, content-based filtering, user profile information, and sequential learning patterns.

## Project Objective

The goal is to recommend suitable next courses based on:

- Courses previously completed by a student
- Quiz performance
- Student learning level
- Student interests
- Course characteristics
- Learning sequence patterns

The project also provides a REST API using FastAPI and compares recommendation approaches through an offline A/B test.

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