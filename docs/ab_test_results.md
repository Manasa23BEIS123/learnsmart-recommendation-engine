# A/B Test Results

## Objective

The purpose of the A/B test is to compare the performance of:

- Variant A: Content-Based Filtering
- Variant B: Hybrid Recommendation

The experiment was conducted using the 100 synthetic sample users created for the LearnSmart recommendation engine.

## Experimental Setup

The 100 users were divided into two groups:

- Variant A: 50 users
- Variant B: 50 users

For each user, the interaction history was divided sequentially:

- First 60% of interactions were used for training.
- Remaining 40% of interactions were used for testing.

The evaluation metric was Precision@5.

### Precision@5

Precision@5 measures the proportion of relevant courses present in the top five recommended courses.

## Results

| Variant | Users | Precision@5 |
|---|---:|---:|
| Content-Based Filtering | 50 | 0.508 |
| Hybrid Recommendation | 50 | 0.780 |

## Result Analysis

The Hybrid Recommendation model achieved a Precision@5 of 0.780, compared with 0.508 for the Content-Based Filtering model.

Therefore, the Hybrid model performed better in this offline experiment.

The hybrid approach combines collaborative filtering, content-based filtering, user profile information, and sequential course information to produce recommendations.

## Conclusion

Based on the offline A/B test using 100 synthetic users, the Hybrid Recommendation model was the better-performing variant.

The experiment supports using the Hybrid model as the primary recommendation approach for this project.

## Note

The experiment uses synthetic recommendation data because the provided training files did not contain student-course interaction history, course completion records, or quiz-score data required for evaluating a course recommendation system.