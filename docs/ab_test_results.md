# A/B Test Results

## 1. Objective

The objective of this experiment is to compare two recommendation approaches:

- **Variant A:** Content-Based Filtering
- **Variant B:** Hybrid Recommendation

The experiment uses synthetic learner data generated for the LearnSmart adaptive course recommendation engine.

## 2. Experimental Setup

The experiment used a dataset containing 100 synthetic users.

The users were randomly divided into two groups:

- Variant A: Content-Based Filtering
- Variant B: Hybrid Recommendation

For each evaluated user:

- Only completed course interactions were considered.
- The first 60% of completed interactions were used for training.
- The remaining 40% were used for testing.
- Other users' completed interactions were also included in the training data.

Users with fewer than five completed interactions were excluded from evaluation.

The evaluation metric was Precision@5.

### Precision@5

Precision@5 measures the proportion of relevant courses found among the top five recommendations.

## 3. Experimental Results

| Variant | Users Evaluated | Precision@5 |
|---|---:|---:|
| Content-Based Filtering | 39 | **0.241** |
| Hybrid Recommendation | 46 | 0.226 |
| **Total** | **85** | — |

## 4. Result Analysis

Content-Based Filtering achieved a Precision@5 score of 0.241, while Hybrid Recommendation achieved 0.226.

Content-Based Filtering performed slightly better in this experiment, with a difference of 0.015.

The results indicate that combining collaborative and content-based filtering did not improve recommendation performance in this particular experiment.

Possible areas for improvement include refining recommendation weights, improving learner interaction data and experimenting with different ranking strategies.

## 5. Conclusion

The offline experiment showed that Content-Based Filtering slightly outperformed Hybrid Recommendation on the current synthetic dataset.

However, the difference was small, and the results should not be considered conclusive evidence of better real-world performance.

Neither approach reached the target Precision@5 of 0.6.

Further experimentation using real, anonymized student interaction data is required to assess recommendation quality more reliably.

## 6. Limitations

- The experiment used synthetic learner data rather than actual student records.
- Only 85 of the 100 users met the minimum completed-interaction requirement.
- The experiment was an offline comparison, not a live A/B test with actual learners.
- Results may vary with different datasets, model configurations and recommendation strategies.

The experiment provides a baseline for further development and evaluation of the LearnSmart recommendation engine.