# HW4 - Best-Subset Selection for Linear Regression

## Objective

Given a target `y` and nine candidate predictors (`x001`-`x009`), find out which subset of predictors gives the best linear model, and check whether in-sample selection criteria agree with out-of-sample performance.

## Approach

1. **Train/test split**: 80/20 (`random_state=42`).
2. **Exhaustive search**: fit an OLS model (`statsmodels`) for every subset of the 9 predictors, from the intercept-only model up to all 9 (2^9 = 512 models).
3. **Record per model**: AIC, BIC, R², adjusted R², training RMSE and test RMSE.
4. **Rank** the models by each criterion (Q3-Q6).
5. **Visualise**:
   - each metric vs. model size (Q7), showing R² always rising while AIC/BIC/adjusted R² penalise extra terms;
   - test RMSE vs. each criterion (Q8), showing which criterion best tracks generalisation error.

## Results

The script prints the ranked tables and shows the two plot grids when run. The dataset is course-provided and not included here, so no outputs are reproduced in this README.

## How to run

1. Place the course file `synthetic-polynomial.csv` (columns `y, x001, ..., x009`) in `data/`.
2. From the repository root:

```bash
python hw4-best-subset-selection/best_subset_selection.py
```
