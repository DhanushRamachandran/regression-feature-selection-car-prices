# HW5 - Car Price Regression: Feature Engineering and Multicollinearity

## Objective

Prepare a rich design matrix for predicting car prices (U.S. market entry case study) and diagnose the multicollinearity that comes with it.

## Approach

**`feature_engineering.py`**

1. Load `CarPrice_Assignment.csv` (205 cars, 26 columns), check missing values, drop `car_ID`, extract `brand` from `CarName`.
2. Summarise categorical columns (count, unique values, top category, frequency).
3. One-hot encode all categorical columns, giving a base feature matrix of **205 x 80**.
4. Add squared terms for every numeric feature.
5. Add pairwise interactions: numeric x numeric, dummy x dummy (no duplicates) and dummy x numeric (combined with `pd.concat` to avoid fragmentation).
6. Count the resulting features: **3,240 candidate features for 205 observations**, a clear p >> n setting.

**`multicollinearity_analysis.py`**

1. Variance Inflation Factor (VIF) for each numeric feature, with a bar chart.
2. Absolute Pearson correlation heatmap for numeric features.
3. Cramer's V (bias-corrected) matrix for categorical features.

## Results

VIF of the numeric features (as computed by the script, top entries):

| Feature | VIF |
|---|---|
| citympg | 27.9 |
| highwaympg | 24.4 |
| curbweight | 16.4 |
| carlength | 9.7 |
| horsepower | 8.5 |
| wheelbase | 8.4 |
| enginesize | 6.9 |
| carwidth | 5.7 |

Numeric pairs with |r| > 0.8 include `citympg`-`highwaympg` (0.971), `wheelbase`-`carlength` (0.875), `carlength`-`curbweight` (0.878), `carwidth`-`curbweight` (0.867), `curbweight`-`enginesize` (0.851), `carlength`-`carwidth` (0.841), `enginesize`-`horsepower` (0.810) and `horsepower`-`citympg` (0.801).

**Takeaway**: fuel-economy and size/weight variables carry largely redundant information. Without regularisation or feature pruning, the expanded 3,240-feature matrix would give unstable OLS coefficients.

## Data

`data/CarPrice_Assignment.csv` from the public Kaggle dataset `hellbuoy/car-price-prediction`, with column definitions in `data/data_dictionary.xlsx`. The script contains an optional, commented-out Kaggle API download. Credentials are read from `~/.kaggle/kaggle.json` or environment variables and are never stored in the repo.

## How to run

```bash
python hw5-car-price-feature-engineering/feature_engineering.py
python hw5-car-price-feature-engineering/multicollinearity_analysis.py
```
