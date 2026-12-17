# Regression Feature Selection and Multicollinearity

Python implementations of linear-regression model selection and feature engineering from the **Statistical Modelling** course (MS in Applied Data Science, University of Chicago, Quarter 1).

The two assignments cover the classic tension in regression modelling: **how many variables to include** (best-subset selection with information criteria) and **what happens when you engineer many more features than observations** (polynomial and interaction terms, then diagnosing multicollinearity).

## Assignments

| # | Folder | Topic | Techniques | Key result |
|---|---|---|---|---|
| HW4 | [`hw4-best-subset-selection`](hw4-best-subset-selection) | Model selection for OLS | Exhaustive best-subset search over 9 predictors (512 models), AIC, BIC, R², adjusted R², train/test RMSE | Compares how each selection criterion tracks out-of-sample RMSE as model size grows |
| HW5 | [`hw5-car-price-feature-engineering`](hw5-car-price-feature-engineering) | Car price regression design matrix | One-hot encoding, squared terms, numeric x numeric, dummy x dummy and dummy x numeric interactions, VIF, correlation and Cramer's V | 205 cars expand from 80 base features to 3,240 candidate features; VIF flags `citympg` (27.9), `highwaympg` (24.4) and `curbweight` (16.4) |

## Repository structure

```
regression-feature-selection-car-prices/
├── hw4-best-subset-selection/
│   ├── best_subset_selection.py
│   ├── data/                      # place synthetic-polynomial.csv here (not tracked)
│   └── README.md
├── hw5-car-price-feature-engineering/
│   ├── feature_engineering.py
│   ├── multicollinearity_analysis.py
│   ├── data/
│   │   ├── CarPrice_Assignment.csv
│   │   └── data_dictionary.xlsx
│   └── README.md
├── requirements.txt
└── README.md
```

## Data

| Assignment | Dataset | Size | Included | Source |
|---|---|---|---|---|
| HW4 | `synthetic-polynomial.csv`: target `y` and predictors `x001`-`x009` | small | No (course-provided) | Course materials |
| HW5 | `CarPrice_Assignment.csv`: 205 cars x 26 columns (specs, body type, engine, fuel system, price) | 27 KB | Yes | Kaggle: `hellbuoy/car-price-prediction` |

Lecture slides and the reference textbook used in the course are not included.

## Setup

```bash
git clone https://github.com/DhanushRamachandran/regression-feature-selection-car-prices.git
cd regression-feature-selection-car-prices
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Each script resolves its data path relative to its own folder, so you can run it from anywhere:

```bash
python hw5-car-price-feature-engineering/feature_engineering.py
python hw5-car-price-feature-engineering/multicollinearity_analysis.py
python hw4-best-subset-selection/best_subset_selection.py   # needs data/synthetic-polynomial.csv
```

## Tech stack

Python, pandas, NumPy, statsmodels, scikit-learn, SciPy, Matplotlib, Seaborn.

## Acknowledgements

Assignments for **Statistical Modelling**, MS in Applied Data Science, University of Chicago. Car price data from the public Kaggle dataset *Car Price Prediction* (`hellbuoy/car-price-prediction`).
