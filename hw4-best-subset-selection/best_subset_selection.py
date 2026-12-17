"""Statistical Modelling - HW4: best-subset selection for linear regression.

Fits OLS on every subset of 9 predictors (2^9 = 512 models), records AIC, BIC,
R-squared, adjusted R-squared and train/test RMSE, and plots how each criterion
relates to model size and to out-of-sample error.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split
import itertools
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error
import warnings
import matplotlib.pyplot as plt
import seaborn as sns

warnings.simplefilter(action='ignore', category=FutureWarning)

# load data
from pathlib import Path
DATA_PATH = Path(__file__).resolve().parent / "data" / "synthetic-polynomial.csv"  # course-provided, not tracked
yX = pd.read_csv(DATA_PATH)
y, X = yX[["y"]], yX[["x001","x002","x003","x004",
"x005","x006","x007","x008","x009"]]
n, p = X.shape


print("------------Q1 Answered--------------")
# split data between train and test
test_size = 0.2
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)


print("------------Q2 Answered--------------")

results = []
for k in range(0, p + 1):
    if k==0:
        # training estimation/evaluation
        X_train_subset = sm.add_constant([1] * len(y_train))
        model = sm.OLS(y_train, X_train_subset).fit()
        aic, bic, rsquared, rsquared_adj = model.aic, model.bic, model.rsquared, model.rsquared_adj
        yp_train = model.predict(X_train_subset)
        rmse_train = np.sqrt(mean_squared_error(y_train, yp_train))
        # testing evaluation
        X_test_subset = sm.add_constant([1] * len(y_test))
        yp_test = model.predict(X_test_subset)
        rmse_test = np.sqrt(mean_squared_error(y_test, yp_test))
# collect results
        results.append((k, '1', aic, bic, rsquared,rsquared_adj,rmse_train,rmse_test))
    else:
        for combo in itertools.combinations(range(p), k):
            # training estimation/evaluation
            cols = X.columns[list(combo)]
            X_train_subset = X_train[cols]
            X_train_subset = sm.add_constant(X_train_subset)
            model = sm.OLS(y_train, X_train_subset).fit()
            aic, bic, rsquared, rsquared_adj = model.aic, model.bic, model.rsquared, model.rsquared_adj
            yp_train = model.predict(X_train_subset)
            rmse_train = np.sqrt(mean_squared_error(y_train, yp_train))
            # testing evaluation
            X_test_subset = X_test[cols]
            X_test_subset = sm.add_constant(X_test_subset)
            yp_test = model.predict(X_test_subset)
            rmse_test = np.sqrt(mean_squared_error(y_test, yp_test))
            results.append((k,'+'.join(cols),aic,bic,rsquared,rsquared_adj,rmse_train,rmse_test))

# convert results into dataframe
results = pd.DataFrame(results,
columns=['Subset Size',
'Variables',
'AIC',
'BIC',
'R-squared',
'Adj R-squared',
'RMSE Training',
'RMSE Testing'])


print("--------------Q3 answered--------------")
results_by_adj_r2 = (results.sort_values(by="Adj R-squared",ascending=False))
print(results_by_adj_r2)

print("--------------Q4 answered--------------")
results_by_BIC = (results.sort_values(by="BIC",ascending=False))
print(results_by_BIC)

print("--------------Q5 answered--------------")
results_by_AIC = (results.sort_values(by="AIC",ascending=False))
print(results_by_AIC)


print("--------------Q6 answered--------------")
results_by_R_squared = (results.sort_values(by="R-squared",ascending=False))
print(results_by_R_squared)


print("--------------Q7 Refer Plots--------------")

metrics = ['AIC', 'BIC',  'R-squared', 'Adj R-squared', 'RMSE Training', 'RMSE Testing']

fig, axes = plt.subplots(3, 2, figsize=(14, 12))
axes = axes.flatten()

# Scatter plot each metric against model size
for i, metric in enumerate(metrics):
    sns.scatterplot(
        data=results,
        x='Subset Size',          
        y=metric,         
        ax=axes[i],
        alpha=0.6
    )
    axes[i].set_title(f'{metric} vs Model Size')
    axes[i].set_xlabel('Model Size')
    axes[i].set_ylabel(metric)

plt.tight_layout()
plt.show()


print("------------Q8 Refer Plot-------------")

metrics = ['AIC', 'BIC', 'R-squared', 'Adj R-squared']

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
axes = axes.flatten()

for i, metric in enumerate(metrics):
    sns.scatterplot(
        data=results,
        x=metric,
        y='RMSE Testing',
        ax=axes[i],
        alpha=0.6
    )
    axes[i].set_title(f'RMSE_test vs {metric}')
    axes[i].set_xlabel(metric)
    axes[i].set_ylabel('RMSE_test')

plt.tight_layout()
plt.show()

    