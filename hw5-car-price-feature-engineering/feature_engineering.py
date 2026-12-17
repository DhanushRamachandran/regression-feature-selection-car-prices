# -*- coding: utf-8 -*-
"""
Created on Mon Oct 27 19:57:30 2025

@author: Dhanush Ramachandran
"""

# stats HW5 assignment -1 car price prediction

from pathlib import Path
import os
import pandas as pd
import itertools
DATA_DIR = Path(__file__).resolve().parent / "data"

# Optional download via the Kaggle API (credentials are read from ~/.kaggle/kaggle.json
# or the KAGGLE_USERNAME / KAGGLE_KEY environment variables - never hard-code them):
# from kaggle.api.kaggle_api_extended import KaggleApi
# api = KaggleApi()
# api.authenticate()

# print("Downloading dataset...")
# api.dataset_download_files(
#     dataset='hellbuoy/car-price-prediction',
#     path=DATA_DIR,
#     unzip=True
# )
# print("Download complete.")


df = pd.read_csv(DATA_DIR / "CarPrice_Assignment.csv",index_col=False)

print(df)


print("nan values distribution",df.isnull().sum())

# Basic cleaning example (modify as per your cleaning needs)
df = df.dropna()  # example: drop rows with missing values


# Display transposed preview
print(df.T)

df.drop(columns=["car_ID"],inplace=True)
df["brand"] = df["CarName"].apply(lambda x: x.split(" ")[0])


# Generate a summary table of all non-float columns showing each column’s name, data
# type, number of unique values, and the list of unique entries, sorted by the number of
# unique values in descending order.

# Assuming df is your DataFrame
numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
print("Numeric columns:", numeric_cols)

cat_cols = [col for col in df.columns if col not in numeric_cols] 

cat_desc_df = []
for col in cat_cols:
    print("cat col name: ",col)
    print((df[col].describe()))
    cat_desc_df.append(df[col].describe())
    print("------------\n")
    
cat_desc_df = pd.DataFrame(cat_desc_df)
cat_desc_df = cat_desc_df.sort_values(by="unique")
print("Summary Table")
print(cat_desc_df)



# 5. Define two variable lists: one containing categorical features to be converted into dummy
# variables (dummy_cols) and another containing numerical features (numerical_cols) to
# be used directly in the regression model.

# defined already

# numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
# print("Numeric columns:", numeric_cols)

# cat_cols = [col for col in df.columns if col not in numeric_cols]


dummy_cols = cat_cols


# 6. For each categorical (dummy) column, count how many times each category appears in
# the dataset, combine all results into a single DataFrame sorted by variable and frequency,
# and print each record showing the column name, category, and count.

print(cat_desc_df[["count","freq"]].sort_values(by="freq"))

# 7. Create dummy variables for all categorical columns using integer encoding, take the
# logarithm of the target variable price to form y, drop price from the numerical features,
# combine the numerical and dummy variables into a single feature matrix X, and display
# their shapes and a transposed preview of the resulting dataset.

df.drop(columns=["CarName"],inplace=True)
df1=df
df = pd.get_dummies(data=df)

ohe_cols = [col for col in df.columns if col not in df1.columns]


x_cols = list(df.columns)
x_cols.remove("price")
y = df[["price"]]
x = df[x_cols]
print(x.shape)
print(x.T)
cat_cols_dummies = ohe_cols


#9. 
# create squared features

numeric_cols.remove("price")
x_sq = x[numeric_cols] ** 2
x_sq = x_sq.add_suffix("_sq")

# append squared columns to original dataframe
x = pd.concat([x, x_sq], axis=1)

#8. Generate summary statistics for the feature matrix X using a transposed .describe()
# table to view numerical summaries by variable, and display descriptive statistics for the
# log-transformed target variable y to review its central tendency and spread. Plot sideby-side histograms of car prices and their logarithmic transformation to visualize how
# the log transformation reduces skewness and makes the distribution more symmetric for
# linear regression analysis.


# 10.
numerical_col_iter = []
# Generate unique pairwise combinations of numeric columns
for col1, col2 in itertools.combinations(numeric_cols, 2):
    interaction_col_name = f"{col1}_{col2}"
    # Compute interaction term (product of the two columns)
    x[interaction_col_name] = x[col1] * x[col2]
    numerical_col_iter.append(interaction_col_name)



# 11. Create pairwise interaction terms between all one-hot encoded variables without duplication (e.g., avoid A×B and B×A). Store each interaction in a separate column and combine them into the feature matrix efficiently using pd.concat() to prevent DataFrame
# fragmentation. Print the total number of new interaction features created and a sample
# of the column names to verify.

iterated_col_df = (x[numerical_col_iter])

cat_col_iter = []


for col2, col1 in itertools.combinations(ohe_cols,2):
        cat_col_iter_name = f"{col1}_{col2}"
        # Concatenate the categorical values with an underscore separator
        x[cat_col_iter_name] = x[col1]*x[col2]
        print("DOne:   ",cat_col_iter_name)
        cat_col_iter.append(cat_col_iter_name)


print("new column names for interaction terms: ",cat_col_iter)
print("sample of new column names: ",cat_col_iter[:20])


# numerical x categorical interaction- Q 12

num_cat_iter = dict()



for i, col1 in enumerate(ohe_cols):
    for col2 in numeric_cols:
        num_cat_iter_name = f"{col1}_x_{col2}"
        # store in dictionary
        num_cat_iter[num_cat_iter_name] = x[col1]*x[col2]
        print("DOne:   ",num_cat_iter_name)
        

num_cat_int_df = pd.DataFrame(num_cat_iter)

x = pd.concat([x,num_cat_int_df],axis=1,ignore_index=True)

# Q 13

num_cols_tot = len(numeric_cols)
cat_ohe_tot = len(ohe_cols)
num_int_tot = (len(numeric_cols)*(len(numeric_cols)-1))/2
cat_ohe_int_tot = (len(ohe_cols)*(len(ohe_cols)-1))/2
num_cat_ohe_tot = len(numeric_cols)*len(ohe_cols)

tot = num_cols_tot+cat_ohe_tot+num_int_tot+cat_ohe_int_tot+num_cat_ohe_tot
print("total cols: ",tot)
# Q14
print(len(y))
print(len(x))

# Q15