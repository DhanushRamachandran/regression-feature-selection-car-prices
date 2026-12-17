import pandas as pd
import numpy as np
import scipy
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor
from pathlib import Path
# find if there is multi collinearity in the dataset
def calculate_vif(dataframe):
    """
    Calculate Variance Inflation Factor (VIF) for each feature in the dataframe.

    Parameters:
    dataframe (pd.DataFrame): The input dataframe containing features.

    Returns:
    pd.DataFrame: A dataframe with features and their corresponding VIF values.
    """
    vif_data = pd.DataFrame()
    vif_data["feature"] = dataframe.columns
    vif_data["VIF"] = [variance_inflation_factor(dataframe.values, i) for i in range(dataframe.shape[1])]
    return vif_data 

def calc_collinearity(dataframe, threshold=5.0):
    # collinearity inference from VIF
    # calculate collinearity among features
    vif_df = calculate_vif(dataframe)
    high_vif = vif_df[vif_df["VIF"] > threshold]
    return high_vif

def calc_numeric_colinearity(dataframe, threshold=0.8):
    # calculate correlation matrix
    corr_matrix = dataframe.corr().abs()
    # select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    # find features with correlation greater than threshold
    # heatmap of correlation matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
    plt.xticks(rotation=45)
    plt.title("Numeric Feature Correlation Matrix")
    plt.show()
    return corr_matrix 

def calc_categorical_colinearity(dataframe, threshold=0.8):
    # calculate Cramer's V for categorical features
    def cramers_v(x, y):
        confusion_matrix = pd.crosstab(x, y)
        chi2 = scipy.stats.chi2_contingency(confusion_matrix)[0]
        n = confusion_matrix.sum().sum()
        phi2 = chi2 / n
        r, k = confusion_matrix.shape
        phi2corr = max(0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
        rcorr = r - ((r - 1) ** 2) / (n - 1)
        kcorr = k - ((k - 1) ** 2) / (n - 1)

        # visualiza categorical correlation matrix
        plt.figure(figsize=(8, 6))
        sns.heatmap(confusion_matrix, annot=True, cmap='Blues')
        plt.show()
        return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))


    categorical_cols = dataframe.select_dtypes(include=['object', 'category']).columns
    to_drop = []
    for i in range(len(categorical_cols)):
        for j in range(i + 1, len(categorical_cols)):
            v = cramers_v(dataframe[categorical_cols[i]], dataframe[categorical_cols[j]])
            if v > threshold:
                to_drop.append(categorical_cols[j])
    # get matrix of categorical correlation
    cat_corr_matrix = pd.DataFrame(index=categorical_cols, columns=categorical_cols)
    for i in range(len(categorical_cols)):
        for j in range(len(categorical_cols)):
            cat_corr_matrix.iloc[i, j] = cramers_v(dataframe[categorical_cols[i]], dataframe[categorical_cols[j]])
    print("Categorical Correlation Matrix:\n", cat_corr_matrix)

    return cat_corr_matrix,list(set(to_drop))

if __name__ == "__main__":
    data = pd.read_csv(Path(__file__).resolve().parent / "data" / "CarPrice_Assignment.csv")
    print(data.columns)
    features = data.select_dtypes(include=[np.number]).drop(columns=["price"])
    feature_vif = calculate_vif(features)
    # print sorted vif values
    feature_vif = feature_vif.sort_values(by="VIF", ascending=False)
    print("VIF values:\n", feature_vif)
    # plot bar chart of vif values and features
    plt.figure(figsize=(8, 6))
    sns.barplot(x="feature", y="VIF", data=feature_vif)
    plt.title("Variance Inflation Factor (VIF) for Features")
    plt.xticks(rotation=45)
    plt.show()

    numerical_collinearity = calc_numeric_colinearity(features)
    print("Highly correlated numeric features to drop:\n", calc_numeric_colinearity(features))
    
    categorical_features = data.select_dtypes(include=['object', 'category'])
    cat_correlation_matrix, to_drop = calc_categorical_colinearity(categorical_features)
    
    print("Highly correlated categorical features to drop:\n", calc_categorical_colinearity(categorical_features))



