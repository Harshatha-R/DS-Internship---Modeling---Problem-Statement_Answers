#!/usr/bin/env python
# coding: utf-8

# In[1]:


# modeling_pipeline.py
# ML modeling pipeline for "DS Internship - Modeling - Data.xlsx"
# Requirements: pandas, numpy, statsmodels, scikit-learn, openpyxl, matplotlib, seaborn

import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
import matplotlib.pyplot as plt
import seaborn as sns
import os

RANDOM_STATE = 42

def mape(y_true, y_pred):
    # Avoid division by zero: if true==0, exclude or add small epsilon
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mask = y_true != 0
    if not mask.any():
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def load_data(path):
    df = pd.read_excel(path)  # update filename if needed
    return df

def basic_cleaning(df):
    # Lowercase columns, strip whitespace
    df.columns = [c.strip() for c in df.columns]
    # Convert possible date fields (if any)
    for col in df.columns:
        if 'date' in col.lower() or 'open' in col.lower():
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
            except Exception:
                pass
    return df

def encode_and_select_features(df, target_col, drop_cols=None, cat_threshold=20):
    """
    - Drop drop_cols
    - Automatically one-hot encode categorical columns with few levels
    - Return dataframe X, y and list of feature names
    """
    df = df.copy()
    if drop_cols:
        for c in drop_cols:
            if c in df.columns:
                df.drop(columns=c, inplace=True)
    # target
    y = df[target_col].astype(float)
    X = df.drop(columns=[target_col])
    # Choose columns to encode: object or category, but not datetime
    cat_cols = [c for c in X.columns if X[c].dtype == 'object' or str(X[c].dtype).startswith('category')]
    # Filter out columns with too many unique values (IDs)
    cat_cols = [c for c in cat_cols if X[c].nunique() <= cat_threshold]
    numeric_cols = [c for c in X.columns if c not in cat_cols]
    # one-hot encode cat cols
    if cat_cols:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
    # ensure everything numeric
    X = X.select_dtypes(include=[np.number]).fillna(0)
    return X, y

def calculate_vif(X, thresh=10.0):
    Xv = X.copy()
    Xv['__const__'] = 1
    vif_data = []
    for i, col in enumerate(Xv.columns[:-1]):  # exclude const last
        try:
            vif = variance_inflation_factor(Xv.values, i)
        except Exception:
            vif = np.nan
        vif_data.append((col, vif))
    vif_df = pd.DataFrame(vif_data, columns=['feature', 'VIF']).sort_values('VIF', ascending=False)
    return vif_df

def backward_elimination(X, y, significance_level=0.05):
    X_be = X.copy()
    X_be = sm.add_constant(X_be)
    while True:
        model = sm.OLS(y, X_be).fit()
        pvalues = model.pvalues.drop('const', errors='ignore')
        if pvalues.empty:
            break
        max_p = pvalues.max()
        if max_p > significance_level:
            feature_to_remove = pvalues.idxmax()
            print(f"Removing {feature_to_remove} with p-value {max_p:.4f}")
            X_be = X_be.drop(columns=[feature_to_remove])
        else:
            break
    final_model = sm.OLS(y, X_be).fit()
    return final_model, X_be.columns.tolist()

def fit_and_evaluate(X_train, X_test, y_train, y_test):
    # Fit OLS on X_train (with statsmodels)
    X_train_sm = sm.add_constant(X_train)
    lm_sm = sm.OLS(y_train, X_train_sm).fit()
    # Predict
    X_test_sm = sm.add_constant(X_test)
    preds = lm_sm.predict(X_test_sm)
    # Metrics
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    mape_val = mape(y_test, preds)
    metrics = {'MAE': mae, 'RMSE': rmse, 'R2': r2, 'MAPE': mape_val}
    return lm_sm, preds, metrics

def save_report(output_path, model, metrics, coef_df, vif_df, residuals_df, worst_preds_df):
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        # Model summary as text
        summary_str = model.summary().as_text()
        pd.DataFrame([summary_str]).to_excel(writer, sheet_name='model_summary', index=False, header=False)
        # Metrics
        pd.DataFrame([metrics]).T.rename(columns={0: 'value'}).to_excel(writer, sheet_name='metrics')
        # Coefficients
        coef_df.to_excel(writer, sheet_name='coefficients', index=False)
        # VIF
        vif_df.to_excel(writer, sheet_name='VIF', index=False)
        # Residuals
        residuals_df.to_excel(writer, sheet_name='residuals', index=False)
        # Worst predictions
        worst_preds_df.to_excel(writer, sheet_name='worst_predictions', index=False)

def main():
    # 1) load
    path = "DS Internship - Modeling - Data.xlsx"  # make sure file is present in same dir
    if not os.path.exists(path):
        raise FileNotFoundError(f"Put '{path}' in same folder as this script or update path.")
    df = load_data(path)
    df = basic_cleaning(df)
    # Identify target column name (commonly 'Sales' or similar). Update if different.
    # If you have different name, change target_col accordingly.
    target_col_candidates = [c for c in df.columns if 'sale' in c.lower() or 'sales' in c.lower() or 'avg' in c.lower()]
    if not target_col_candidates:
        raise ValueError("No obvious sales column found. Please set target_col variable manually.")
    target_col = target_col_candidates[0]
    print("Using target column:", target_col)
    # Drop obviously irrelevant columns (IDs, names) — you can customize
    drop_cols = [c for c in df.columns if 'id' in c.lower() or 'name' in c.lower() or 'address' in c.lower()]
    # 2) feature engineering & encode
    X, y = encode_and_select_features(df, target_col=target_col, drop_cols=drop_cols)
    # 3) train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    # 4) VIF before selection
    vif_before = calculate_vif(X_train)
    print("Top VIFs (before):\n", vif_before.head(10))
    # 5) Backward elimination (uses p-values)
    be_model, be_features = backward_elimination(X_train, y_train, significance_level=0.05)
    print(be_model.summary())
    # 6) Evaluate BE model on test set (keep same features)
    X_test_be = X_test.reindex(columns=[c for c in be_features if c!='const'], fill_value=0)
    X_train_be = X_train.reindex(columns=[c for c in be_features if c!='const'], fill_value=0)
    final_model, preds, metrics = fit_and_evaluate(X_train_be, X_test_be, y_train, y_test)
    print("Metrics on test set:", metrics)
    # 7) VIF after selection
    vif_after = calculate_vif(X_train_be)
    print("Top VIFs (after):\n", vif_after.head(10))
    # 8) Residual analysis dataframes
    residuals = y_test - preds
    residuals_df = pd.DataFrame({
        'actual': y_test,
        'predicted': preds,
        'residual': residuals,
        'abs_pct_error': np.abs((y_test - preds) / y_test.replace(0, np.nan)) * 100
    }).reset_index(drop=True)
    worst_preds = residuals_df.sort_values(by='abs_pct_error', ascending=False).head(20)
    # 9) coefficients
    coef = final_model.params.reset_index()
    coef.columns = ['feature', 'coefficient']
    # 10) Save report
    output_file = "model_report.xlsx"
    save_report(output_file, final_model, metrics, coef, vif_after, residuals_df, worst_preds)
    print(f"Report saved to {output_file}")

    # Optional: Save diagnostic plots
    try:
        plt.figure(figsize=(8,6))
        sns.scatterplot(x=preds, y=residuals)
        plt.axhline(0, color='red', linestyle='--')
        plt.xlabel('Predicted')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted')
        plt.tight_layout()
        plt.savefig("residuals_vs_predicted.png")
        plt.close()

        plt.figure(figsize=(8,6))
        sns.histplot(residuals, kde=True)
        plt.title('Residuals Distribution')
        plt.tight_layout()
        plt.savefig("residuals_hist.png")
        plt.close()
        print("Diagnostic plots saved (residuals_vs_predicted.png, residuals_hist.png)")
    except Exception as e:
        print("Could not save plots:", e)

if __name__ == "__main__":
    main()


# In[ ]:




