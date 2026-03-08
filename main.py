"""
House Prices Prediction (Regression)
Model: CatBoostRegressor
Features: Automated numerical feature selection
Metric: Mean Absolute Error (MAE)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
from catboost import CatBoostRegressor
import numpy as np

df = pd.read_csv('train.csv')

print(df.info())
print(df.isna().sum())

X = df.select_dtypes(include=[np.number]).drop(columns=['SalePrice', 'Id'], errors='ignore')
X = X.fillna(X.median())
y = df['SalePrice']



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = CatBoostRegressor(iterations=1000, learning_rate=0.05, depth=6, verbose=100)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"mean error: {mean_absolute_error(y_test, pred)}")

importances = model.get_feature_importance(prettified=True)

print("--")
print(importances.head(15))
