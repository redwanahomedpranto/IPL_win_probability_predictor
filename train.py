import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
import pickle
import numpy as np


df = pd.read_csv("ipl_data.csv")

X = df.drop(columns=['result'])
y = df['result']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

categorical_cols = ['batting_team', 'bowling_team', 'city']


print("NaN counts in X_train:\n", X_train.isnull().sum())


print("Checking for infinity values in numeric columns before cleaning:")
numeric_cols = X_train.select_dtypes(include=[np.number]).columns
print(np.isinf(X_train[numeric_cols]).sum())


X_train.replace([np.inf, -np.inf], np.nan, inplace=True)
y_train.replace([np.inf, -np.inf], np.nan, inplace=True)


mask = ~X_train.isnull().any(axis=1) & ~y_train.isnull()
X_train = X_train.loc[mask]
y_train = y_train.loc[mask]

print("After cleaning:")
print("NaNs in X_train:", X_train.isnull().sum().sum())
print("Infs in X_train:", np.isinf(X_train[numeric_cols]).sum().sum())
print("NaNs in y_train:", y_train.isnull().sum())
print("Infs in y_train:", np.isinf(y_train).sum())


preprocessor = ColumnTransformer(
    transformers=[
        ('trf', OneHotEncoder(drop='first', sparse_output=False), categorical_cols)
    ],
    remainder='passthrough'
)

pipe = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear'))
])

pipe.fit(X_train, y_train)


with open('pipe.pkl', 'wb') as f:
    pickle.dump(pipe, f)

print("Model training complete and pipeline saved as pipe.pkl")
