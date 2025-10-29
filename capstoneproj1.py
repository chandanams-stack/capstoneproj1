# capstoneproj1.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import pickle
import json

# Step 1: Load Dataset
df = pd.read_csv(r'C:\Users\Chandana\Downloads\manufacturing_dataset_1000_samples.csv')
print(f"Dataset shape: {df.shape}")
print(df.head())

# Step 2: Drop Timestamp if present
if 'Timestamp' in df.columns:
    df.drop('Timestamp', axis=1, inplace=True)

# Step 3: Handle Missing Values
num_features = df.select_dtypes(include=[np.number]).columns.tolist()
cat_features = df.select_dtypes(include=['object']).columns.tolist()

num_imputer = SimpleImputer(strategy='mean')
cat_imputer = SimpleImputer(strategy='most_frequent')

df[num_features] = num_imputer.fit_transform(df[num_features])
df[cat_features] = cat_imputer.fit_transform(df[cat_features])

# Step 4: Encode Categorical Variables
categorical_features = ['Shift', 'Machine_Type', 'Material_Grade', 'Day_of_Week']
encoder = OneHotEncoder(drop='first', sparse_output=False)

encoded_cat = pd.DataFrame(
    encoder.fit_transform(df[categorical_features]),
    columns=encoder.get_feature_names_out(categorical_features)
)

df = pd.concat([df.drop(categorical_features, axis=1), encoded_cat], axis=1)

# Step 5: Scale Features
scaler = StandardScaler()
X = df.drop('Parts_Per_Hour', axis=1)
y = df['Parts_Per_Hour']

X_scaled = scaler.fit_transform(X)

# Step 6: Split Data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Step 7: Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 8: Evaluate
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {np.sqrt(mse):.3f}")
print(f"R2 Score: {r2:.3f}")

# Step 9: Save Model Files
with open('linear_regression_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('feature_columns.json', 'w') as f:
    json.dump(X.columns.tolist(), f)

print("✅ Model, scaler, and feature columns saved successfully!")
