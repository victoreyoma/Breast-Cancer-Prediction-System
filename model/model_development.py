# /model/model_development.py

import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset
# Using the direct URL from UCI Machine Learning Repository (clean source)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
column_names = ['id', 'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 
                'smoothness_mean', 'compactness_mean', 'concavity_mean', 'concave_points_mean', 
                'symmetry_mean', 'fractal_dimension_mean'] 
# (The dataset has 32 columns, but we only need to name the first few correctly for this project)

try:
    # Read only the first 12 columns to simplify, then filter what we need
    df = pd.read_csv(url, header=None, usecols=range(12), names=column_names)
    print("Dataset loaded successfully.")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()

# 2. Feature Selection
# Selected 5 features + target
features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'area_mean', 'smoothness_mean']
target = 'diagnosis'

df = df[features + [target]]

# 3. Data Preprocessing

# a. Encoding Target Variable (M -> 1, B -> 0)
le = LabelEncoder()
df['diagnosis'] = le.fit_transform(df['diagnosis'])
# Note: Malignant (M) usually becomes 1, Benign (B) becomes 0. 
# We can verify: le.classes_ will show ['B', 'M'] -> 0, 1

# b. Feature Scaling (Mandatory for SVM)
scaler = StandardScaler()
X = df[features]
y = df[target]

X_scaled = scaler.fit_transform(X)

# 4. Split Data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# 5. Implement Algorithm: Support Vector Machine (SVM)
model = SVC(kernel='linear', probability=True, random_state=42)
model.fit(X_train, y_train)

# 6. Evaluate Model
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Benign', 'Malignant']))

# 7. Save Model AND Scaler
# We must save the scaler to transform user input in the web app!
with open('breast_cancer_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\nModel and Scaler saved successfully.")