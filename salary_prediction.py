import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("salary_data.csv")

# Data cleaning
data.dropna(inplace=True)

# Features and target
X = data.drop("salary", axis=1)
y = data["salary"]

# Identify columns
categorical_features = X.select_dtypes(include=["object", "string"]).columns
numerical_features = X.select_dtypes(include=["int64", "float64"]).columns

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
# model = Pipeline(steps=[
#     ("preprocessor", preprocessor),
#     ("model", RandomForestRegressor(n_estimators=100, random_state=42))
# ])
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=4,
        random_state=42
    ))
])


# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict new salary
new_job = pd.DataFrame({
    "experience": [4],
    "education": ["Master"],
    "job_role": ["Data Scientist"],
    "location": ["New York"]
})

predicted_salary = model.predict(new_job)
print("Predicted Salary:", int(predicted_salary[0]))
