
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Create models folder
os.makedirs("models", exist_ok=True)

# Load dataset
df = pd.read_csv("data/cleaned_crop_yield.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Separate input and target
X = df.drop("Yield", axis=1)
y = df["Yield"]

# Identify numerical and categorical columns
numeric_features = [
    "Rainfall",
    "Temperature",
    "Soil_pH",
    "Soil_Moisture",
    "Fertilizer"
]

categorical_features = ["Crop"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Define ML algorithms
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ),

    "Decision Tree": DecisionTreeRegressor(
        random_state=42
    ),

    "KNN": KNeighborsRegressor(
        n_neighbors=5
    ),

    "SVR": SVR(
        kernel="rbf",
        C=100
    )
}

results = []
trained_models = {}

# Train and evaluate models
for name, algorithm in models.items():

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", algorithm)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = pipeline

    print(f"\n{name} Training Completed!")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

# Model comparison
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="R2 Score",
    ascending=False
)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

# Select best model
best_model_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_model_name]

# Save best model
joblib.dump(best_model, "models/best_model.pkl")

# Save all trained models
joblib.dump(trained_models, "models/all_models.pkl")

print("\nBest Model:", best_model_name)
print("All models saved successfully!")
print("Machine Learning Training Completed!")
