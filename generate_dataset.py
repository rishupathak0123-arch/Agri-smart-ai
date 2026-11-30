
import pandas as pd
import numpy as np

# Reproducible dataset
np.random.seed(42)

# Number of records
n = 1000

# Generate dataset
data = {
    "Rainfall": np.random.uniform(300, 1500, n),
    "Temperature": np.random.uniform(15, 40, n),
    "Soil_pH": np.random.uniform(4.5, 8.5, n),
    "Soil_Moisture": np.random.uniform(10, 60, n),
    "Fertilizer": np.random.uniform(20, 200, n),
    "Crop": np.random.choice(
        ["Wheat", "Rice", "Maize", "Cotton", "Sugarcane"], n
    )
}

df = pd.DataFrame(data)

# Crop-specific base yield (tonnes/hectare)
crop_yield = {
    "Wheat": 3.5,
    "Rice": 4.0,
    "Maize": 5.0,
    "Cotton": 2.5,
    "Sugarcane": 70.0
}

# Generate estimated yield
df["Yield"] = (
    df["Crop"].map(crop_yield)
    + (df["Rainfall"] / 1000) * 0.8
    + (df["Fertilizer"] / 100) * 0.5
    + (df["Soil_Moisture"] / 100) * 1.5
    - abs(df["Temperature"] - 27) * 0.05
    - abs(df["Soil_pH"] - 6.5) * 0.3
    + np.random.normal(0, 0.3, n)
)

# Save CSV file
df.to_csv("data/crop_yield.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset Shape:", df.shape)
