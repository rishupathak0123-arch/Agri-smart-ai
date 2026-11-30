
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/crop_yield.csv")

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Dataset information
print("\nDataset Information:")
print(df.info())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# Statistical description
print("\nStatistical Summary:")
print(df.describe())

# Check crop distribution
print("\nCrop Distribution:")
print(df["Crop"].value_counts())

# Save cleaned dataset
df = df.drop_duplicates()
df = df.dropna()

df.to_csv("data/cleaned_crop_yield.csv", index=False)

print("\nPreprocessing completed!")
print("Cleaned Dataset Shape:", df.shape)
