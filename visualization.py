
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load cleaned dataset
df = pd.read_csv("data/cleaned_crop_yield.csv")

sns.set_theme(style="whitegrid")

# 1. Crop distribution
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Crop")
plt.title("Crop Distribution")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("data/crop_distribution.png")
plt.show()

# 2. Rainfall vs Yield
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Rainfall", y="Yield", hue="Crop")
plt.title("Rainfall vs Crop Yield")
plt.tight_layout()
plt.savefig("data/rainfall_yield.png")
plt.show()

# 3. Temperature vs Yield
plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="Temperature", y="Yield", hue="Crop")
plt.title("Temperature vs Crop Yield")
plt.tight_layout()
plt.savefig("data/temperature_yield.png")
plt.show()

# 4. Correlation Heatmap
plt.figure(figsize=(9, 6))
numeric_df = df.select_dtypes(include="number")
sns.heatmap(numeric_df.corr(), annot=True, cmap="YlGnBu")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("data/correlation_heatmap.png")
plt.show()

print("All visualizations generated successfully!")
