
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load model comparison results
df = pd.read_csv("models/model_comparison.csv")

sns.set_theme(style="whitegrid")

# Create 2x2 comparison charts
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1. R2 Score
sns.barplot(
    data=df,
    x="Model",
    y="R2 Score",
    ax=axes[0, 0]
)
axes[0, 0].set_title("R2 Score Comparison")
axes[0, 0].tick_params(axis="x", rotation=20)

# 2. MAE
sns.barplot(
    data=df,
    x="Model",
    y="MAE",
    ax=axes[0, 1]
)
axes[0, 1].set_title("MAE Comparison")
axes[0, 1].tick_params(axis="x", rotation=20)

# 3. MSE
sns.barplot(
    data=df,
    x="Model",
    y="MSE",
    ax=axes[1, 0]
)
axes[1, 0].set_title("MSE Comparison")
axes[1, 0].tick_params(axis="x", rotation=20)

# 4. RMSE
sns.barplot(
    data=df,
    x="Model",
    y="RMSE",
    ax=axes[1, 1]
)
axes[1, 1].set_title("RMSE Comparison")
axes[1, 1].tick_params(axis="x", rotation=20)

plt.suptitle(
    "Crop Yield Prediction - Model Performance",
    fontsize=16
)

plt.tight_layout()

# Save graph
plt.savefig(
    "models/model_performance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Model comparison graphs created successfully!")
