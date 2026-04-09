import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1️⃣ Load dataset
df = pd.read_csv("data/data_internal/student_productivity_distraction_dataset_20000.csv")

print(df.shape)

# 2️⃣ Drop student_id column
if 'student_id' in df.columns:
    df = df.drop(columns=['student_id'])
    print("student_id column dropped.\n")

# 3️⃣ Initial inspection
print("First 20 rows:")
print(df.head(20))

print("\nShape of DataFrame:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nInfo:")
print(df.info())
print("\nMissing values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nshape of data:", df.shape)

# 4️⃣ Outlier detection for numeric features using Z-score
numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns

# Calculate z-scores
z_scores = np.abs(stats.zscore(df[numeric_cols], nan_policy='omit'))

# Identify outliers
outliers = (z_scores > 3)

# Count outliers per column
outliers_count = pd.DataFrame(outliers, columns=numeric_cols).sum()
print("\nOutliers per numeric feature:\n", outliers_count)

df_before = df
# -------------------------------
# 2️⃣ Create Winsorized version
# -------------------------------
df_after = df_before.copy()

Q1 = df_after['productivity_score'].quantile(0.25)
Q3 = df_after['productivity_score'].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR

df_after['productivity_score'] = np.where(df_after['productivity_score'] > upper_limit, upper_limit, df_after['productivity_score'])
df_after['productivity_score'] = np.where(df_after['productivity_score'] < lower_limit, lower_limit, df_after['productivity_score'])

# -------------------------------
# 3️⃣ Setup figure folder
# -------------------------------
fig_folder = "reports/figures"
os.makedirs(fig_folder, exist_ok=True)

# -------------------------------
# 4️⃣ Plot histogram + KDE (Before & After)
# -------------------------------
plt.figure(figsize=(12,6))

# Histogram Before
sns.histplot(df_before['productivity_score'], bins=30, color='dodgerblue', kde=True, label='Before Winsorization', alpha=0.6)

# Histogram After
sns.histplot(df_after['productivity_score'], bins=30, color='orange', kde=True, label='After Winsorization', alpha=0.6)

# Labels and title (Font size improved)
plt.title("Productivity Score Distribution: Before vs After Winsorization", fontsize=20, color='purple', loc='left')
plt.xlabel("Productivity Score", fontsize=16, color='blue', labelpad=10)
plt.ylabel("Count", fontsize=16, color='blue', labelpad=10)

# Legend improved
plt.legend(loc='upper left', fontsize=14, frameon=True)

# Tick size improved
plt.xticks(fontsize=13)
plt.yticks(fontsize=13)

# Background settings (same as yours)
plt.gcf().patch.set_facecolor('white')  
plt.gca().set_facecolor('lightgray')        
plt.tick_params(colors='black', which='both')  

# Turn off grid
plt.grid(False)

# -------------------------------
# 5️⃣ Save figure as PNG (DPI 300)
# -------------------------------
save_path = os.path.join(fig_folder, "productivity_score_histogram_comparison.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='black')
plt.show()

print(f"Histogram + KDE plot saved at: {save_path}")

os.makedirs("data/data_processed", exist_ok=True)  # folder ensure
df_after.to_csv("data/data_processed/cleaning data.csv", index=False)