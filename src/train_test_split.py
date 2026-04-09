import pandas as pd
import os
from sklearn.model_selection import train_test_split

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("data/data_processed/EDA.csv")

print("\n📊 Original Shape:", df.shape)
print(df.head(5))

# -------------------------------
# Define Target
# -------------------------------
target_col = 'zone'

# -------------------------------
# Split Features & Target
# -------------------------------
X = df.drop(columns=[target_col], errors='ignore')
y = df[target_col]

# -------------------------------
# Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y   # important for classification balance
)

# -------------------------------
# Combine back (for saving)
# -------------------------------
train_df = X_train.copy()
train_df[target_col] = y_train

test_df = X_test.copy()
test_df[target_col] = y_test

# -------------------------------
# Save Train & Test
# -------------------------------
save_folder = "data/data_processed"
os.makedirs(save_folder, exist_ok=True)

train_path = os.path.join(save_folder, "train_data.csv")
test_path = os.path.join(save_folder, "test_data.csv")

train_df.to_csv(train_path, index=False)
test_df.to_csv(test_path, index=False)

# -------------------------------
# Output Info
# -------------------------------
print("\n✅ TRAIN-TEST SPLIT COMPLETED")
print("===================================")
print(f"📊 Train Shape: {train_df.shape}")
print(f"📊 Test Shape: {test_df.shape}")

print(f"\n💾 Train saved at: {train_path}")
print(f"💾 Test saved at: {test_path}")

# -------------------------------
# Class Distribution Check
# -------------------------------
print("\n📊 Train Target Distribution:")
print(train_df[target_col].value_counts(normalize=True))

print("\n📊 Test Target Distribution:")
print(test_df[target_col].value_counts(normalize=True))

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

# -------------------------------
# Create Overall Data Distribution Summary
# -------------------------------

# Create directory for saving figures
save_dir = "reports/figures"
os.makedirs(save_dir, exist_ok=True)

# Function to categorize data ranges for overall distribution
def get_data_category(value, feature_name):
    """Categorize values to show overall distribution"""
    if pd.isna(value):
        return 'Missing'
    elif value < 0:
        return 'Negative'
    elif value == 0:
        return 'Zero'
    elif value < 100:
        return 'Low (0-100)'
    elif value < 1000:
        return 'Medium (100-1000)'
    else:
        return 'High (>1000)'

# Select all numerical features
feature_cols = [col for col in train_df.columns if col != 'zone' and train_df[col].dtype in ['float64', 'int64']]

# Collect all values from train and test
train_all_values = []
for col in feature_cols:
    train_all_values.extend(train_df[col].dropna().values)

test_all_values = []
for col in feature_cols:
    test_all_values.extend(test_df[col].dropna().values)

# Create categories
train_categories = []
for val in train_all_values:
    if val < 0:
        train_categories.append('Negative')
    elif val == 0:
        train_categories.append('Zero')
    elif val < 100:
        train_categories.append('Low (0-100)')
    elif val < 1000:
        train_categories.append('Medium (100-1000)')
    else:
        train_categories.append('High (>1000)')

test_categories = []
for val in test_all_values:
    if val < 0:
        test_categories.append('Negative')
    elif val == 0:
        test_categories.append('Zero')
    elif val < 100:
        test_categories.append('Low (0-100)')
    elif val < 1000:
        test_categories.append('Medium (100-1000)')
    else:
        test_categories.append('High (>1000)')

# Convert to Series for value_counts
train_series = pd.Series(train_categories)
test_series = pd.Series(test_categories)

# Create pie charts
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

# Train pie chart
train_counts = train_series.value_counts()
colors1 = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
ax1.pie(
    train_counts.values,
    labels=train_counts.index,
    autopct='%1.1f%%',
    colors=colors1,
    startangle=90,
    explode=[0.02]*len(train_counts),
    textprops={'fontsize': 12}   # 👈 label font size
)
ax1.set_title(
    f'TRAIN SET - Overall Data Distribution\n(Total Values: {len(train_all_values):,})',
    fontsize=16,
    fontweight='bold'
)

# Test pie chart
test_counts = test_series.value_counts()
colors2 = ['#FF9999', '#66B2FF', '#99FF99', '#FFCC99', '#FF99CC']
ax2.pie(
    test_counts.values,
    labels=test_counts.index,
    autopct='%1.1f%%',
    colors=colors2,
    startangle=90,
    explode=[0.02]*len(test_counts),
    textprops={'fontsize': 12}   # 👈 label font size
)
ax2.set_title(
    f'TEST SET - Overall Data Distribution\n(Total Values: {len(test_all_values):,})',
    fontsize=16,
    fontweight='bold'
)

plt.suptitle(
    'COMPARISON: Train vs Test Overall Data Distribution',
    fontsize=18,
    fontweight='bold',
    y=1.05
)

plt.tight_layout()
# -------------------------------
# SAVE THE PLOT
# -------------------------------
save_path = os.path.join(save_dir, "train_test_overall_distribution.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')
print(f"\n💾 Plot saved at: {save_path}")

# Show the plot
plt.show()

# Print summary
print("\n" + "="*60)
print("OVERALL DATA DISTRIBUTION SUMMARY")
print("="*60)
print(f"\n📊 Train Set Total Values: {len(train_all_values):,}")
print(f"📊 Test Set Total Values: {len(test_all_values):,}")

print("\n📊 Train Distribution:")
for category in train_counts.index:
    print(f"   {category}: {train_counts[category]:,} ({train_counts[category]/len(train_all_values)*100:.1f}%)")

print("\n📊 Test Distribution:")
for category in test_counts.index:
    print(f"   {category}: {test_counts[category]:,} ({test_counts[category]/len(test_all_values)*100:.1f}%)")

print("\n" + "="*60)
print(f"✅ Plot successfully saved in: {save_path}")
print("="*60)