import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor
import warnings
warnings.filterwarnings('ignore')

# -------------------------------
# Create directories for saving plots
# -------------------------------
save_dir = "reports/figures"
os.makedirs(save_dir, exist_ok=True)

# -------------------------------
# Load Dataset
# -------------------------------
df = pd.read_csv("data/data_processed/train_data.csv")

print("\n📊 Original Shape:", df.shape)

# -------------------------------
# Define Target
# -------------------------------
target_col = 'zone'

# -------------------------------
# Separate Features & Target
# -------------------------------
X = df.drop(columns=[target_col], errors='ignore')
y = df[target_col] if target_col in df.columns else None

# -------------------------------
# Select Numeric Columns
# -------------------------------
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

# -------------------------------
# 1️⃣ Feature Transformation
# -------------------------------
transformed_features = []

for col in numeric_cols:
    if (X[col] > 0).all():
        skew_val = X[col].skew()
        if abs(skew_val) > 1:
            X[col] = np.log1p(X[col])
            transformed_features.append(col)

print("\n🔄 Transformed Features:")
print(transformed_features)

# -------------------------------
# 2️⃣ Interaction Features
# -------------------------------
interaction_features = []
top_cols = list(numeric_cols[:min(5, len(numeric_cols))])

for i in range(len(top_cols)):
    for j in range(i+1, len(top_cols)):
        new_col = f"{top_cols[i]}_x_{top_cols[j]}"
        X[new_col] = X[top_cols[i]] * X[top_cols[j]]
        interaction_features.append(new_col)

print("\n⚡ Interaction Features Created:")
print(interaction_features)

# -------------------------------
# 3️⃣ Scaling
# -------------------------------
scaler = StandardScaler()
X_scaled = pd.DataFrame(
    scaler.fit_transform(X),
    columns=X.columns
)

print("\n📏 Scaling Applied: YES")

# -------------------------------
# 4️⃣ VIF Calculation Function
# -------------------------------
def calculate_vif(data):
    vif = pd.DataFrame()
    vif["Feature"] = data.columns
    vif["VIF"] = [
        variance_inflation_factor(data.values, i)
        for i in range(data.shape[1])
    ]
    return vif

# Initial VIF
vif_data = calculate_vif(X_scaled)

# -------------------------------
# 5️⃣ Remove High VIF Features (>5)
# -------------------------------
vif_threshold = 5
dropped_vif_features = []

# Make a copy for VIF removal process
X_vif = X_scaled.copy()

while True:
    vif_data = calculate_vif(X_vif)
    max_vif = vif_data["VIF"].max()
    
    if max_vif > vif_threshold:
        drop_feature = vif_data.sort_values("VIF", ascending=False)["Feature"].iloc[0]
        X_vif = X_vif.drop(columns=[drop_feature])
        dropped_vif_features.append(drop_feature)
    else:
        break

X_scaled = X_vif

print("\n📉 Dropped Features due to High VIF:")
print(dropped_vif_features)

# Final VIF
final_vif = calculate_vif(X_scaled)

print("\n📊 Final VIF Matrix:")
print(final_vif)

# -------------------------------
# 6️⃣ Combine Back Target
# -------------------------------
final_df = X_scaled.copy()

if y is not None:
    final_df[target_col] = y.values

# =============================================
# PLOT 1: Feature Scaling Comparison
# =============================================
print("\n📊 Generating Plot 1: Scaling Comparison...")

sample_features = [col for col in numeric_cols if col in X.columns and col in X_scaled.columns][:4]

if len(sample_features) > 0:
    fig, axes = plt.subplots(2, len(sample_features), figsize=(16, 8))
    
    for idx, col in enumerate(sample_features):
        # Before scaling
        axes[0, idx].hist(X[col].dropna(), bins=30, color='#3498db', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[0, idx].set_title(f'Before Scaling: {col}', fontsize=10, fontweight='bold')
        axes[0, idx].set_xlabel('Value', fontsize=9)
        axes[0, idx].set_ylabel('Frequency', fontsize=9)
        axes[0, idx].axvline(X[col].mean(), color='#e74c3c', linestyle='--', linewidth=2, label=f'Mean: {X[col].mean():.2f}')
        axes[0, idx].axvline(X[col].median(), color='#2ecc71', linestyle='--', linewidth=2, label=f'Median: {X[col].median():.2f}')
        axes[0, idx].legend(fontsize=8)
        axes[0, idx].grid(True, alpha=0.3)
        
        # After scaling
        axes[1, idx].hist(X_scaled[col].dropna(), bins=30, color='#e74c3c', alpha=0.7, edgecolor='black', linewidth=0.5)
        axes[1, idx].set_title(f'After Scaling: {col}', fontsize=10, fontweight='bold')
        axes[1, idx].set_xlabel('Value', fontsize=9)
        axes[1, idx].set_ylabel('Frequency', fontsize=9)
        axes[1, idx].axvline(X_scaled[col].mean(), color='#3498db', linestyle='--', linewidth=2, label=f'Mean: {X_scaled[col].mean():.2f}')
        axes[1, idx].axvline(X_scaled[col].median(), color='#2ecc71', linestyle='--', linewidth=2, label=f'Median: {X_scaled[col].median():.2f}')
        axes[1, idx].legend(fontsize=8)
        axes[1, idx].grid(True, alpha=0.3)
    
    plt.suptitle('Feature Scaling Comparison: Before vs After Standardization', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save plot
    save_path1 = os.path.join(save_dir, "1_scaling_comparison.png")
    plt.savefig(save_path1, dpi=300, bbox_inches='tight')
    print(f"💾 Saved: {save_path1}")
    plt.show()
else:
    print("⚠️ No features available for scaling plot")

# =============================================
# PLOT 2: VIF Analysis
# =============================================
print("\n📊 Generating Plot 2: VIF Analysis...")

# Calculate VIF before removal (original scaled data)
# Need to recalculate original VIF
X_original_scaled = pd.DataFrame(
    scaler.fit_transform(X),
    columns=X.columns
)
vif_before = calculate_vif(X_original_scaled)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 8))

# Before VIF removal (Top 15 features)
vif_before_sorted = vif_before.sort_values('VIF', ascending=True)
top_features = vif_before_sorted.tail(15)
colors_before = ['#e74c3c' if vif > 5 else '#2ecc71' for vif in top_features['VIF']]
bars1 = ax1.barh(top_features['Feature'], top_features['VIF'], color=colors_before, alpha=0.8, edgecolor='black')
ax1.axvline(x=5, color='#e74c3c', linestyle='--', linewidth=2, label='Threshold (VIF=5)')
ax1.axvline(x=10, color='orange', linestyle='--', linewidth=1, label='High (VIF=10)')
ax1.set_xlabel('VIF Value', fontsize=12)
ax1.set_title('BEFORE VIF Removal', fontsize=14, fontweight='bold')
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3, axis='x')

# Add value labels
for bar, vif in zip(bars1, top_features['VIF']):
    ax1.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, f'{vif:.1f}', va='center', fontsize=9)

# After VIF removal
vif_after_sorted = final_vif.sort_values('VIF', ascending=True)
colors_after = ['#e74c3c' if vif > 5 else '#2ecc71' for vif in vif_after_sorted['VIF']]
bars2 = ax2.barh(vif_after_sorted['Feature'], vif_after_sorted['VIF'], color=colors_after, alpha=0.8, edgecolor='black')
ax2.axvline(x=5, color='#e74c3c', linestyle='--', linewidth=2, label='Threshold (VIF=5)')
ax2.set_xlabel('VIF Value', fontsize=12)
ax2.set_title('AFTER VIF Removal', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right')
ax2.grid(True, alpha=0.3, axis='x')

# Add value labels
for bar, vif in zip(bars2, vif_after_sorted['VIF']):
    ax2.text(bar.get_width() + 0.2, bar.get_y() + bar.get_height()/2, f'{vif:.1f}', va='center', fontsize=9)

plt.suptitle('VIF Analysis: Multicollinearity Reduction', fontsize=16, fontweight='bold')
plt.tight_layout()

# Save plot
save_path2 = os.path.join(save_dir, "2_vif_analysis.png")
plt.savefig(save_path2, dpi=300, bbox_inches='tight')
print(f"💾 Saved: {save_path2}")
plt.show()
# =============================================
# SINGLE CORRELATION HEATMAP (Colored, No Colorbar)
# =============================================
print("\n📊 Generating Single Correlation Heatmap with Colors...")

# Ensure save directory exists
save_dir = "reports/figures"
os.makedirs(save_dir, exist_ok=True)

# Select features (max 10 for readability)
corr_features = [col for col in numeric_cols if col in X.columns and col in X_scaled.columns][:10]

if len(corr_features) > 0:
    plt.figure(figsize=(12,10))

    # Compute correlation
    corr_matrix = X_scaled[corr_features].corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

    # Heatmap with aesthetic diverging colors
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdYlBu_r",  # 🔥 diverging color map: blue<0<red
        center=0,
        vmin=-1, vmax=1,
        square=True,
        linewidths=0.7,
        linecolor='white',
        cbar=False,  # ❌ remove side color bar
        annot_kws={'size': 10, 'weight':'bold'}
    )

    # Title & labels
    plt.title("Correlation Heatmap of Selected Features", fontsize=16, fontweight='bold', color='darkblue')
    plt.xticks(rotation=45, ha='right', fontsize=11)
    plt.yticks(fontsize=11)

    plt.tight_layout()

    # Save figure
    save_path = os.path.join(save_dir, "single_correlation_heatmap_colored.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.show()
    plt.close()

    print(f"💾 Saved: {save_path}")

else:
    print("⚠️ Not enough features for correlation heatmap")
# -------------------------------
# Define dataset save path
# -------------------------------
dataset_path = "data/data_processed/final_feature_engineered.csv"
os.makedirs("data/data_processed", exist_ok=True)

# -------------------------------
# Save Final Feature Engineered Dataset
# -------------------------------
final_df.to_csv(dataset_path, index=False)
print(f"💾 Final dataset saved at: {dataset_path}")